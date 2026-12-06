"""Regression tests for P0-P2 audit fixes, complex edit lists, and corrupted inputs."""

from __future__ import annotations

import gc
import math
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import av
import numpy as np
import pytest

import metalcv
from conftest import CACHE_DIR, _encode_raw_frames, decode_frame_id, decode_ground_truth_pyav, make_indexed_rgb_frame
from test_optimization_regressions import _find_mp4_atom, _patch_mp4_elst_trim


def _rewrite_mp4_elst_entries(
    src_mp4: Path,
    dst_mp4: Path,
    entries: list[tuple[int, int, float]],
) -> Path:
    """Rewrite `elst` with arbitrary `(segment_duration_mvhd, media_time_mdhd, media_rate)` entries.

    Updates enclosing `elst`, `edts`, `trak`, `moov` sizes AND shifts `stco`/`co64` chunk offsets
    when `moov` precedes `mdat`, producing a valid MP4 readable by both AVFoundation and PyAV.
    """
    raw = bytearray(src_mp4.read_bytes())
    moov = _find_mp4_atom(raw, b"moov")
    assert moov is not None
    mdat = _find_mp4_atom(raw, b"mdat")
    assert mdat is not None
    moov_before_mdat = moov[0] < mdat[0]

    trak = _find_mp4_atom(raw, b"trak", moov[0] + 8, moov[1])
    assert trak is not None
    edts = _find_mp4_atom(raw, b"edts", trak[0] + 8, trak[1])
    assert edts is not None
    elst = _find_mp4_atom(raw, b"elst", edts[0] + 8, edts[1])
    assert elst is not None

    # Build version-1 elst (64-bit durations/media_times)
    payload = bytearray()
    payload += struct.pack(">I", 0x01000000)  # version=1, flags=0
    payload += struct.pack(">I", len(entries))
    for seg_dur, media_time, rate in entries:
        rate_fixed = int(round(rate * 65536.0))
        payload += struct.pack(">QqI", int(seg_dur), int(media_time), rate_fixed)
    new_elst = struct.pack(">I4s", 8 + len(payload), b"elst") + payload

    old_len = elst[1] - elst[0]
    delta = len(new_elst) - old_len

    out = bytearray(raw[: elst[0]] + new_elst + raw[elst[1] :])

    def _add_atom_size(buf: bytearray, offset: int, d: int) -> None:
        sz = struct.unpack(">I", buf[offset : offset + 4])[0]
        struct.pack_into(">I", buf, offset, sz + d)

    # Adjust enclosing container sizes (edts, trak, moov)
    _add_atom_size(out, edts[0], delta)
    _add_atom_size(out, trak[0], delta)
    _add_atom_size(out, moov[0], delta)

    # If moov precedes mdat, shift every stco/co64 chunk offset inside all tracks by delta
    if moov_before_mdat and delta != 0:
        new_moov = (moov[0], moov[1] + delta)
        pos = new_moov[0] + 8
        while pos + 8 <= new_moov[1]:
            sz, tag = struct.unpack(">I4s", out[pos : pos + 8])
            if tag == b"trak":
                mdia = _find_mp4_atom(out, b"mdia", pos + 8, pos + sz)
                if mdia:
                    minf = _find_mp4_atom(out, b"minf", mdia[0] + 8, mdia[1])
                    if minf:
                        stbl = _find_mp4_atom(out, b"stbl", minf[0] + 8, minf[1])
                        if stbl:
                            stco = _find_mp4_atom(out, b"stco", stbl[0] + 8, stbl[1])
                            if stco:
                                cnt = struct.unpack(">I", out[stco[0] + 12 : stco[0] + 16])[0]
                                for k in range(cnt):
                                    off_pos = stco[0] + 16 + k * 4
                                    val = struct.unpack(">I", out[off_pos : off_pos + 4])[0]
                                    struct.pack_into(">I", out, off_pos, val + delta)
                            co64 = _find_mp4_atom(out, b"co64", stbl[0] + 8, stbl[1])
                            if co64:
                                cnt = struct.unpack(">I", out[co64[0] + 12 : co64[0] + 16])[0]
                                for k in range(cnt):
                                    off_pos = co64[0] + 16 + k * 8
                                    val = struct.unpack(">Q", out[off_pos : off_pos + 8])[0]
                                    struct.pack_into(">Q", out, off_pos, val + delta)
            pos += sz

    dst_mp4.write_bytes(out)
    return dst_mp4


def _read_mp4_timescales(mp4_path: Path) -> tuple[int, int]:
    raw = mp4_path.read_bytes()
    moov = _find_mp4_atom(raw, b"moov")
    assert moov is not None
    mvhd = _find_mp4_atom(raw, b"mvhd", moov[0] + 8, moov[1])
    assert mvhd is not None
    mvhd_ver = raw[mvhd[0] + 8]
    movie_ts = struct.unpack(
        ">I", raw[mvhd[0] + (20 if mvhd_ver == 0 else 28) : mvhd[0] + (24 if mvhd_ver == 0 else 32)]
    )[0]
    trak = _find_mp4_atom(raw, b"trak", moov[0] + 8, moov[1])
    assert trak is not None
    mdia = _find_mp4_atom(raw, b"mdia", trak[0] + 8, trak[1])
    assert mdia is not None
    mdhd = _find_mp4_atom(raw, b"mdhd", mdia[0] + 8, mdia[1])
    assert mdhd is not None
    mdhd_ver = raw[mdhd[0] + 8]
    media_ts = struct.unpack(
        ">I", raw[mdhd[0] + (20 if mdhd_ver == 0 else 28) : mdhd[0] + (24 if mdhd_ver == 0 else 32)]
    )[0]
    return movie_ts, media_ts


@pytest.fixture(scope="module")
def elst_trimmed_clip(h264_bpyramid_path: Path, tmp_path_factory) -> Path:
    """1-frame start-trimmed H.264 clip forcing AVAssetReader fallback in VideoCapture."""
    out = tmp_path_factory.mktemp("audit_elst") / "trimmed_s1.mp4"
    return _patch_mp4_elst_trim(
        h264_bpyramid_path,
        out,
        fps=30,
        total_frames=90,
        trim_start_frames=1,
        trim_end_frames=0,
    )


# ---------------------------------------------------------------------------
# 1. P0: Allocation failure & background thread exception safety (no SIGABRT!)
# ---------------------------------------------------------------------------


class TestAllocationFailureNoAbort:
    def test_extreme_resize_and_max_buffer_exceeded_subprocess_no_abort(
        self, h264_bpyramid_path: Path, elst_trimmed_clip: Path
    ):
        """Subprocess check: extreme sizes and >maxBufferLength never abort (-6) on either path."""
        script = r"""
import sys
import metalcv

direct_path, fallback_path = sys.argv[1], sys.argv[2]

# 1. Extreme resize > 32768 rejected upfront with ValueError
for p in (direct_path, fallback_path):
    try:
        metalcv.VideoCapture(p, resize=(100000, 100000), format="RGBA", dtype="float32")
        raise AssertionError("Expected ValueError for (100000, 100000)")
    except ValueError:
        pass

    vr = metalcv.VideoReader(p)
    try:
        try:
            vr.get_batch([0], resize=(100000, 100000), format="RGBA", dtype="float32")
            raise AssertionError("Expected ValueError for VideoReader (100000, 100000)")
        except ValueError:
            pass
    finally:
        vr.close()

# 2. 32768x32768 RGBA float32 = 16 GiB > MTLDevice.maxBufferLength (~13.3 GiB)
#    VideoCapture returns unopened with last_error; VideoReader raises RuntimeError.
for p in (direct_path, fallback_path):
    cap = metalcv.VideoCapture(p, resize=(32768, 32768), format="RGBA", dtype="float32")
    assert not cap.isOpened(), f"Expected unopened capture for 16 GiB frame on {p}"
    assert cap.last_error != ""
    ok, frame = cap.read()
    assert not ok and frame is None
    cap.release()

    with metalcv.VideoReader(p) as vr:
        try:
            vr.get_batch([0], resize=(32768, 32768), format="RGBA", dtype="float32")
            raise AssertionError("Expected RuntimeError for 16 GiB frame in VideoReader")
        except RuntimeError as exc:
            assert "maxBufferLength" in str(exc) or "MTLBuffer" in str(exc)

assert metalcv.pool_stats().active_slots == 0
print("SUBPROC_EXTREME_OK")
"""
        res = subprocess.run(
            [sys.executable, "-c", script, str(h264_bpyramid_path), str(elst_trimmed_clip)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"Subprocess crashed/failed ({res.returncode}):\n{res.stdout}\n{res.stderr}"
        assert "SUBPROC_EXTREME_OK" in res.stdout

    def test_background_thread_pool_alloc_failure_no_abort_both_paths(
        self, h264_bpyramid_path: Path, elst_trimmed_clip: Path
    ):
        """Inject pool allocation failure inside background decode threads (Direct VT & AVAssetReader)."""
        script = r"""
import gc
import sys
import metalcv
from metalcv import _metalcv

direct_path, fallback_path = sys.argv[1], sys.argv[2]

for label, p in (("direct_vt", direct_path), ("avasset_reader", fallback_path)):
    cap = metalcv.VideoCapture(p, resize=(160, 90), format="RGB", dtype="uint8", device="numpy")
    try:
        assert cap.isOpened()
        ok, f0 = cap.read()
        assert ok and f0 is not None

        # Inject allocation failures AFTER open, then seek(0) so background workers hit acquire() failure
        _metalcv._debug_set_pool_fail_next_allocs(8)
        cap.seek(0)
        got_eof_on_error = False
        for _ in range(16):
            ok, f = cap.read()
            if not ok:
                got_eof_on_error = True
                break
            del f
        del f0
        assert got_eof_on_error, f"{label}: expected read() failure after pool alloc injection"
        assert cap.last_error != "", f"{label}: expected non-empty last_error"
    finally:
        _metalcv._debug_set_pool_fail_next_allocs(0)
        cap.release()

gc.collect()
assert metalcv.pool_stats().active_slots == 0
print("SUBPROC_BG_ALLOC_FAIL_OK")
"""
        res = subprocess.run(
            [sys.executable, "-c", script, str(h264_bpyramid_path), str(elst_trimmed_clip)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"Subprocess crashed/failed ({res.returncode}):\n{res.stdout}\n{res.stderr}"
        assert "SUBPROC_BG_ALLOC_FAIL_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. P1: Normalization full matrix & C++/Python config validation
# ---------------------------------------------------------------------------


class TestNormalizationMatrixAndValidation:
    @pytest.mark.parametrize("dtype,atol", [("float32", 1e-4), ("float16", 1e-2)])
    @pytest.mark.parametrize("layout", ["HWC", "NCHW"])
    @pytest.mark.parametrize("norm_spec", ["imagenet", "clip", ((0.2, 0.4, 0.6), (0.5, 0.25, 0.8))])
    def test_normalization_channel_order_bgr_rgba_matrix(
        self, h264_bpyramid_path: Path, dtype: str, atol: float, layout: str, norm_spec
    ):
        """BGR normalization must normalize in RGB order first then swizzle; RGBA keeps alpha=1.0."""
        if norm_spec == "imagenet":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        elif norm_spec == "clip":
            mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
            std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        else:
            mean = np.array(norm_spec[0], dtype=np.float32)
            std = np.array(norm_spec[1], dtype=np.float32)

        with metalcv.VideoReader(str(h264_bpyramid_path), device="numpy") as vr:
            raw_rgb = vr.get_batch(
                [0, 12], resize=(128, 128), format="RGB", dtype="float32", layout=layout
            ).copy()
            norm_rgb = vr.get_batch(
                [0, 12], resize=(128, 128), format="RGB", dtype=dtype, layout=layout, normalize=norm_spec
            ).copy()
            norm_bgr = vr.get_batch(
                [0, 12], resize=(128, 128), format="BGR", dtype=dtype, layout=layout, normalize=norm_spec
            ).copy()
            norm_rgba = vr.get_batch(
                [0, 12], resize=(128, 128), format="RGBA", dtype=dtype, layout=layout, normalize=norm_spec
            ).copy()

        # Verify RGB matches reference formula
        if layout == "HWC":
            exp_rgb = (raw_rgb - mean[None, None, None, :]) / std[None, None, None, :]
            exp_bgr = exp_rgb[..., ::-1]
            got_rgba_rgb = norm_rgba[..., :3]
            got_rgba_a = norm_rgba[..., 3]
        else:
            exp_rgb = (raw_rgb - mean[None, :, None, None]) / std[None, :, None, None]
            exp_bgr = exp_rgb[:, ::-1, :, :]
            got_rgba_rgb = norm_rgba[:, :3, :, :]
            got_rgba_a = norm_rgba[:, 3, :, :]

        np.testing.assert_allclose(norm_rgb.astype(np.float32), exp_rgb, atol=atol)
        np.testing.assert_allclose(norm_bgr.astype(np.float32), exp_bgr, atol=atol)
        np.testing.assert_allclose(got_rgba_rgb.astype(np.float32), exp_rgb, atol=atol)
        np.testing.assert_allclose(got_rgba_a.astype(np.float32), 1.0, atol=1e-3)

        # Verify VideoCapture matches VideoReader for BGR normalized output
        with metalcv.VideoCapture(
            str(h264_bpyramid_path),
            resize=(128, 128),
            format="BGR",
            dtype=dtype,
            layout=layout,
            normalize=norm_spec,
            device="numpy",
        ) as cap:
            ok, cap_bgr0 = cap.read()
            assert ok
            np.testing.assert_allclose(cap_bgr0.astype(np.float32), norm_bgr[0].astype(np.float32), atol=atol)

    def test_invalid_configs_rejected_across_python_and_cpp_bindings(self, h264_bpyramid_path: Path):
        # 1. uint8 + normalize forbidden in Python & C++ bindings
        with pytest.raises(ValueError):
            metalcv.build_config(dtype="uint8", normalize="imagenet")
        with pytest.raises(ValueError):
            metalcv.VideoCapture(str(h264_bpyramid_path), dtype="uint8", normalize="imagenet")
        with metalcv.VideoReader(str(h264_bpyramid_path)) as vr:
            with pytest.raises(ValueError):
                vr.get_batch([0], dtype="uint8", normalize="imagenet")

        # 2. NaN / Inf mean or std, zero/negative std rejected everywhere
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                metalcv.build_config(dtype="float32", normalize={"mean": (bad, 0, 0), "std": (1, 1, 1)})
            with pytest.raises(ValueError):
                metalcv.build_config(dtype="float32", normalize={"mean": (0, 0, 0), "std": (bad, 1, 1)})
            with pytest.raises(ValueError):
                metalcv.NormalizeParams((bad, 0.0, 0.0), (1.0, 1.0, 1.0), True)
            with pytest.raises(ValueError):
                metalcv.NormalizeParams((0.0, 0.0, 0.0), (bad, 1.0, 1.0), True)

        for bad_std in (0.0, -0.5):
            with pytest.raises(ValueError):
                metalcv.build_config(dtype="float32", mean=(0, 0, 0), std=(bad_std, 1, 1))
            with pytest.raises(ValueError):
                metalcv.NormalizeParams((0.0, 0.0, 0.0), (bad_std, 1.0, 1.0), True)

        # 3. Direct C++ PreprocessConfig / StreamDecoder / RandomAccessDecoder validation
        with pytest.raises(ValueError):
            metalcv.PreprocessConfig(rotation=45)
        with pytest.raises(ValueError):
            metalcv.PreprocessConfig(width=-1)
        with pytest.raises(ValueError):
            metalcv.PreprocessConfig(height=100000)
        with pytest.raises(ValueError):
            metalcv.PreprocessConfig(
                dtype=metalcv.DType.UINT8,
                normalize=metalcv.NormalizeParams((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), True),
            )

        cfg_mut = metalcv.PreprocessConfig()
        with pytest.raises(ValueError):
            cfg_mut.rotation = 45
        with pytest.raises(ValueError):
            cfg_mut.width = -5
        with pytest.raises(ValueError):
            cfg_mut.height = 40000
        with pytest.raises(ValueError):
            cfg_mut.normalize = metalcv.NormalizeParams((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), True)


# ---------------------------------------------------------------------------
# 3. P1: Metal async command buffer error propagation
# ---------------------------------------------------------------------------


class TestMetalAsyncErrorPropagation:
    def test_injected_metal_completion_error_propagates(
        self, h264_bpyramid_path: Path, elst_trimmed_clip: Path
    ):
        from metalcv import _metalcv

        # 1. Direct VT VideoCapture (drain any already-completed prefetched frames until fault hits)
        with metalcv.VideoCapture(str(h264_bpyramid_path), resize=(160, 90), device="numpy") as cap:
            ok, f0 = cap.read()
            assert ok
            del f0
            try:
                _metalcv._debug_inject_metal_error(1, "Injected DirectVT GPU fault")
                got_err = False
                for _ in range(16):
                    ok2, f2 = cap.read()
                    if not ok2:
                        assert f2 is None
                        got_err = True
                        break
                    del f2
                assert got_err
                assert "Injected DirectVT GPU fault" in cap.last_error
            finally:
                _metalcv._debug_inject_metal_error(0, "")

        # 2. AVAssetReader fallback VideoCapture
        with metalcv.VideoCapture(str(elst_trimmed_clip), resize=(160, 90), device="numpy") as cap:
            ok, f0 = cap.read()
            assert ok
            del f0
            try:
                _metalcv._debug_inject_metal_error(1, "Injected Reader GPU fault")
                got_err = False
                for _ in range(16):
                    ok_next, f_next = cap.read()
                    if not ok_next:
                        assert f_next is None
                        got_err = True
                        break
                    del f_next
                assert got_err
                assert "Injected Reader GPU fault" in cap.last_error
            finally:
                _metalcv._debug_inject_metal_error(0, "")

        # 3. VideoReader.get_batch
        with metalcv.VideoReader(str(h264_bpyramid_path), device="numpy") as vr:
            try:
                _metalcv._debug_inject_metal_error(1, "Injected Batch GPU fault")
                with pytest.raises(RuntimeError, match="Injected Batch GPU fault"):
                    _ = vr.get_batch([0, 5, 10], resize=(160, 90))
                assert "Injected Batch GPU fault" in vr.last_error
            finally:
                _metalcv._debug_inject_metal_error(0, "")

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0


# ---------------------------------------------------------------------------
# 4. P1: Concurrency safety (metadata, last_error, timestamps, close vs read/get_batch)
# ---------------------------------------------------------------------------


class TestDecoderConcurrency:
    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_video_capture_concurrent_metadata_polling_and_close(
        self, h264_bpyramid_path: Path, elst_trimmed_clip: Path, use_fallback: bool
    ):
        clip = elst_trimmed_clip if use_fallback else h264_bpyramid_path
        errors: list[BaseException] = []

        for round_idx in range(4):
            cap = metalcv.VideoCapture(str(clip), resize=(160, 90), device="numpy")
            stop_poll = threading.Event()

            def poller():
                try:
                    while not stop_poll.is_set():
                        _ = cap.info
                        _ = cap.config
                        _ = cap.last_error
                        _ = cap.current_frame_index
                        _ = cap.current_pos_msec
                        _ = cap.isOpened()
                        try:
                            _ = cap.get_frame_timestamp(0)
                        except RuntimeError:
                            pass
                except BaseException as exc:
                    errors.append(exc)

            def closer():
                try:
                    time.sleep(0.005 * (round_idx + 1))
                    cap.release()
                except BaseException as exc:
                    errors.append(exc)

            t_poll = threading.Thread(target=poller, daemon=True)
            t_close = threading.Thread(target=closer, daemon=True)
            t_poll.start()
            t_close.start()

            while True:
                ok, _ = cap.read()
                if not ok:
                    break

            t_close.join(timeout=5.0)
            stop_poll.set()
            t_poll.join(timeout=5.0)
            cap.release()

        assert not errors, f"Concurrent VideoCapture raised: {errors}"
        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_video_reader_concurrent_batches_metadata_and_close(self, h264_bpyramid_path: Path):
        errors: list[BaseException] = []

        for _ in range(3):
            vr = metalcv.VideoReader(str(h264_bpyramid_path), resize=(128, 72), device="numpy")
            stop_flag = threading.Event()

            def worker(tid: int):
                try:
                    for step in range(8):
                        if stop_flag.is_set():
                            break
                        try:
                            b = vr.get_batch([step, (step + 15) % 90])
                            assert b.shape == (2, 72, 128, 3)
                        except RuntimeError:
                            # Expected once close() runs concurrently
                            break
                except BaseException as exc:
                    errors.append(exc)

            def poller():
                try:
                    while not stop_flag.is_set():
                        _ = vr.info
                        _ = vr.frame_count
                        _ = vr.last_error
                        _ = vr.is_opened()
                        try:
                            _ = vr.get_frame_timestamp([0, -1])
                        except RuntimeError:
                            break
                except BaseException as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=(0,), daemon=True),
                threading.Thread(target=worker, args=(1,), daemon=True),
                threading.Thread(target=poller, daemon=True),
            ]
            for t in threads:
                t.start()
            time.sleep(0.02)
            stop_flag.set()
            vr.close()
            for t in threads:
                t.join(timeout=5.0)

        assert not errors, f"Concurrent VideoReader raised: {errors}"
        gc.collect()
        assert metalcv.pool_stats().active_slots == 0


# ---------------------------------------------------------------------------
# 5. P2: Strict Python index type checking
# ---------------------------------------------------------------------------


class TestPythonIndexValidation:
    def test_rejects_float_bool_str_indices_and_accepts_np_int64(self, h264_bpyramid_path: Path):
        with metalcv.VideoReader(str(h264_bpyramid_path), resize=(64, 64), device="raw") as vr:
            for bad_list in ([1.9], [1.0], [True], ["0"], "01"):
                with pytest.raises(TypeError):
                    _ = vr.get_batch(bad_list)  # type: ignore[arg-type]

            for bad_idx in (1.9, True, False, "1"):
                with pytest.raises(TypeError):
                    _ = vr[bad_idx]  # type: ignore[index]
                with pytest.raises(TypeError):
                    _ = vr.get_frame_timestamp(bad_idx)  # type: ignore[arg-type]

            # np.int64 / integer arrays must still work cleanly
            b = vr.get_batch(np.array([0, 5, 10], dtype=np.int64))
            assert b.shape == (3, 64, 64, 3)
            with pytest.raises(TypeError):
                _ = b[True]  # type: ignore[index]
            with pytest.raises(TypeError):
                _ = b[1.5]  # type: ignore[index]
            del b

        with metalcv.VideoCapture(str(h264_bpyramid_path), resize=(64, 64), device="numpy") as cap:
            with pytest.raises(TypeError):
                cap.seek(1.9)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                cap.seek(True)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                cap.get_frame_timestamp(1.9)  # type: ignore[arg-type]
            assert cap.seek(np.int64(5))
            ok, f5 = cap.read()
            assert ok and decode_frame_id(f5) == 5
            del f5

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0


# ---------------------------------------------------------------------------
# 6. Complex Edit Lists (multi-segment, empty edit, time-scaled, repeated)
# ---------------------------------------------------------------------------


class TestComplexEditLists:
    def test_complex_elst_multisegment_empty_timescaled_repeated(self, tmp_path: Path):
        """Verify VideoReader & VideoCapture handle multi-segment, empty, time-scaled, and repeated elst."""
        base = CACHE_DIR / "audit_elst_base_30f.mp4"
        w, h, n = 320, 180, 30
        _encode_raw_frames(
            base,
            w,
            h,
            30,
            "rgb24",
            [
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-x264-params",
                "keyint=15:min-keyint=15:scenecut=0:bframes=2:b-adapt=0",
            ],
            (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
        )
        m_ts, med_ts = _read_mp4_timescales(base)
        # Read base elst media_time (CTS offset applied by FFmpeg) so media_time shifts align with raw media PTS
        raw_base = base.read_bytes()
        moov = _find_mp4_atom(raw_base, b"moov")
        assert moov is not None
        trak = _find_mp4_atom(raw_base, b"trak", moov[0] + 8, moov[1])
        assert trak is not None
        edts = _find_mp4_atom(raw_base, b"edts", trak[0] + 8, trak[1])
        assert edts is not None
        elst = _find_mp4_atom(raw_base, b"elst", edts[0] + 8, edts[1])
        assert elst is not None
        elst_ver = raw_base[elst[0] + 8]
        base_media_time = (
            struct.unpack(">i", raw_base[elst[0] + 20 : elst[0] + 24])[0]
            if elst_ver == 0
            else struct.unpack(">q", raw_base[elst[0] + 24 : elst[0] + 32])[0]
        )

        # Inspect actual raw frame PTS/duration in media timescale
        with av.open(str(base)) as c:
            s = c.streams.video[0]
            raw_pts = sorted(int(p.pts) for p in c.demux(s) if p.dts is not None)
        step = raw_pts[1] - raw_pts[0]
        # 10 frames in movie timescale
        seg_m_10 = int(round(10 * step * (m_ts / float(med_ts))))
        # 5 frames scaled to 2x duration (0.5x slow-mo)
        seg_m_5_slow = int(round(10 * step * (m_ts / float(med_ts))))

        cases = [
            # 1. Leading empty edit (0.5s) + [frames 5..14] + [frames 20..29] (multi-segment + empty)
            (
                "empty_and_multiseg",
                [
                    (m_ts // 2, -1, 1.0),
                    (seg_m_10 - 1, base_media_time + raw_pts[5], 1.0),
                    (seg_m_10 - 1, base_media_time + raw_pts[20], 1.0),
                ],
                list(range(5, 15)) + list(range(20, 30)),
                True,
            ),
            # 2. Repeated segment: [frames 2..11] played twice
            (
                "repeated_segment",
                [
                    (seg_m_10 - 1, base_media_time + raw_pts[2], 1.0),
                    (seg_m_10 - 1, base_media_time + raw_pts[2], 1.0),
                ],
                list(range(2, 12)) + list(range(2, 12)),
                False,
            ),
            # 3. Time-scaled edit: [frames 10..14] stretched 2x (slow-mo)
            (
                "timescaled_slowmo",
                [
                    (seg_m_5_slow - 1, base_media_time + raw_pts[10], 0.5),
                ],
                list(range(10, 15)),
                True,
            ),
        ]

        for name, entries, expected_ids, check_ts in cases:
            clip = _rewrite_mp4_elst_entries(base, tmp_path / f"complex_elst_{name}.mp4", entries)
            if name != "timescaled_slowmo":
                pyav_gt = decode_ground_truth_pyav(clip)
                pyav_ids = [decode_frame_id(pyav_gt[i]) for i in sorted(pyav_gt)]
                assert pyav_ids == expected_ids, f"{name}: PyAV sanity mismatch {pyav_ids} vs {expected_ids}"

            # Check VideoReader random-access frame IDs & timestamps
            with metalcv.VideoReader(str(clip), format="RGB", dtype="uint8", device="numpy") as vr:
                assert len(vr) == len(expected_ids), f"{name}: VR len {len(vr)} != {len(expected_ids)}"
                req = [0, len(expected_ids) // 2, -1, 1]
                batch = vr.get_batch(req)
                got_ids = [decode_frame_id(batch[i]) for i in range(len(req))]
                exp_req = [expected_ids[i] for i in req]
                assert got_ids == exp_req, f"{name}: VR batch IDs {got_ids} != {exp_req}"
                if check_ts:
                    ts0 = vr.get_frame_timestamp(0)
                    ts1 = vr.get_frame_timestamp(1)
                    assert ts1[0] > ts0[0]
                    if name == "empty_and_multiseg":
                        assert ts0[0] >= 0.49
                    elif name == "timescaled_slowmo":
                        assert abs((ts1[0] - ts0[0]) - (2.0 / 30.0)) < 5e-3

            # Check VideoCapture sequential output
            with metalcv.VideoCapture(str(clip), format="RGB", dtype="uint8", device="numpy") as cap:
                cap_ids = [decode_frame_id(f) for f in cap]
                assert cap_ids == expected_ids, f"{name}: VideoCapture IDs {cap_ids} != {expected_ids}"


# ---------------------------------------------------------------------------
# 7. Corrupted & Truncated Files on RandomAccessDecoder / VideoReader
# ---------------------------------------------------------------------------


class TestCorruptedAndTruncatedFiles:
    def test_video_reader_rejects_corrupted_and_truncated_files_cleanly(
        self, h264_bpyramid_path: Path, tmp_path: Path
    ):
        # 1. Empty 0-byte file
        empty_f = tmp_path / "empty.mp4"
        empty_f.write_bytes(b"")
        with pytest.raises(RuntimeError):
            metalcv.VideoReader(str(empty_f))

        # 2. Random garbage bytes
        garbage_f = tmp_path / "garbage.mp4"
        garbage_f.write_bytes(b"\x00\x11\x22\x33not_an_mp4_container" * 64)
        with pytest.raises(RuntimeError):
            metalcv.VideoReader(str(garbage_f))

        # 3. Truncated MP4 (only first 512 bytes)
        raw = h264_bpyramid_path.read_bytes()
        trunc_hdr = tmp_path / "trunc_hdr.mp4"
        trunc_hdr.write_bytes(raw[:512])
        with pytest.raises(RuntimeError):
            metalcv.VideoReader(str(trunc_hdr))

        # 4. Truncated mdat (moov intact at start, payload cut in half)
        trunc_mdat = tmp_path / "trunc_mdat.mp4"
        trunc_mdat.write_bytes(raw[: len(raw) // 2])
        try:
            vr = metalcv.VideoReader(str(trunc_mdat), device="numpy")
        except RuntimeError:
            vr = None
        if vr is not None:
            with vr:
                # Requesting a late frame beyond the truncated mdat must raise RuntimeError cleanly
                with pytest.raises(RuntimeError):
                    _ = vr.get_batch([len(vr) - 1])

        # 5. Corrupted NAL sample in intact container -> RuntimeError, no hang/crash
        with av.open(str(h264_bpyramid_path)) as c:
            s = c.streams.video[0]
            pkts = [(i, p.pos, p.size) for i, p in enumerate(c.demux(s)) if p.dts is not None]
        _, pos5, sz5 = pkts[5]
        buf = bytearray(raw)
        filler = b"\x0c" + b"\xff" * max(0, sz5 - 6) + b"\x80"
        buf[pos5 : pos5 + sz5] = struct.pack(">I", len(filler)) + filler
        corrupt_nal = tmp_path / "corrupt_nal.mp4"
        corrupt_nal.write_bytes(buf)
        with metalcv.VideoReader(str(corrupt_nal), device="numpy") as vr:
            with pytest.raises(RuntimeError):
                _ = vr.get_batch([5])

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0
