"""Permanent regression tests guarding metalcv algorithmic optimizations and edge cases.

Covers:
1. Short 1-frame / 2-frame `elst` edit-list start & end trims (30fps & 60fps) vs PyAV.
2. Open-GOP HEVC CRA + leading RASL backward span merge (`VideoReader` & `VideoCapture`).
3. Closed-GOP HEVC `IDR_W_RADL` + leading RADL anchoring (`VideoReader` & `VideoCapture`).
4. HEVC RPS DAG pruning (Apple `hevc_videotoolbox` TRAIL_R B-pyramid) + long-GOP POC wraparound.
5. `StreamDecoder` `prefetch_depth > 192` clamping and ring-buffer wraparound.
6. AV1 `get_batch` superframe frame-exactness and parallel fast-path latency.
7. Single-worker & multi-worker `StreamDecoder` fail-fast on corrupted/dropped frames (no deadlock).
"""

from __future__ import annotations

from fractions import Fraction
import gc
import math
import shutil
import struct
import subprocess
import time
from pathlib import Path

import av
import numpy as np
import pytest

import metalcv
from conftest import (
    CACHE_DIR,
    _encode_raw_frames,
    decode_frame_id,
    decode_ground_truth_pyav,
    make_indexed_rgb_frame,
)


# ---------------------------------------------------------------------------
# Helpers for MP4 atom / NAL inspection & synthetic fixture generation
# ---------------------------------------------------------------------------


def _find_mp4_atom(data: bytes, name: bytes, start: int = 0, end: int | None = None) -> tuple[int, int] | None:
    if end is None:
        end = len(data)
    pos = start
    while pos + 8 <= end:
        sz, tag = struct.unpack(">I4s", data[pos : pos + 8])
        if sz == 0:
            sz = end - pos
        elif sz == 1:
            if pos + 16 > end:
                return None
            sz = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
        if sz < 8 or pos + sz > end:
            return None
        if tag == name:
            return pos, pos + sz
        pos += sz
    return None


def _patch_mp4_elst_trim(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    fps: int,
    total_frames: int,
    trim_start_frames: int,
    trim_end_frames: int,
) -> Path:
    """Create a copy of `src_mp4` whose `elst` edit list trims exact start/end frames."""
    raw = src_mp4.read_bytes()
    moov = _find_mp4_atom(raw, b"moov")
    assert moov is not None, "Missing moov box"
    mvhd = _find_mp4_atom(raw, b"mvhd", moov[0] + 8, moov[1])
    assert mvhd is not None, "Missing mvhd box"
    mvhd_ver = raw[mvhd[0] + 8]
    movie_ts = struct.unpack(
        ">I", raw[mvhd[0] + (20 if mvhd_ver == 0 else 28) : mvhd[0] + (24 if mvhd_ver == 0 else 32)]
    )[0]

    trak = _find_mp4_atom(raw, b"trak", moov[0] + 8, moov[1])
    assert trak is not None, "Missing trak box"
    mdia = _find_mp4_atom(raw, b"mdia", trak[0] + 8, trak[1])
    assert mdia is not None, "Missing mdia box"
    mdhd = _find_mp4_atom(raw, b"mdhd", mdia[0] + 8, mdia[1])
    assert mdhd is not None, "Missing mdhd box"
    mdhd_ver = raw[mdhd[0] + 8]
    media_ts = struct.unpack(
        ">I", raw[mdhd[0] + (20 if mdhd_ver == 0 else 28) : mdhd[0] + (24 if mdhd_ver == 0 else 32)]
    )[0]

    edts = _find_mp4_atom(raw, b"edts", trak[0] + 8, trak[1])
    assert edts is not None, "Expected edts box on B-frame MP4"
    elst = _find_mp4_atom(raw, b"elst", edts[0] + 8, edts[1])
    assert elst is not None, "Expected elst box"

    elst_ver = raw[elst[0] + 8]
    if elst_ver == 0:
        _orig_seg_dur, media_time, rate = struct.unpack(">IiI", raw[elst[0] + 16 : elst[0] + 28])
    else:
        _orig_seg_dur, media_time, rate = struct.unpack(">QqI", raw[elst[0] + 16 : elst[0] + 36])

    kept_frames = total_frames - trim_start_frames - trim_end_frames
    assert kept_frames > 0
    # Floor duration in movie timescale so an end-trimmed frame's start PTS is strictly excluded.
    new_seg_dur = int(math.floor(kept_frames * movie_ts / float(fps)))
    if trim_end_frames > 0 and new_seg_dur * fps == kept_frames * movie_ts:
        # Step 1 movie tick earlier when exact division lands right on the trimmed frame's boundary.
        new_seg_dur -= 1
    new_media_time = media_time + round(trim_start_frames * media_ts / float(fps))

    buf = bytearray(raw)
    if elst_ver == 0:
        buf[elst[0] + 16 : elst[0] + 28] = struct.pack(">IiI", new_seg_dur, new_media_time, rate)
    else:
        buf[elst[0] + 16 : elst[0] + 36] = struct.pack(">QqI", new_seg_dur, new_media_time, rate)
    dst_mp4.write_bytes(buf)
    return dst_mp4


def _inspect_hevc_vcl_packets(video_path: Path) -> list[tuple[int, int, int, int]]:
    """Return list of `(decode_idx, first_vcl_nal_type, pts, pts_idx)` for an HEVC MP4."""
    raw_pkts: list[tuple[int, int, int]] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        ext = bytes(stream.codec_context.extradata or b"")
        nal_len_size = (ext[21] & 3) + 1 if len(ext) > 21 else 4
        for d_idx, pkt in enumerate(container.demux(stream)):
            if pkt.dts is None:
                continue
            b = bytes(pkt)
            pos = 0
            vcl_nt = -1
            while pos + nal_len_size + 2 <= len(b):
                nal_len = int.from_bytes(b[pos : pos + nal_len_size], "big")
                if nal_len < 2 or pos + nal_len_size + nal_len > len(b):
                    break
                nt = (b[pos + nal_len_size] >> 1) & 0x3F
                if nt <= 31:
                    vcl_nt = nt
                    break
                pos += nal_len_size + nal_len
            raw_pkts.append((d_idx, vcl_nt, int(pkt.pts)))

    pts_order = sorted(range(len(raw_pkts)), key=lambda i: raw_pkts[i][2])
    d_to_p = {d: p for p, d in enumerate(pts_order)}
    return [(d, nt, pts, d_to_p[d]) for d, nt, pts in raw_pkts]


def _assert_batch_exact(
    video_path: Path,
    indices: list[int],
    batch_np: np.ndarray,
    total_frames: int,
    *,
    id_mod: int | None = None,
    max_mae: float = 2.5,
) -> None:
    resolved = [i + total_frames if i < 0 else i for i in indices]
    assert batch_np.shape[0] == len(resolved)
    gt = decode_ground_truth_pyav(video_path, sorted(set(resolved)))
    for slot, idx in enumerate(resolved):
        got = batch_np[slot]
        expected = gt[idx]
        assert got.shape == expected.shape
        expected_id = (idx % id_mod) if id_mod else idx
        got_id = decode_frame_id(got)
        assert got_id == expected_id, (
            f"{video_path.name}: slot {slot} requested frame {idx} (id={expected_id}), got id={got_id}"
        )
        mae = float(np.mean(np.abs(got.astype(np.float32) - expected.astype(np.float32))))
        assert mae < max_mae, f"{video_path.name}: frame {idx} MAE={mae:.3f} >= {max_mae}"


# ---------------------------------------------------------------------------
# Cached synthetic test clips for regression tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def h264_elst_base_30fps() -> Path:
    out = CACHE_DIR / "reg_h264_elst_base_30fps_60f.mp4"
    w, h, n = 320, 180, 60
    return _encode_raw_frames(
        out,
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
            "18",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=normal",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def h264_elst_base_60fps() -> Path:
    out = CACHE_DIR / "reg_h264_elst_base_60fps_60f.mp4"
    w, h, n = 320, 180, 60
    return _encode_raw_frames(
        out,
        w,
        h,
        60,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=normal",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_open_gop_cra_rasl_path() -> Path:
    out = CACHE_DIR / "reg_hevc_open_gop_cra_rasl_90f.mp4"
    w, h, n = 320, 180, 90
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "open-gop=1:keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=1:log-level=error",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_closed_gop_idr_w_radl_path() -> Path:
    out = CACHE_DIR / "reg_hevc_closed_gop_idr_w_radl_90f.mp4"
    w, h, n = 320, 180, 90
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "no-open-gop=1:radl=2:keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=1:log-level=error",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_long_gop_poc_wrap_path() -> Path:
    """Single 320-frame HEVC GOP (MaxPicOrderCntLsb=256) crossing both 128 and 256 wraparound."""
    out = CACHE_DIR / "reg_hevc_long_gop_poc_wrap_320f.mp4"
    w, h, n = 320, 180, 320
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "no-open-gop=1:keyint=320:min-keyint=320:scenecut=0:bframes=3:b-adapt=0:b-pyramid=1:log-level=error",
        ],
        (make_indexed_rgb_frame(w, h, i & 0xFF, 256).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_vt_trail_r_bpyramid_path() -> Path:
    """Apple hevc_videotoolbox clip where leaf B-frames are TRAIL_R (exercises HEVC RPS DAG pruning)."""
    out = CACHE_DIR / "reg_hevc_vt_trail_r_120f.mp4"
    w, h, n = 640, 360, 120
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "hevc_videotoolbox",
            "-b:v",
            "4M",
            "-g",
            "30",
            "-bf",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def h264_elst_base_120fps() -> Path:
    out = CACHE_DIR / "reg_h264_elst_base_120fps_60f.mp4"
    w, h, n = 320, 180, 60
    return _encode_raw_frames(
        out,
        w,
        h,
        120,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=normal",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_open_gop_1080p_multiworker_path() -> Path:
    """1080p 5-GOP Open-GOP HEVC clip exercising multi-worker + GOP pair-merge on CRA+RASL."""
    out = CACHE_DIR / "reg_hevc_open_gop_1080p_150f.mp4"
    w, h, n = 1920, 1080, 150

    def _gen():
        for i in range(n):
            small = make_indexed_rgb_frame(320, 180, i, n)
            yield np.repeat(np.repeat(small, 6, axis=0), 6, axis=1).tobytes()

    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "open-gop=1:keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=1:log-level=error",
        ],
        _gen(),
    )


@pytest.fixture(scope="module")
def h264_deep_b16_path() -> Path:
    """Deep 16-frame B-pyramid H.264 clip verifying PTS-based drop detection never falsely stalls."""
    out = CACHE_DIR / "reg_h264_deep_b16_150f.mp4"
    w, h, n = 320, 180, 150
    return _encode_raw_frames(
        out,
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
            "22",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "keyint=75:min-keyint=75:scenecut=0:bframes=16:b-adapt=0:b-pyramid=normal",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def av1_multigop_120f_path() -> Path:
    """120-frame 4-GOP AV1 MP4 (libsvtav1) with alt-ref superframes for cross-GOP get_batch testing."""
    out = CACHE_DIR / "reg_av1_multigop_120f.mp4"
    w, h, n = 640, 360, 120
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libsvtav1",
            "-preset",
            "10",
            "-crf",
            "26",
            "-g",
            "30",
            "-pix_fmt",
            "yuv420p",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


# ---------------------------------------------------------------------------
# 1. Short 1-frame / 2-frame `elst` edit-list trim accuracy vs PyAV
# ---------------------------------------------------------------------------


class TestEditListElstTrims:
    @pytest.mark.parametrize(
        "trim_start,trim_end",
        [
            (0, 0),  # Untrimmed B-frame MP4 with standard CTS-offset elst (Direct VT fast path)
            (1, 0),  # 1-frame start trim (must reject Direct VT and match PyAV exactly)
            (2, 0),  # 2-frame start trim
            (0, 1),  # 1-frame end trim
            (0, 2),  # 2-frame end trim
            (1, 1),  # 1-frame start + 1-frame end trim
            (2, 2),  # 2-frame start + 2-frame end trim
        ],
    )
    def test_elst_trim_30fps_matches_pyav(
        self,
        h264_elst_base_30fps: Path,
        tmp_path: Path,
        trim_start: int,
        trim_end: int,
    ):
        clip = (
            h264_elst_base_30fps
            if (trim_start == 0 and trim_end == 0)
            else _patch_mp4_elst_trim(
                h264_elst_base_30fps,
                tmp_path / f"elst_30fps_s{trim_start}_e{trim_end}.mp4",
                fps=30,
                total_frames=60,
                trim_start_frames=trim_start,
                trim_end_frames=trim_end,
            )
        )

        pyav_gt = decode_ground_truth_pyav(clip)
        pyav_frames = [pyav_gt[i] for i in sorted(pyav_gt)]
        pyav_ids = [decode_frame_id(f) for f in pyav_frames]

        with metalcv.VideoCapture(str(clip), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            reported_count = cap.info.frame_count
            m_frames = [f.copy() for f in cap]
            m_ids = [decode_frame_id(f) for f in m_frames]

            expected_count = 60 - trim_start - trim_end
            assert reported_count == expected_count, (
                f"elst trim ({trim_start}, {trim_end}): info.frame_count={reported_count} != {expected_count}"
            )
            assert len(pyav_ids) == expected_count
            assert len(m_ids) == expected_count, (
                f"elst trim ({trim_start}, {trim_end}): expected {expected_count} frames, got {len(m_ids)}"
            )
            assert m_ids == pyav_ids, f"elst trim ({trim_start}, {trim_end}): IDs {m_ids[:5]}..{m_ids[-3:]} != {pyav_ids[:5]}..{pyav_ids[-3:]}"
            for check_pos in sorted({0, len(m_frames) // 2, len(m_frames) - 1}):
                mae = float(np.mean(np.abs(m_frames[check_pos].astype(np.float32) - pyav_frames[check_pos].astype(np.float32))))
                assert mae < 2.5, f"elst trim ({trim_start}, {trim_end}) pos={check_pos} MAE={mae:.3f}"

            # Verify edit-list-aware seek() lands on the exact edited frame index (not raw sample index!).
            for seek_pos in sorted({0, 1, 5, 30, expected_count - 1}):
                assert cap.seek(seek_pos), f"elst trim ({trim_start}, {trim_end}) seek({seek_pos}) failed"
                ok, sf = cap.read()
                assert ok, f"elst trim ({trim_start}, {trim_end}) read after seek({seek_pos}) failed"
                assert decode_frame_id(sf) == m_ids[seek_pos], (
                    f"elst trim ({trim_start}, {trim_end}) seek({seek_pos}): got id={decode_frame_id(sf)}, expected {m_ids[seek_pos]}"
                )

        # Verify RandomAccessDecoder / VideoReader honors the exact same edit-list visible range!
        with metalcv.VideoReader(str(clip), format="RGB", dtype="uint8", layout="HWC", device="numpy") as vr:
            assert len(vr) == expected_count
            assert vr.info.frame_count == expected_count
            batch_ends = vr.get_batch([0, -1])
            assert decode_frame_id(batch_ends[0]) == pyav_ids[0]
            assert decode_frame_id(batch_ends[1]) == pyav_ids[-1]

            req = [expected_count - 1, 0, 5, 5, -1, expected_count // 2]
            batch = vr.get_batch(req)
            for slot, ridx in enumerate(req):
                pos = ridx + expected_count if ridx < 0 else ridx
                assert decode_frame_id(batch[slot]) == pyav_ids[pos]
                mae = float(np.mean(np.abs(batch[slot].astype(np.float32) - pyav_frames[pos].astype(np.float32))))
                assert mae < 2.5

            ts0 = vr.get_frame_timestamp(0)
            assert abs(ts0[0] - 0.0) < 2e-3
            assert ts0[1] > ts0[0]

            with pytest.raises((IndexError, ValueError)):
                _ = vr.get_batch([expected_count])
            with pytest.raises((IndexError, ValueError)):
                _ = vr.get_batch([-(expected_count + 1)])
            with pytest.raises((IndexError, ValueError)):
                _ = vr[expected_count]

    @pytest.mark.parametrize("trim_start,trim_end", [(1, 0), (0, 1), (2, 2)])
    def test_elst_1frame_trim_60fps_matches_pyav(
        self,
        h264_elst_base_60fps: Path,
        tmp_path: Path,
        trim_start: int,
        trim_end: int,
    ):
        """60fps has 16.67ms frames; verify sub-20ms 1-frame elst trims, frame_count, and seek accuracy."""
        clip = _patch_mp4_elst_trim(
            h264_elst_base_60fps,
            tmp_path / f"elst_60fps_s{trim_start}_e{trim_end}.mp4",
            fps=60,
            total_frames=60,
            trim_start_frames=trim_start,
            trim_end_frames=trim_end,
        )
        pyav_gt = decode_ground_truth_pyav(clip)
        pyav_ids = [decode_frame_id(pyav_gt[i]) for i in sorted(pyav_gt)]
        expected_count = 60 - trim_start - trim_end

        with metalcv.VideoCapture(str(clip), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            assert cap.info.frame_count == expected_count
            m_ids = [decode_frame_id(f) for f in cap]
            assert len(m_ids) == expected_count
            assert m_ids == pyav_ids
            for seek_pos in (0, 1, 5, expected_count - 1):
                assert cap.seek(seek_pos)
                ok, sf = cap.read()
                assert ok and decode_frame_id(sf) == m_ids[seek_pos]

        with metalcv.VideoReader(str(clip), format="RGB", dtype="uint8", layout="HWC", device="numpy") as vr:
            assert len(vr) == expected_count
            assert vr.info.frame_count == expected_count
            ends = vr.get_batch([0, -1])
            assert decode_frame_id(ends[0]) == pyav_ids[0]
            assert decode_frame_id(ends[1]) == pyav_ids[-1]

    @pytest.mark.parametrize("trim_start,trim_end", [(1, 0), (0, 1), (2, 2)])
    def test_elst_1frame_trim_120fps_and_seek_matches_pyav(
        self,
        h264_elst_base_120fps: Path,
        tmp_path: Path,
        trim_start: int,
        trim_end: int,
    ):
        """120fps has 8.33ms frames; verify high-fps 1-frame elst trims, frame_count, and seek."""
        clip = _patch_mp4_elst_trim(
            h264_elst_base_120fps,
            tmp_path / f"elst_120fps_s{trim_start}_e{trim_end}.mp4",
            fps=120,
            total_frames=60,
            trim_start_frames=trim_start,
            trim_end_frames=trim_end,
        )
        pyav_gt = decode_ground_truth_pyav(clip)
        pyav_ids = [decode_frame_id(pyav_gt[i]) for i in sorted(pyav_gt)]
        expected_count = 60 - trim_start - trim_end

        with metalcv.VideoCapture(str(clip), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            assert cap.info.frame_count == expected_count
            m_ids = [decode_frame_id(f) for f in cap]
            assert m_ids == pyav_ids
            for seek_pos in (0, 1, 5, expected_count - 1):
                assert cap.seek(seek_pos)
                ok, sf = cap.read()
                assert ok and decode_frame_id(sf) == m_ids[seek_pos]

        with metalcv.VideoReader(str(clip), format="RGB", dtype="uint8", layout="HWC", device="numpy") as vr:
            assert len(vr) == expected_count
            assert vr.info.frame_count == expected_count
            ends = vr.get_batch([0, -1])
            assert decode_frame_id(ends[0]) == pyav_ids[0]
            assert decode_frame_id(ends[1]) == pyav_ids[-1]


# ---------------------------------------------------------------------------
# 2. Open-GOP HEVC CRA + RASL backward span merge
# ---------------------------------------------------------------------------


class TestOpenGopCraRasl:
    def test_open_gop_cra_rasl_backward_span_merge_and_seek(self, hevc_open_gop_cra_rasl_path: Path):
        pkts = _inspect_hevc_vcl_packets(hevc_open_gop_cra_rasl_path)
        cras = [(d, p) for d, nt, _pts, p in pkts if nt == 21]
        rasls = [(d, p) for d, nt, _pts, p in pkts if nt in (8, 9)]
        assert len(cras) >= 2, f"Expected >=2 CRA frames in Open-GOP clip, found {cras}"
        assert len(rasls) >= 2, f"Expected >=2 leading RASL frames in Open-GOP clip, found {rasls}"

        cra1_p, cra2_p = cras[0][1], cras[1][1]
        rasl1_p, rasl2_p = rasls[0][1], rasls[1][1]
        assert rasl1_p < cra1_p and rasl2_p < cra2_p

        batch_cases = [
            # CRA + its leading RASL (triggers backward span merge of CRA span with prior GOP!)
            [cra1_p, rasl1_p],
            # GOP 0 + CRA1 + RASL1 + GOP 1 trailing (triggers multi-span backward merge)
            [5, cra1_p, rasl1_p, cra1_p + 5],
            # Reverse order across BOTH Open-GOP CRA+RASL boundaries
            [cra2_p, rasl2_p, cra1_p, rasl1_p, 0],
            # Duplicates & negative indices mixed with CRA/RASL
            [rasl1_p, cra1_p, rasl1_p, rasl2_p, cra2_p, -1],
            # Only leading RASLs from both boundaries
            [rasl1_p, rasl2_p],
        ]

        with metalcv.VideoReader(str(hevc_open_gop_cra_rasl_path), device="numpy") as vr:
            assert len(vr) == 90
            for indices in batch_cases:
                batch = vr.get_batch(indices)
                _assert_batch_exact(hevc_open_gop_cra_rasl_path, indices, batch, 90)

            # Sequential single-frame access stepping directly across RASL -> CRA -> trailing
            for idx in [rasl1_p, cra1_p, cra1_p + 1, rasl2_p, cra2_p]:
                f = vr[idx]
                assert decode_frame_id(f) == idx

        # StreamDecoder sequential decode + seeking directly onto RASL and CRA frames
        with metalcv.VideoCapture(str(hevc_open_gop_cra_rasl_path), device="numpy") as cap:
            seq_ids = [decode_frame_id(f) for f in cap]
            assert seq_ids == list(range(90))

            for seek_target in (rasl1_p, cra1_p, rasl2_p, cra2_p, 0):
                assert cap.seek(seek_target)
                ok, frame = cap.read()
                assert ok
                assert decode_frame_id(frame) == seek_target

    def test_open_gop_1080p_multiworker_pair_merge_and_seek(
        self, hevc_open_gop_1080p_multiworker_path: Path
    ):
        """Exercise multi-worker + GOP pair-merge (1080p, 5 GOPs, 224x224) on Open-GOP CRA+RASL."""
        pkts = _inspect_hevc_vcl_packets(hevc_open_gop_1080p_multiworker_path)
        cras = [p for _d, nt, _pts, p in pkts if nt == 21]
        rasls = [p for _d, nt, _pts, p in pkts if nt in (8, 9)]
        assert len(cras) >= 4 and len(rasls) >= 4

        with metalcv.VideoCapture(
            str(hevc_open_gop_1080p_multiworker_path), resize=(224, 224), device="numpy"
        ) as cap:
            seq_ids = [decode_frame_id(f) for f in cap]
            assert seq_ids == list(range(150))
            for seek_target in (rasls[0], cras[0], rasls[2], cras[2], 149, 0):
                assert cap.seek(seek_target)
                ok, frame = cap.read()
                assert ok and decode_frame_id(frame) == seek_target


# ---------------------------------------------------------------------------
# 3. Closed-GOP HEVC IDR_W_RADL + RADL anchoring
# ---------------------------------------------------------------------------


class TestClosedGopIdrWRadl:
    def test_closed_gop_idr_w_radl_frame_exact(self, hevc_closed_gop_idr_w_radl_path: Path):
        pkts = _inspect_hevc_vcl_packets(hevc_closed_gop_idr_w_radl_path)
        idrs = [(d, p) for d, nt, _pts, p in pkts if nt == 19]  # IDR_W_RADL
        radls = [(d, p) for d, nt, _pts, p in pkts if nt in (6, 7)]  # RADL_N / RADL_R
        assert len(idrs) >= 2, f"Expected >=2 IDR_W_RADL frames, found {idrs}"
        assert len(radls) >= 4, f"Expected >=4 leading RADL frames, found {radls}"

        idr1_p, idr2_p = idrs[0][1], idrs[1][1]
        radl1_ps = sorted(p for _d, p in radls if p < idr1_p)
        radl2_ps = sorted(p for _d, p in radls if idr1_p < p < idr2_p)
        assert len(radl1_ps) >= 2 and len(radl2_ps) >= 2

        batch_cases = [
            radl1_ps,
            radl2_ps,
            [*radl1_ps, idr1_p, idr1_p + 3],
            [idr2_p, *reversed(radl2_ps), idr1_p, *reversed(radl1_ps), 0],
            [radl1_ps[0], radl2_ps[0], radl1_ps[0], -1],
        ]

        with metalcv.VideoReader(str(hevc_closed_gop_idr_w_radl_path), device="numpy") as vr:
            assert len(vr) == 90
            for indices in batch_cases:
                batch = vr.get_batch(indices)
                _assert_batch_exact(hevc_closed_gop_idr_w_radl_path, indices, batch, 90)

        with metalcv.VideoCapture(str(hevc_closed_gop_idr_w_radl_path), device="numpy") as cap:
            seq_ids = [decode_frame_id(f) for f in cap]
            assert seq_ids == list(range(90))
            for seek_target in (radl1_ps[0], idr1_p, radl2_ps[0], idr2_p):
                assert cap.seek(seek_target)
                ok, frame = cap.read()
                assert ok
                assert decode_frame_id(frame) == seek_target


# ---------------------------------------------------------------------------
# 4. HEVC RPS pruning + long-GOP POC wraparound
# ---------------------------------------------------------------------------


class TestHevcRpsAndPocWraparound:
    def test_long_gop_hevc_poc_wraparound_frame_exact(self, hevc_long_gop_poc_wrap_path: Path):
        """Verify ITU-T H.265 Section 8.3.1 POC wraparound (MaxPicOrderCntLsb=256) in a 320-frame GOP."""
        # Confirm SPS uses log2_max_pic_order_cnt_lsb = 8 (MaxPicOrderCntLsb = 256 < 320 frames).
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            res = subprocess.run(
                [ffmpeg, "-i", str(hevc_long_gop_poc_wrap_path), "-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"],
                capture_output=True,
                text=True,
            )
            poc_lines = [ln for ln in res.stderr.splitlines() if "log2_max_pic_order_cnt_lsb_minus4" in ln]
            assert poc_lines, "Expected log2_max_pic_order_cnt_lsb_minus4 in SPS trace"
            assert "= 4" in poc_lines[0], f"Expected MaxPicOrderCntLsb=256 (minus4=4), got: {poc_lines[0]}"

        cases = [
            [280],
            [319],
            [0, 5, 127, 128, 129, 255, 256, 257, 300, 319],
            [315, 260, 135, 10],
            [256, 128, 256, -1],
        ]
        with metalcv.VideoReader(str(hevc_long_gop_poc_wrap_path), device="numpy") as vr:
            assert len(vr) == 320
            for indices in cases:
                batch = vr.get_batch(indices)
                _assert_batch_exact(hevc_long_gop_poc_wrap_path, indices, batch, 320, id_mod=256)

    def test_hevc_videotoolbox_trail_r_rps_pruning_frame_exact(self, hevc_vt_trail_r_bpyramid_path: Path):
        """Apple hevc_videotoolbox marks leaf B-frames as TRAIL_R(1); verify RPS DAG pruning accuracy."""
        pkts = _inspect_hevc_vcl_packets(hevc_vt_trail_r_bpyramid_path)
        trail_r_count = sum(1 for _d, nt, _pts, _p in pkts if nt == 1)
        assert trail_r_count >= 80, f"Expected TRAIL_R-heavy VT HEVC stream, got {trail_r_count} TRAIL_R packets"

        cases = [
            [5, 35, 65, 95],
            [119, 89, 59, 29, 0],
            [10, 28, 29, 30, 31, 58, 59, 60, 61],
            [15, 15, 75, -1, 0],
        ]
        with metalcv.VideoReader(str(hevc_vt_trail_r_bpyramid_path), device="numpy") as vr:
            assert len(vr) == 120
            for indices in cases:
                batch = vr.get_batch(indices)
                _assert_batch_exact(hevc_vt_trail_r_bpyramid_path, indices, batch, 120)


# ---------------------------------------------------------------------------
# 5. `prefetch_depth > 192` clamping and ring-buffer wraparound
# ---------------------------------------------------------------------------


class TestPrefetchDepthClamping:
    @pytest.mark.parametrize("prefetch_depth", [256, 512])
    def test_large_prefetch_depth_single_worker_ring_wrap(
        self, leak_test_500f_path: Path, prefetch_depth: int
    ):
        """prefetch_depth > 192 (kStreamRingSize - 64) must clamp safely without UB or ring collision."""
        gc.collect()
        with metalcv.VideoCapture(
            str(leak_test_500f_path),
            format="RGB",
            dtype="uint8",
            layout="HWC",
            device="numpy",
            prefetch_depth=prefetch_depth,
        ) as cap:
            count = 0
            for frame in cap:
                if count % 25 == 0 or count in (191, 192, 193, 255, 256, 257, 499):
                    assert decode_frame_id(frame) == (count & 0xFF), f"Mismatch at frame {count}"
                count += 1
            assert count == 500

            assert cap.seek(300)
            ok, f300 = cap.read()
            assert ok and decode_frame_id(f300) == (300 & 0xFF)

        del f300, frame
        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_large_prefetch_depth_multi_worker_4k(self, hevc_8bit_4k_path: Path):
        """Verify prefetch_depth=300 clamps cleanly on multi-worker 4K Direct VT path."""
        gc.collect()
        with metalcv.VideoCapture(
            str(hevc_8bit_4k_path),
            resize=(224, 224),
            format="RGB",
            dtype="uint8",
            layout="HWC",
            device="numpy",
            prefetch_depth=300,
        ) as cap:
            ids = [decode_frame_id(f) for f in cap]
            assert ids == list(range(150))

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0


# ---------------------------------------------------------------------------
# 6. AV1 `get_batch` frame-exactness + fast-path latency
# ---------------------------------------------------------------------------


class TestAv1GetBatchFastPath:
    def test_av1_multigop_frame_exact_and_fast_path_latency(self, av1_multigop_120f_path: Path):
        """Ensure AV1 superframes are never wrongly skipped and cross-GOP get_batch stays on fast path."""
        cases = [
            [0, 1, 2, 3, 4, 15, 29, 30, 31, 45, 59, 60, 61, 89, 90, 91, 119],
            [5, 35, 65, 95],
            [118, 88, 58, 28, 2],
            [35, 5, 35, -1, 0],
        ]

        try:
            vr = metalcv.VideoReader(str(av1_multigop_120f_path), device="numpy")
        except RuntimeError as exc:
            if "-12906" in str(exc):
                pytest.skip(f"No VideoToolbox AV1 decoder available on this host/VM: {exc}")
            raise

        with vr:
            assert len(vr) == 120
            for indices in cases:
                batch = vr.get_batch(indices)
                _assert_batch_exact(av1_multigop_120f_path, indices, batch, 120)

            # Warmup + measure median cross-GOP get_batch(4) latency (guards against fallback regressions).
            probe_indices = [5, 35, 65, 95]
            _ = vr.get_batch(probe_indices, resize=(224, 224), dtype="float16", layout="NCHW")
            samples_ms: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                out = vr.get_batch(probe_indices, resize=(224, 224), dtype="float16", layout="NCHW")
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
                assert out.shape == (4, 3, 224, 224)

            median_ms = sorted(samples_ms)[1]
            # Typical M4 Pro latency is ~5-15 ms; 500 ms catches catastrophic fallback stalls without CI flakiness.
            assert median_ms < 500.0, (
                f"AV1 cross-GOP get_batch(4) latency regressed: median={median_ms:.1f} ms (samples={samples_ms})"
            )

        # Also guard AV1 multi-worker Direct VT streaming & seeking.
        with metalcv.VideoCapture(str(av1_multigop_120f_path), device="numpy") as cap:
            seq_ids = [decode_frame_id(f) for f in cap]
            assert seq_ids == list(range(120))
            for seek_target in (0, 35, 60, 119):
                assert cap.seek(seek_target)
                ok, frame = cap.read()
                assert ok and decode_frame_id(frame) == seek_target


# ---------------------------------------------------------------------------
# 7. Single-worker & multi-worker corrupted/dropped frame fail-fast (no deadlock)
# ---------------------------------------------------------------------------


class TestStreamDecoderCorruptedFailFast:
    @staticmethod
    def _find_hevc_vcl_offset(pkt_bytes: bytes) -> tuple[int, int]:
        pos = 0
        while pos + 6 <= len(pkt_bytes):
            nal_len = struct.unpack(">I", pkt_bytes[pos : pos + 4])[0]
            nt = (pkt_bytes[pos + 4] >> 1) & 0x3F
            if nt <= 31:
                return pos + 4, nt
            pos += 4 + nal_len
        raise AssertionError("No VCL NAL found in HEVC packet")

    @pytest.mark.parametrize("prefetch_depth", [4, 180])
    def test_single_worker_corrupted_sample_fails_fast_no_deadlock(
        self, leak_test_500f_path: Path, tmp_path: Path, prefetch_depth: int
    ):
        """Corrupting sample 10 in a 500-frame single-worker stream must fail fast, not deadlock or wait for EOF."""
        with av.open(str(leak_test_500f_path)) as c:
            s = c.streams.video[0]
            pkts = [(i, p.pos, p.size) for i, p in enumerate(c.demux(s)) if p.dts is not None]
        _, pos10, sz10 = pkts[10]

        buf = bytearray(leak_test_500f_path.read_bytes())
        # Replace sample 10 with H.264 Filler Data NAL (no VCL slice).
        filler = b"\x0c" + b"\xff" * max(0, sz10 - 6) + b"\x80"
        pkt = struct.pack(">I", len(filler)) + filler
        assert len(pkt) == sz10
        buf[pos10 : pos10 + sz10] = pkt
        corrupt_path = tmp_path / f"single_worker_corrupt_p{prefetch_depth}.mp4"
        corrupt_path.write_bytes(buf)

        gc.collect()
        t0 = time.perf_counter()
        with metalcv.VideoCapture(str(corrupt_path), device="numpy", prefetch_depth=prefetch_depth) as cap:
            decoded = [decode_frame_id(f) for f in cap]
            err = cap.last_error
        elapsed = time.perf_counter() - t0

        assert elapsed < 2.0, f"Single-worker corrupted stream stalled ({elapsed:.2f}s)"
        assert decoded == list(range(10)), (
            f"Expected exact valid prefix [0..9] before corrupted sample 10, got {decoded}"
        )
        assert err != "", "Expected non-empty last_error on corrupted frame"

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_deep_b16_pyramid_no_false_drop_or_stall(self, h264_deep_b16_path: Path):
        """16-frame B-pyramid must decode all 150 frames cleanly with zero false drop errors or stalls."""
        t0 = time.perf_counter()
        with metalcv.VideoCapture(str(h264_deep_b16_path), device="numpy", prefetch_depth=4) as cap:
            ids = [decode_frame_id(f) for f in cap]
            err = cap.last_error
        elapsed = time.perf_counter() - t0
        assert ids == list(range(150))
        assert err == ""
        assert elapsed < 2.0, f"Deep bframes=16 stream stalled ({elapsed:.2f}s)"

    @pytest.mark.parametrize("prefetch_depth", [4, 180])
    def test_single_worker_hevc_bla_rasl_drop_fails_fast(
        self, hevc_open_gop_cra_rasl_path: Path, tmp_path: Path, prefetch_depth: int
    ):
        """Patching CRA(21)->BLA_W_LP(16) forces VT to drop the leading RASL; single-worker must fail fast."""
        with av.open(str(hevc_open_gop_cra_rasl_path)) as c:
            s = c.streams.video[0]
            pkts = [(i, p.pos, p.size, bytes(p)) for i, p in enumerate(c.demux(s)) if p.dts is not None]

        cra_pkt = None
        for entry in pkts:
            off, nt = self._find_hevc_vcl_offset(entry[3])
            if nt == 21:
                cra_pkt = (entry[0], entry[1], off)
                break
        assert cra_pkt is not None

        buf = bytearray(hevc_open_gop_cra_rasl_path.read_bytes())
        buf[cra_pkt[1] + cra_pkt[2]] = 16 << 1  # BLA_W_LP -> NoRaslOutputFlag=1
        patched = tmp_path / f"single_worker_bla_drop_p{prefetch_depth}.mp4"
        patched.write_bytes(buf)

        gc.collect()
        t0 = time.perf_counter()
        with metalcv.VideoCapture(str(patched), device="numpy", prefetch_depth=prefetch_depth) as cap:
            decoded = [decode_frame_id(f) for f in cap]
            err = cap.last_error
        elapsed = time.perf_counter() - t0

        assert elapsed < 2.0, f"Single-worker BLA/RASL drop stalled ({elapsed:.2f}s)"
        assert len(decoded) < 60, f"Expected fail-fast near GOP 1 CRA/RASL, decoded {len(decoded)}/90"
        assert err != ""

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_multi_worker_4k_corrupted_sample_fails_fast(
        self, hevc_8bit_4k_path: Path, tmp_path: Path
    ):
        """Multi-worker 4K stream with corrupted sample 10 must fail fast consistently without hanging."""
        with av.open(str(hevc_8bit_4k_path)) as c:
            s = c.streams.video[0]
            pkts = [(i, p.pos, p.size) for i, p in enumerate(c.demux(s)) if p.dts is not None]
        _, pos10, sz10 = pkts[10]

        buf = bytearray(hevc_8bit_4k_path.read_bytes())
        aud = struct.pack(">I", 3) + bytes([(35 << 1), 0x01, 0x10])
        fd_len = sz10 - len(aud) - 4
        fd = struct.pack(">I", fd_len) + bytes([(38 << 1), 0x01]) + b"\xff" * (fd_len - 3) + b"\x80"
        assert len(aud) + len(fd) == sz10
        buf[pos10 : pos10 + sz10] = aud + fd
        corrupt_4k = tmp_path / "multi_worker_4k_corrupt.mp4"
        corrupt_4k.write_bytes(buf)

        gc.collect()
        t0 = time.perf_counter()
        with metalcv.VideoCapture(
            str(corrupt_4k), resize=(224, 224), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap:
            decoded = [decode_frame_id(f) for f in cap]
            err = cap.last_error
        elapsed = time.perf_counter() - t0

        assert elapsed < 3.0, f"Multi-worker 4K corrupted stream stalled ({elapsed:.2f}s)"
        assert len(decoded) <= 20, f"Expected fail-fast around frame 10, decoded {len(decoded)}/150"
        assert err != ""

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_multi_worker_4k_late_gop_corruption_preserves_earlier_frames(
        self, hevc_8bit_4k_path: Path, tmp_path: Path
    ):
        """Corrupting the final frame (149) on 4K multi-worker must still yield valid frames 0..148."""
        with av.open(str(hevc_8bit_4k_path)) as c:
            s = c.streams.video[0]
            pkts = [(i, p.pos, p.size) for i, p in enumerate(c.demux(s)) if p.dts is not None]
        _, pos_last, sz_last = pkts[-1]

        buf = bytearray(hevc_8bit_4k_path.read_bytes())
        aud = struct.pack(">I", 3) + bytes([(35 << 1), 0x01, 0x10])
        fd_len = sz_last - len(aud) - 4
        fd = struct.pack(">I", fd_len) + bytes([(38 << 1), 0x01]) + b"\xff" * (fd_len - 3) + b"\x80"
        buf[pos_last : pos_last + sz_last] = aud + fd
        corrupt_last = tmp_path / "multi_worker_4k_corrupt_last.mp4"
        corrupt_last.write_bytes(buf)

        gc.collect()
        with metalcv.VideoCapture(
            str(corrupt_last), resize=(224, 224), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap:
            decoded = [decode_frame_id(f) for f in cap]
            err = cap.last_error

        assert decoded == list(range(149)), f"Expected all 149 valid earlier frames, got {len(decoded)}"
        assert "pts_idx=149" in err and "OSStatus" in err

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_multi_worker_4k_ref_frame_corruption_preserves_root_cause_error(
        self, hevc_8bit_4k_path: Path, tmp_path: Path
    ):
        """Corrupting reference P-frame d=1 (pts_idx=4) must fail fast and preserve root-cause OSStatus error."""
        with av.open(str(hevc_8bit_4k_path)) as c:
            s = c.streams.video[0]
            pkts = [(i, p.pos, p.size) for i, p in enumerate(c.demux(s)) if p.dts is not None]
        _, pos1, sz1 = pkts[1]

        buf = bytearray(hevc_8bit_4k_path.read_bytes())
        aud = struct.pack(">I", 3) + bytes([(35 << 1), 0x01, 0x10])
        fd_len = sz1 - len(aud) - 4
        fd = struct.pack(">I", fd_len) + bytes([(38 << 1), 0x01]) + b"\xff" * (fd_len - 3) + b"\x80"
        buf[pos1 : pos1 + sz1] = aud + fd
        corrupt_ref = tmp_path / "multi_worker_4k_corrupt_ref1.mp4"
        corrupt_ref.write_bytes(buf)

        gc.collect()
        t0 = time.perf_counter()
        with metalcv.VideoCapture(
            str(corrupt_ref), resize=(224, 224), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap:
            decoded = [decode_frame_id(f) for f in cap]
            err = cap.last_error
        elapsed = time.perf_counter() - t0

        assert elapsed < 3.0
        assert decoded == [0]
        assert "OSStatus" in err and "silently dropped" not in err

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0


# ---------------------------------------------------------------------------
# 8. VFR real presentation timestamps (VideoReader + VideoCapture CAP_PROP_POS_MSEC)
# ---------------------------------------------------------------------------


def _build_vfr_fast_then_slow_mp4(dst: Path) -> Path:
    """Create a 60-frame VFR H.264 MP4: frames 0..29 @ 30fps (0..1s), 30..59 @ 15fps (1..3s)."""
    w, h, n = 320, 180, 60
    tb = Fraction(1, 30000)
    with av.open(str(dst), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "18", "x264-params": "keyint=30:min-keyint=30:scenecut=0:bframes=2"}
        stream.time_base = tb
        stream.codec_context.time_base = tb

        pts = 0
        for i in range(n):
            rgb = make_indexed_rgb_frame(w, h, i, n)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = pts
            frame.time_base = tb
            pts += 1000 if i < 30 else 2000  # 1/30s then 1/15s
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return dst


class TestVfrTimestamps:
    def test_vfr_video_reader_and_capture_timestamps_and_msec_seek(self, tmp_path: Path):
        vfr_path = _build_vfr_fast_then_slow_mp4(tmp_path / "vfr_fast_slow_60f.mp4")

        # Ground-truth PTS from PyAV
        pyav_pts: list[float] = []
        with av.open(str(vfr_path)) as c:
            for f in c.decode(video=0):
                pyav_pts.append(float(f.pts * f.time_base))
        assert len(pyav_pts) == 60
        assert abs(pyav_pts[0] - 0.0) < 1e-3
        assert abs(pyav_pts[30] - 1.0) < 1e-3
        assert abs(pyav_pts[59] - (1.0 + 29.0 / 15.0)) < 1e-3

        # 1. VideoReader.get_frame_timestamp uses true PTS & duration (not idx / nominal_fps!)
        with metalcv.VideoReader(str(vfr_path), device="numpy") as vr:
            assert len(vr) == 60
            ts30 = vr.get_frame_timestamp(30)
            assert abs(ts30[0] - 1.0) < 2e-3, f"Expected frame 30 at 1.000s, got {ts30}"
            assert abs((ts30[1] - ts30[0]) - (1.0 / 15.0)) < 5e-3

            all_ts = vr.get_frame_timestamp(range(60))
            assert len(all_ts) == 60
            for idx, (start_s, end_s) in enumerate(all_ts):
                assert abs(start_s - pyav_pts[idx]) < 2e-3, (
                    f"VFR VideoReader ts mismatch at frame {idx}: got {start_s:.6f}, PyAV={pyav_pts[idx]:.6f}"
                )
                assert end_s > start_s
            # Negative indexing
            assert vr.get_frame_timestamp(-1) == all_ts[59]
            with pytest.raises((IndexError, ValueError)):
                _ = vr.get_frame_timestamp(60)

        # 2. VideoCapture CAP_PROP_POS_MSEC read & millisecond seek on VFR
        with metalcv.VideoCapture(str(vfr_path), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            assert abs(cap.get(metalcv.CAP_PROP_POS_MSEC) - 0.0) < 2.0

            for idx in range(60):
                ok, f = cap.read()
                assert ok
                assert decode_frame_id(f) == idx
                pos_ms = cap.get(metalcv.CAP_PROP_POS_MSEC)
                assert abs(pos_ms - pyav_pts[idx] * 1000.0) < 2.0, (
                    f"VFR CAP_PROP_POS_MSEC mismatch after frame {idx}: got {pos_ms:.2f}ms, expected {pyav_pts[idx]*1000:.2f}ms"
                )

            # Millisecond seek right to the 1.000s VFR transition -> frame 30 (NOT frame 15/20!)
            assert cap.set(metalcv.CAP_PROP_POS_MSEC, 1000.0)
            assert int(cap.get(metalcv.CAP_PROP_POS_FRAMES)) == 30
            assert abs(cap.get(metalcv.CAP_PROP_POS_MSEC) - 1000.0) < 2.0
            ok, f30 = cap.read()
            assert ok and decode_frame_id(f30) == 30
            assert abs(cap.get(metalcv.CAP_PROP_POS_MSEC) - 1000.0) < 2.0

            # Mid-frame timestamp (1030ms lies inside frame 30's [1000ms, 1066.7ms) display window)
            assert cap.set(metalcv.CAP_PROP_POS_MSEC, 1030.0)
            assert int(cap.get(metalcv.CAP_PROP_POS_FRAMES)) == 30
            ok, f30_mid = cap.read()
            assert ok and decode_frame_id(f30_mid) == 30

            # Slow half seek: 2000.0ms -> frame 45 (1.0s + 15 * 1/15s)
            assert cap.set(metalcv.CAP_PROP_POS_MSEC, 2000.0)
            assert int(cap.get(metalcv.CAP_PROP_POS_FRAMES)) == 45
            ok, f45 = cap.read()
            assert ok and decode_frame_id(f45) == 45
            assert abs(cap.get(metalcv.CAP_PROP_POS_MSEC) - 2000.0) < 2.0

            # Invalid / out-of-range millisecond seeks return False
            assert cap.set(metalcv.CAP_PROP_POS_MSEC, -5.0) is False
            assert cap.set(metalcv.CAP_PROP_POS_MSEC, 99999.0) is False

    def test_elst_trimmed_clip_msec_seek_and_timestamps_on_fallback_path(
        self, h264_elst_base_30fps: Path, tmp_path: Path
    ):
        """Verify AVAssetReader fallback path (elst-trimmed clip) also reports edited CAP_PROP_POS_MSEC."""
        trimmed = _patch_mp4_elst_trim(
            h264_elst_base_30fps,
            tmp_path / "elst_msec_30fps_s2_e2.mp4",
            fps=30,
            total_frames=60,
            trim_start_frames=2,
            trim_end_frames=2,
        )
        with metalcv.VideoCapture(str(trimmed), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            assert cap.frame_count == 56
            # Seek to 500ms -> edited frame 15 -> raw frame ID 17!
            assert cap.set(metalcv.CAP_PROP_POS_MSEC, 500.0)
            assert int(cap.get(metalcv.CAP_PROP_POS_FRAMES)) == 15
            assert abs(cap.get(metalcv.CAP_PROP_POS_MSEC) - 500.0) < 3.0
            ok, f = cap.read()
            assert ok and decode_frame_id(f) == 17


# ---------------------------------------------------------------------------
# 9. DualGateBufferPool configurable idle byte budget
# ---------------------------------------------------------------------------


class TestBufferPoolIdleByteBudget:
    def test_eager_idle_byte_budget_on_slot_release_and_same_size_reuse(
        self, h264_bpyramid_path: Path
    ):
        orig_budget = metalcv.pool_soft_max_idle_bytes()
        try:
            gc.collect()
            metalcv.pool_trim()
            # Default budget is 64 MiB (67,108,864 bytes)
            assert orig_budget == 64 * 1024 * 1024

            with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
                # 1. Within-budget 37.5 MiB batch stays warm on release for zero-alloc same-size reuse
                b1 = vr.get_batch(
                    list(range(8)), resize=(640, 640), format="RGB", dtype="float32", layout="HWC"
                )
                assert b1.nbytes == 8 * 640 * 640 * 3 * 4
                del b1
                gc.collect()

                st_after_b1 = metalcv.pool_stats()
                assert st_after_b1.active_slots == 0
                assert 35 * 1024 * 1024 <= st_after_b1.idle_bytes <= orig_budget

                alloc_before_b2 = st_after_b1.allocated_count
                reclaim_before_b2 = st_after_b1.reclaimed_count
                b2 = vr.get_batch(
                    list(range(8, 16)), resize=(640, 640), format="RGB", dtype="float32", layout="HWC"
                )
                st_during_b2 = metalcv.pool_stats()
                assert st_during_b2.reclaimed_count == reclaim_before_b2 + 1
                assert st_during_b2.allocated_count == alloc_before_b2
                del b2
                gc.collect()

                # 2. Oversized 75 MiB batch under 64 MiB default budget is EAGERLY evicted on release!
                b_over = vr.get_batch(
                    list(range(16)), resize=(640, 640), format="RGB", dtype="float32", layout="HWC"
                )
                assert b_over.nbytes == 16 * 640 * 640 * 3 * 4
                del b_over
                gc.collect()
                st_after_over = metalcv.pool_stats()
                assert st_after_over.active_slots == 0
                assert st_after_over.idle_bytes <= orig_budget

                # 3. Tight budget (1 MiB): releasing a 64 MiB batch drops idle_bytes <= 1 MiB IMMEDIATELY
                #    without requiring a subsequent acquire() or pool_trim()!
                metalcv.pool_set_soft_max_idle_bytes(1 * 1024 * 1024)
                b64 = vr.get_batch(
                    [0, 1, 2, 3], resize=(1024, 1024), format="RGBA", dtype="float32", layout="HWC"
                )
                assert b64.nbytes == 64 * 1024 * 1024
                del b64
                gc.collect()
                st_tight = metalcv.pool_stats()
                assert st_tight.active_slots == 0
                assert st_tight.idle_bytes <= 1 * 1024 * 1024, (
                    f"Expected eager eviction under 1 MiB budget immediately on release, got {st_tight}"
                )

                # 4. Lowering pool_set_soft_max_idle_bytes immediately trims existing warm slots
                metalcv.pool_set_soft_max_idle_bytes(orig_budget)
                b3 = vr.get_batch(
                    list(range(8)), resize=(640, 640), format="RGB", dtype="float32", layout="HWC"
                )
                del b3
                gc.collect()
                assert metalcv.pool_stats().idle_bytes >= 35 * 1024 * 1024

                metalcv.pool_set_soft_max_idle_bytes(4 * 1024 * 1024)
                assert metalcv.pool_soft_max_idle_bytes() == 4 * 1024 * 1024
                st_trimmed = metalcv.pool_stats()
                assert st_trimmed.idle_bytes <= 4 * 1024 * 1024
                assert st_trimmed.total_bytes <= 4 * 1024 * 1024
        finally:
            metalcv.pool_set_soft_max_idle_bytes(orig_budget)
            metalcv.pool_trim()
