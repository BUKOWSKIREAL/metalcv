"""Comprehensive tests for metalcv.VideoCapture sequential decoding pipeline."""

from __future__ import annotations

import gc
import resource
from pathlib import Path

import numpy as np
import pytest

import metalcv
from conftest import decode_frame_id, decode_ground_truth_exact_bt709, decode_ground_truth_pyav


def _to_numpy(obj) -> np.ndarray:
    """Convert a metalcv Frame / ndarray / MLX / Torch object to a NumPy array."""
    if isinstance(obj, np.ndarray):
        return obj
    return np.asarray(obj, copy=False)


class TestVideoCaptureBasic:
    def test_sequential_iteration_and_metadata(self, h264_bpyramid_path: Path):
        with metalcv.VideoCapture(str(h264_bpyramid_path), format="RGB", dtype="uint8", layout="HWC", device="raw") as cap:
            assert cap.is_opened()
            info = cap.info
            assert info.width == 1280
            assert info.height == 720
            assert info.frame_count == 90
            assert abs(info.fps - 30.0) < 0.5
            assert not info.is_hdr_10bit

            count = 0
            for idx, frame in enumerate(cap):
                arr = _to_numpy(frame)
                assert arr.shape == (720, 1280, 3)
                assert arr.dtype == np.uint8
                assert decode_frame_id(arr) == idx, f"Frame ID mismatch at sequential idx={idx}"
                count += 1
            assert count == 90

            # EOF handling: subsequent read() returns (False, None) cleanly
            ok, extra = cap.read()
            assert not ok and extra is None
            ok2, extra2 = cap.read()
            assert not ok2 and extra2 is None

        # Idempotent close / release
        cap.release()
        assert not cap.is_opened()

    def test_resize_and_formats_rgb_bgr_rgba(self, h264_bpyramid_path: Path):
        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(320, 180), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap_rgb:
            ok, rgb = cap_rgb.read()
            assert ok
            rgb = rgb.copy()

        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(320, 180), format="BGR", dtype="uint8", layout="HWC", device="numpy"
        ) as cap_bgr:
            ok, bgr = cap_bgr.read()
            assert ok
            bgr = bgr.copy()

        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(320, 180), format="RGBA", dtype="uint8", layout="HWC", device="numpy"
        ) as cap_rgba:
            ok, rgba = cap_rgba.read()
            assert ok
            rgba = rgba.copy()

        assert rgb.shape == (180, 320, 3)
        assert bgr.shape == (180, 320, 3)
        assert rgba.shape == (180, 320, 4)

        np.testing.assert_allclose(rgb, bgr[:, :, ::-1], atol=1)
        np.testing.assert_allclose(rgb, rgba[:, :, :3], atol=1)
        assert int(rgba[:, :, 3].min()) == 255 and int(rgba[:, :, 3].max()) == 255

    def test_dtypes_and_layouts(self, h264_bpyramid_path: Path):
        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(224, 224), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as c_u8:
            _, u8_hwc = c_u8.read()
            u8_hwc = u8_hwc.copy()

        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(224, 224), format="RGB", dtype="float32", layout="HWC", device="numpy"
        ) as c_f32:
            _, f32_hwc = c_f32.read()
            f32_hwc = f32_hwc.copy()

        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(224, 224), format="RGB", dtype="float16", layout="NCHW", device="numpy"
        ) as c_f16:
            _, f16_nchw = c_f16.read()
            f16_nchw = f16_nchw.copy()

        assert u8_hwc.shape == (224, 224, 3) and u8_hwc.dtype == np.uint8
        assert f32_hwc.shape == (224, 224, 3) and f32_hwc.dtype == np.float32
        assert f16_nchw.shape == (3, 224, 224) and f16_nchw.dtype == np.float16

        assert f32_hwc.min() >= -1e-5 and f32_hwc.max() <= 1.0 + 1e-5
        # float32 * 255 matches uint8 within rounding error <= 1.0
        np.testing.assert_allclose(f32_hwc * 255.0, u8_hwc.astype(np.float32), atol=1.5)

        # NCHW float16 matches transposed HWC float32
        expected_nchw = np.transpose(f32_hwc, (2, 0, 1))
        np.testing.assert_allclose(f16_nchw.astype(np.float32), expected_nchw, atol=5e-3)

    @pytest.mark.parametrize("dtype,atol", [("float32", 2e-4), ("float16", 1e-2)])
    def test_normalization_mean_std(self, h264_bpyramid_path: Path, dtype: str, atol: float):
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(224, 224), format="RGB", dtype="float32", layout="NCHW", device="numpy"
        ) as cap_raw:
            _, raw = cap_raw.read()
            raw = raw.copy()

        with metalcv.VideoCapture(
            str(h264_bpyramid_path),
            resize=(224, 224),
            format="RGB",
            dtype=dtype,
            layout="NCHW",
            mean=mean,
            std=std,
            device="numpy",
        ) as cap_norm:
            _, norm = cap_norm.read()
            norm = norm.copy()

        assert norm.shape == (3, 224, 224)
        assert norm.dtype == (np.float32 if dtype == "float32" else np.float16)

        mean_arr = np.array(mean, dtype=np.float32)[:, None, None]
        std_arr = np.array(std, dtype=np.float32)[:, None, None]
        expected = (raw - mean_arr) / std_arr
        np.testing.assert_allclose(norm.astype(np.float32), expected, atol=atol)

    def test_seek_forward_backward_and_mid_gop(self, h264_bpyramid_path: Path):
        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(320, 180), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap:
            # Read first 3 frames
            for expected_id in range(3):
                ok, f = cap.read()
                assert ok
                assert decode_frame_id(f) == expected_id

            # Forward seek to keyframe 30
            assert cap.seek(30)
            ok, f30 = cap.read()
            assert ok
            assert decode_frame_id(f30) == 30

            # Forward seek to non-keyframe mid-GOP frame 47 (GOP=30, B-pyramid)
            assert cap.seek(47)
            ok, f47 = cap.read()
            assert ok
            assert decode_frame_id(f47) == 47
            ok, f48 = cap.read()
            assert ok
            assert decode_frame_id(f48) == 48

            # Backward seek to frame 0
            assert cap.seek(0)
            ok, f0 = cap.read()
            assert ok
            assert decode_frame_id(f0) == 0

            # Seek to frame 12 (non-keyframe in GOP 0)
            assert cap.seek(12)
            ok, f12 = cap.read()
            assert ok
            assert decode_frame_id(f12) == 12


class TestVideoCapturePoolAndEdgeCases:
    def test_list_accumulation_never_overwrites_earlier_frames(self, h264_bpyramid_path: Path):
        """`[f for f in cap]` MUST auto-grow DualGateBufferPool and NEVER overwrite live frames."""
        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(320, 180), format="RGB", dtype="uint8", layout="HWC", device="raw"
        ) as cap:
            frames = []
            for i, f in enumerate(cap):
                frames.append(f)
                if i == 29:
                    break

        assert len(frames) == 30
        ptrs = [f._debug_cpu_ptr() for f in frames]
        assert len(set(ptrs)) == 30, "DualGateBufferPool reused an in-use slot while earlier frames were alive!"

        for idx, f in enumerate(frames):
            arr = np.asarray(f, copy=False)
            assert arr.__array_interface__["data"][0] == f._debug_cpu_ptr()
            assert decode_frame_id(arr) == idx, f"Frame {idx} was silently overwritten during accumulation!"

        # Release all frames (including loop variables `f` and `arr`) and ensure slots become reclaimable
        del f, arr, frames
        gc.collect()
        stats = metalcv.pool_stats()
        assert stats.active_slots == 0, f"Expected 0 active slots after release, got {stats}"

    def test_odd_resolution_clean_aperture_and_chroma_planes(self, odd_res_path: Path):
        """Verify 642x362 (odd UV plane 321x181) has exact shape, frame IDs, and borders."""
        gt = decode_ground_truth_exact_bt709(odd_res_path, [0, 5, 15, 29])

        with metalcv.VideoCapture(
            str(odd_res_path), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap:
            assert cap.info.width == 642
            assert cap.info.height == 362
            for idx, frame in enumerate(cap):
                assert frame.shape == (362, 642, 3)
                assert decode_frame_id(frame) == idx
                if idx in gt:
                    mae = float(np.mean(np.abs(frame.astype(np.float32) - gt[idx].astype(np.float32))))
                    assert mae < 1.0, f"Odd-res frame {idx} MAE too high vs exact BT.709 YUV: {mae:.3f}"

                    # Verify colored 4px borders (catches off-by-1/2 clean-rect or UV plane stride bugs)
                    # Top border: Red (high R, low G, B)
                    top_mean = frame[:3, 20:-20].mean(axis=(0, 1))
                    assert top_mean[0] > 180 and top_mean[1] < 80 and top_mean[2] < 80, f"Top border wrong: {top_mean}"
                    # Bottom border: Green
                    bot_mean = frame[-3:, 20:-20].mean(axis=(0, 1))
                    assert bot_mean[1] > 180 and bot_mean[0] < 80 and bot_mean[2] < 80, f"Bottom border wrong: {bot_mean}"
                    # Left border: Blue
                    left_mean = frame[20:-20, :3].mean(axis=(0, 1))
                    assert left_mean[2] > 180 and left_mean[0] < 80 and left_mean[1] < 80, f"Left border wrong: {left_mean}"
                    # Right border: Yellow (high R, G, low B)
                    right_mean = frame[20:-20, -3:].mean(axis=(0, 1))
                    assert right_mean[0] > 180 and right_mean[1] > 180 and right_mean[2] < 80, f"Right border wrong: {right_mean}"

    def test_500_frame_iosurface_and_memory_leak(self, leak_test_500f_path: Path):
        """Stream 500 consecutive frames and verify bounded pool slots, high reclamation, and no leak."""
        gc.collect()
        metalcv.pool_trim()
        before = metalcv.pool_stats()
        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        count = 0
        with metalcv.VideoCapture(
            str(leak_test_500f_path), format="RGB", dtype="uint8", layout="HWC", device="raw", prefetch_depth=4
        ) as cap:
            for frame in cap:
                # Touch memory to ensure GPU write completed and data is valid
                arr = np.asarray(frame, copy=False)
                if count % 50 == 0:
                    assert decode_frame_id(arr) == (count & 0xFF)
                del arr, frame
                count += 1

        gc.collect()
        after = metalcv.pool_stats()
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        assert count == 500
        reclaimed_delta = after.reclaimed_count - before.reclaimed_count
        assert reclaimed_delta >= 450, (
            f"Expected >= 450 reclaimed slots across 500 frames, got {reclaimed_delta} (stats={after})"
        )
        assert after.active_slots == 0, f"Leaked active slots after VideoCapture close: {after}"
        assert after.total_slots <= 24, f"Pool grew unboundedly during sequential streaming: {after}"
        # On macOS ru_maxrss is in bytes; 500 frames of 320x180 should never add > 256MB peak RSS
        rss_growth_mb = (rss_after - rss_before) / (1024 * 1024)
        assert rss_growth_mb < 256.0, f"Suspicious peak RSS growth during 500-frame stream: {rss_growth_mb:.1f} MB"
