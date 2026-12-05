"""Tests for zero-copy preferredTransform rotation (0/90/180/270 deg CW) in Metal kernel."""

from __future__ import annotations

import gc
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import metalcv
from conftest import CACHE_DIR, _encode_raw_frames


def _make_quadrant_frame(width: int, height: int, frame_idx: int) -> np.ndarray:
    """Asymmetric 4-quadrant RGB pattern with per-frame luma tint to catch any flip/transpose/rotation bug.

    Top-Left:     Red    (220, 30, 30)
    Top-Right:    Green  (30, 220, 30)
    Bottom-Left:  Blue   (30, 30, 220)
    Bottom-Right: Yellow (220, 220, 30)
    Plus a distinct white marker square in the upper-left sub-quadrant and frame-varying intensity bar.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    hh, hw = height // 2, width // 2
    img[:hh, :hw] = (220, 30, 30)
    img[:hh, hw:] = (30, 220, 30)
    img[hh:, :hw] = (30, 30, 220)
    img[hh:, hw:] = (220, 220, 30)

    # Asymmetric marker inside Top-Left quadrant (shifted toward top edge, not square-symmetric)
    img[height // 10 : height // 5, width // 16 : width // 4] = (240, 240, 240)
    # Per-frame intensity patch near center of Bottom-Right quadrant
    v = int(40 + (frame_idx * 17) % 180)
    img[hh + hh // 3 : hh + (2 * hh) // 3, hw + hw // 3 : hw + (2 * hw) // 3] = (v, v, v)
    return img


@pytest.fixture(scope="session")
def rotated_mp4_paths() -> dict[int, Path]:
    """Generate 0/90/180/270 CW preferredTransform MP4s (stored 320x180 H.264, 15 frames)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg required to generate rotated MP4 fixtures")

    w, h, n = 320, 180, 15
    base = CACHE_DIR / "rot_base_320x180.mp4"
    _encode_raw_frames(
        base,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "15",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        (_make_quadrant_frame(w, h, i).tobytes() for i in range(n)),
    )

    # ffmpeg -display_rotation takes CCW degrees: -90 -> 90 CW, 90 -> 270 CW
    ccw_map = {0: 0, 90: -90, 180: 180, 270: 90}
    out: dict[int, Path] = {}
    for cw_deg, ccw_deg in ccw_map.items():
        p = CACHE_DIR / f"rot_cw_{cw_deg}_320x180.mp4"
        if not p.exists():
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-display_rotation",
                    str(ccw_deg),
                    "-i",
                    str(base),
                    "-c",
                    "copy",
                    str(p),
                ],
                check=True,
            )
        out[cw_deg] = p
    return out


@pytest.fixture(scope="session")
def rotated_90_hd_path() -> Path:
    """1280x720 stored H.264 rotated 90 deg CW -> 720x1280 portrait (tests AA downscale + rotation)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg required")

    w, h, n = 1280, 720, 10
    base = CACHE_DIR / "rot_base_1280x720.mp4"
    _encode_raw_frames(
        base,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "10",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        (_make_quadrant_frame(w, h, i).tobytes() for i in range(n)),
    )
    out = CACHE_DIR / "rot_cw_90_1280x720.mp4"
    if not out.exists():
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-display_rotation",
                "-90",
                "-i",
                str(base),
                "-c",
                "copy",
                str(out),
            ],
            check=True,
        )
    return out


def _read_cv2_rgb_frames(path: Path, auto_rotate: bool = True) -> tuple[list[np.ndarray], int, int]:
    cap = cv2.VideoCapture(str(path))
    if not auto_rotate:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, w, h


class TestPreferredTransformRotation:
    @pytest.mark.parametrize("cw_deg", [0, 90, 180, 270])
    def test_video_capture_matches_opencv_auto_rotate(
        self, rotated_mp4_paths: dict[int, Path], cw_deg: int
    ):
        """VideoCapture default (auto_rotate=True) matches cv2.VideoCapture dimensions & pixels exactly."""
        path = rotated_mp4_paths[cw_deg]
        cv2_frames, cv2_w, cv2_h = _read_cv2_rgb_frames(path, auto_rotate=True)
        expected_w, expected_h = (180, 320) if cw_deg in (90, 270) else (320, 180)
        assert (cv2_w, cv2_h) == (expected_w, expected_h)

        with metalcv.VideoCapture(str(path), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            assert cap.rotation == cw_deg
            assert cap.info.rotation == cw_deg
            assert int(cap.get(metalcv.CAP_PROP_ORIENTATION_META)) == cw_deg
            assert int(cap.get(metalcv.CAP_PROP_ORIENTATION_AUTO)) == 1
            assert (cap.width, cap.height) == (expected_w, expected_h)
            assert int(cap.get(metalcv.CAP_PROP_FRAME_WIDTH)) == expected_w
            assert int(cap.get(metalcv.CAP_PROP_FRAME_HEIGHT)) == expected_h

            mcv_frames = [f.copy() for f in cap]

        assert len(mcv_frames) == len(cv2_frames) == 15
        for idx in (0, 5, 14):
            assert mcv_frames[idx].shape == cv2_frames[idx].shape == (expected_h, expected_w, 3)
            mae = float(np.mean(np.abs(mcv_frames[idx].astype(np.float32) - cv2_frames[idx].astype(np.float32))))
            assert mae < 2.5, f"rot={cw_deg} frame={idx} MAE={mae:.2f} vs OpenCV"

    @pytest.mark.parametrize("cw_deg", [0, 90, 180, 270])
    def test_video_reader_get_batch_matches_opencv_auto_rotate(
        self, rotated_mp4_paths: dict[int, Path], cw_deg: int
    ):
        """VideoReader.get_batch (HWC and NCHW) matches cv2.VideoCapture across all 4 rotations."""
        path = rotated_mp4_paths[cw_deg]
        cv2_frames, _, _ = _read_cv2_rgb_frames(path, auto_rotate=True)
        expected_w, expected_h = (180, 320) if cw_deg in (90, 270) else (320, 180)
        indices = [12, 0, 7, -1]

        with metalcv.VideoReader(str(path), device="numpy") as vr:
            assert vr.rotation == cw_deg
            assert (vr.width, vr.height) == (expected_w, expected_h)

            batch_hwc = vr.get_batch(indices, format="RGB", dtype="uint8", layout="HWC").copy()
            batch_nchw = vr.get_batch(indices, format="RGB", dtype="uint8", layout="NCHW").copy()

        assert batch_hwc.shape == (4, expected_h, expected_w, 3)
        assert batch_nchw.shape == (4, 3, expected_h, expected_w)
        np.testing.assert_array_equal(batch_nchw, np.transpose(batch_hwc, (0, 3, 1, 2)))

        for b, raw_i in enumerate(indices):
            ref = cv2_frames[raw_i % 15]
            mae = float(np.mean(np.abs(batch_hwc[b].astype(np.float32) - ref.astype(np.float32))))
            assert mae < 2.5, f"VideoReader rot={cw_deg} idx={raw_i} MAE={mae:.2f}"

    def test_auto_rotate_false_and_explicit_rotation_override(
        self, rotated_mp4_paths: dict[int, Path]
    ):
        """auto_rotate=False returns raw stored orientation; explicit rotation overrides track metadata."""
        path_90 = rotated_mp4_paths[90]
        raw_ref, _, _ = _read_cv2_rgb_frames(rotated_mp4_paths[0], auto_rotate=True)
        rot180_ref, _, _ = _read_cv2_rgb_frames(rotated_mp4_paths[180], auto_rotate=True)

        # VideoCapture with auto_rotate=False -> raw 320x180
        with metalcv.VideoCapture(str(path_90), auto_rotate=False, device="numpy") as cap:
            assert cap.rotation == 90
            assert int(cap.get(metalcv.CAP_PROP_ORIENTATION_AUTO)) == 0
            assert (cap.width, cap.height) == (320, 180)
            ok, frame = cap.read()
            assert ok and frame.shape == (180, 320, 3)
            mae = float(np.mean(np.abs(frame.astype(np.float32) - raw_ref[0].astype(np.float32))))
            assert mae < 2.5

        # VideoReader default auto_rotate=False + per-call explicit rotation=180 override
        with metalcv.VideoReader(str(path_90), auto_rotate=False, device="numpy") as vr:
            assert vr.rotation == 90
            assert (vr.width, vr.height) == (320, 180)
            raw_b = vr.get_batch([0]).copy()
            assert raw_b.shape == (1, 180, 320, 3)
            assert float(np.mean(np.abs(raw_b[0].astype(np.float32) - raw_ref[0].astype(np.float32)))) < 2.5

            ov_b = vr.get_batch([0], rotation=180).copy()
            assert ov_b.shape == (1, 180, 320, 3)
            assert float(np.mean(np.abs(ov_b[0].astype(np.float32) - rot180_ref[0].astype(np.float32)))) < 2.5

    def test_rotated_aspect_ratio_and_antialias_downscale(self, rotated_90_hd_path: Path):
        """90-deg portrait 1280x720 -> 720x1280 preserves rotated aspect ratio & AA quality on >3x downscale."""
        cv2_frames, cv2_w, cv2_h = _read_cv2_rgb_frames(rotated_90_hd_path, auto_rotate=True)
        assert (cv2_w, cv2_h) == (720, 1280)

        # Single-dimension width=180 must preserve portrait aspect ratio -> 180x320 (4x downscale -> AA enabled)
        with metalcv.VideoReader(str(rotated_90_hd_path), device="numpy") as vr:
            assert (vr.width, vr.height) == (720, 1280)
            batch_u8 = vr.get_batch([0, 5], width=180, format="RGB", dtype="uint8", layout="HWC").copy()
            batch_f16 = vr.get_batch(
                [0, 5],
                resize=(180, 320),
                format="RGB",
                dtype="float16",
                layout="NCHW",
                normalize="imagenet",
            ).copy()

        assert batch_u8.shape == (2, 320, 180, 3)
        assert batch_f16.shape == (2, 3, 320, 180)

        for b, fid in enumerate((0, 5)):
            ref_resized = cv2.resize(cv2_frames[fid], (180, 320), interpolation=cv2.INTER_AREA)
            mae = float(np.mean(np.abs(batch_u8[b].astype(np.float32) - ref_resized.astype(np.float32))))
            assert mae < 3.0, f"Rotated 4x AA downscale MAE={mae:.2f} vs cv2.INTER_AREA"

        gc.collect()
        assert metalcv.pool_stats().active_slots == 0
