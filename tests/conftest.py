"""Synthetic test video fixtures and ground-truth utilities for metalcv tests.

All generated videos are cached under ``<tempdir>/metalcv_test_videos_v1`` and
are NEVER committed to git.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

CACHE_DIR = Path(tempfile.gettempdir()) / "metalcv_test_videos_v3"

# Exact ITU-R BT.709 -> BT.2020 linear RGB matrix (derived from primaries + D65)
BT709_TO_BT2020 = np.array(
    [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ],
    dtype=np.float64,
)

# Exact ITU-R BT.2020 non-constant luminance YCbCr coefficients
KR_2020 = 0.2627
KG_2020 = 0.6780
KB_2020 = 0.0593

# ITU-R BT.2100 HLG OETF constants
HLG_A = 0.17883277
HLG_B = 0.28466892
HLG_C = 0.55991073

# 6 reference patches in hevc_10bit_hdr_hlg.mp4 (2 rows x 3 cols):
# Defined in scene-referred linear BT.709 RGB (where 0.26496256 = HLG 75% white).
HLG_75_LINEAR = (math.exp((0.75 - HLG_C) / HLG_A) + HLG_B) / 12.0  # ~0.264963
HDR_PATCHES_LINEAR_BT709 = {
    "pure_red": (HLG_75_LINEAR, 0.0, 0.0),
    "pure_green": (0.0, HLG_75_LINEAR, 0.0),
    "pure_blue": (0.0, 0.0, HLG_75_LINEAR),
    "dark_gray": (0.04, 0.04, 0.04),
    "mid_gray": (1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0),  # HLG E' = 0.50 exactly
    "white_75": (HLG_75_LINEAR, HLG_75_LINEAR, HLG_75_LINEAR),  # HLG E' = 0.75
}


def hlg_oetf(linear: np.ndarray) -> np.ndarray:
    """ITU-R BT.2100 HLG OETF: linear scene light E in [0, 1] -> E' in [0, 1]."""
    e = np.clip(linear, 0.0, 1.0)
    return np.where(
        e <= 1.0 / 12.0,
        np.sqrt(3.0 * e),
        HLG_A * np.log(np.maximum(12.0 * e - HLG_B, 1e-12)) + HLG_C,
    )


def _ffmpeg_bin() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg is required to generate synthetic test videos")
    return path


def _ffprobe_bin() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise RuntimeError("ffprobe is required to inspect synthetic test videos")
    return path


def ffprobe_json(video_path: Path, extra_args: list[str] | None = None) -> dict:
    cmd = [
        _ffprobe_bin(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(video_path))
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def make_indexed_rgb_frame(
    width: int,
    height: int,
    frame_idx: int,
    num_frames: int,
    *,
    border_px: int = 0,
) -> np.ndarray:
    """Create a visually distinct RGB24 frame with 8 binary ID bars at the bottom.

    - Top 60%: distinct per-frame color ramp + moving high-contrast square so
      inter-frame B/P residuals are genuinely non-trivial.
    - Bottom 25%: 8 large binary bars encoding ``frame_idx & 0xFF`` (MSB on left,
      LSB on right), readable even after 10x downscaling and lossy compression.
    """
    frame = np.empty((height, width, 3), dtype=np.uint8)

    # Per-frame base background color varying across channels
    r_base = int(40 + (frame_idx * 37) % 180)
    g_base = int(40 + (frame_idx * 73 + 60) % 180)
    b_base = int(40 + (frame_idx * 109 + 120) % 180)
    frame[:, :, 0] = r_base
    frame[:, :, 1] = g_base
    frame[:, :, 2] = b_base

    # Horizontal gradient band in middle (60%..75%) for smooth color accuracy tests
    y_grad0 = int(height * 0.55)
    y_grad1 = int(height * 0.72)
    x_ramp = np.linspace(16, 235, width, dtype=np.uint8)
    frame[y_grad0:y_grad1, :, 0] = x_ramp[None, :]
    frame[y_grad0:y_grad1, :, 1] = (255 - x_ramp)[None, :]
    frame[y_grad0:y_grad1, :, 2] = int(32 + (frame_idx * 19) % 200)

    # Moving bright square in the upper region
    sq_w = max(16, width // 10)
    sq_h = max(16, height // 6)
    max_x = max(1, width - sq_w)
    max_y = max(1, y_grad0 - sq_h)
    sx = int((frame_idx / max(1, num_frames - 1)) * max_x)
    sy = int(((frame_idx * 7) % max(1, num_frames)) / max(1, num_frames) * max_y)
    frame[sy : sy + sq_h, sx : sx + sq_w, 0] = 240
    frame[sy : sy + sq_h, sx : sx + sq_w, 1] = 220
    frame[sy : sy + sq_h, sx : sx + sq_w, 2] = 30

    # 8 binary frame-ID bars in bottom band (75%..95%)
    y_bar0 = int(height * 0.75)
    y_bar1 = int(height * 0.95)
    frame[y_bar0:y_bar1, :, :] = 128
    bar_w = width // 8
    for bit in range(8):
        val = 235 if ((frame_idx >> (7 - bit)) & 1) else 20
        x0 = bit * bar_w + max(2, bar_w // 8)
        x1 = (bit + 1) * bar_w - max(2, bar_w // 8)
        frame[y_bar0:y_bar1, x0:x1, :] = val

    if border_px > 0:
        # Distinct bright border to catch clean-aperture / odd-res UV misalignment
        frame[:border_px, :, :] = (235, 30, 30)  # Top: Red
        frame[-border_px:, :, :] = (30, 235, 30)  # Bottom: Green
        frame[:, :border_px, :] = (30, 30, 235)  # Left: Blue
        frame[:, -border_px:, :] = (235, 235, 30)  # Right: Yellow

    return frame


def decode_frame_id(frame_hwc: np.ndarray) -> int:
    """Decode the 8-bit frame ID embedded by ``make_indexed_rgb_frame``."""
    arr = np.asarray(frame_hwc)
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    h, w = arr.shape[:2]
    y0 = int(h * 0.80)
    y1 = max(y0 + 1, int(h * 0.90))
    bar_w = w / 8.0
    luma = arr[y0:y1, :, :3].astype(np.float32).mean(axis=2)
    threshold = 127.5 if luma.max() > 2.0 else 0.5
    fid = 0
    for bit in range(8):
        cx0 = int((bit + 0.30) * bar_w)
        cx1 = max(cx0 + 1, int((bit + 0.70) * bar_w))
        val = float(luma[:, cx0:cx1].mean())
        fid = (fid << 1) | (1 if val > threshold else 0)
    return fid


def _encode_raw_frames(
    out_path: Path,
    width: int,
    height: int,
    fps: int,
    pix_fmt_in: str,
    ffmpeg_out_args: list[str],
    frame_bytes_iter,
    ffmpeg_in_args: list[str] | None = None,
) -> Path:
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        _ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt_in,
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        *(ffmpeg_in_args or []),
        "-i",
        "pipe:0",
        *ffmpeg_out_args,
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for buf in frame_bytes_iter:
            proc.stdin.write(buf)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"ffmpeg failed ({ret}) generating {out_path.name}:\n{stderr_out}")
    os.replace(tmp_path, out_path)
    return out_path


def generate_h264_bpyramid(cache_dir: Path = CACHE_DIR) -> Path:
    """720p H.264 with bframes=3, b-pyramid=normal, no sdtp box (90 frames, GOP=30)."""
    out = cache_dir / "h264_bpyramid.mp4"
    w, h, n = 1280, 720, 90

    def frames():
        for i in range(n):
            yield make_indexed_rgb_frame(w, h, i, n).tobytes()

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
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "keyint=30:min-keyint=30:scenecut=0:bframes=3:b-adapt=0:b-pyramid=normal:ref=3:colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def generate_hevc_8bit_4k(cache_dir: Path = CACHE_DIR) -> Path:
    """4K (3840x2160) 8-bit BT.709 HEVC (150 frames, GOP=60, bframes=3, hvc1 tag)."""
    out = cache_dir / "hevc_8bit_4k.mp4"
    w, h, n = 3840, 2160, 150

    def frames():
        # Build at 960x540 and nearest-upsample 4x -> 3840x2160 so generation is <1s
        for i in range(n):
            small = make_indexed_rgb_frame(w // 4, h // 4, i, n)
            big = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)
            yield big.tobytes()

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
            "keyint=60:min-keyint=60:scenecut=0:bframes=3:b-adapt=0:b-pyramid=1:colorprim=bt709:transfer=bt709:colormatrix=bt709:log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def _build_hlg_yuv420p10le_frame(width: int, height: int) -> bytes:
    """Build exact 10-bit narrow-range BT.2020 HLG yuv420p10le frame with 6 patches."""
    assert width % 2 == 0 and height % 2 == 0
    order = [
        ("pure_red", "pure_green", "pure_blue"),
        ("dark_gray", "mid_gray", "white_75"),
    ]
    y_plane = np.zeros((height, width), dtype=np.uint16)
    u_plane = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v_plane = np.full((height // 2, width // 2), 512, dtype=np.uint16)

    row_h = height // 2
    # Keep patch column widths even so 4:2:0 chroma boundaries align cleanly
    col_edges = [0, (width // 3) & ~1, ((2 * width) // 3) & ~1, width]

    for r_idx in range(2):
        y0, y1 = r_idx * row_h, (r_idx + 1) * row_h
        for c_idx in range(3):
            x0, x1 = col_edges[c_idx], col_edges[c_idx + 1]
            name = order[r_idx][c_idx]
            lin_709 = np.array(HDR_PATCHES_LINEAR_BT709[name], dtype=np.float64)
            lin_2020 = BT709_TO_BT2020 @ lin_709
            rgb_hlg = hlg_oetf(lin_2020)
            r_p, g_p, b_p = float(rgb_hlg[0]), float(rgb_hlg[1]), float(rgb_hlg[2])

            yp = KR_2020 * r_p + KG_2020 * g_p + KB_2020 * b_p
            cb = (b_p - yp) / (2.0 * (1.0 - KB_2020))
            cr = (r_p - yp) / (2.0 * (1.0 - KR_2020))

            y10 = int(np.clip(round(64.0 + 876.0 * yp), 0, 1023))
            u10 = int(np.clip(round(512.0 + 896.0 * cb), 0, 1023))
            v10 = int(np.clip(round(512.0 + 896.0 * cr), 0, 1023))

            y_plane[y0:y1, x0:x1] = y10
            u_plane[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = u10
            v_plane[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = v10

    return (
        y_plane.astype("<u2").tobytes()
        + u_plane.astype("<u2").tobytes()
        + v_plane.astype("<u2").tobytes()
    )


def hdr_patch_slice(height: int, width: int, patch_name: str) -> Tuple[slice, slice]:
    """Return interior (y_slice, x_slice) for a named patch in hevc_10bit_hdr_hlg.mp4."""
    grid = {
        "pure_red": (0, 0),
        "pure_green": (0, 1),
        "pure_blue": (0, 2),
        "dark_gray": (1, 0),
        "mid_gray": (1, 1),
        "white_75": (1, 2),
    }
    r_idx, c_idx = grid[patch_name]
    row_h = height // 2
    col_edges = [0, (width // 3) & ~1, ((2 * width) // 3) & ~1, width]
    y0, y1 = r_idx * row_h, (r_idx + 1) * row_h
    x0, x1 = col_edges[c_idx], col_edges[c_idx + 1]
    my = max(8, (y1 - y0) // 4)
    mx = max(8, (x1 - x0) // 4)
    return slice(y0 + my, y1 - my), slice(x0 + mx, x1 - mx)


def generate_hevc_10bit_hdr_hlg(cache_dir: Path = CACHE_DIR) -> Path:
    """10-bit BT.2020 HLG HEVC (Main10, yuv420p10le) with known BT.709/gray patches."""
    out = cache_dir / "hevc_10bit_hdr_hlg.mp4"
    w, h, n = 640, 360, 30
    frame_bytes = _build_hlg_yuv420p10le_frame(w, h)

    def frames():
        for _ in range(n):
            yield frame_bytes

    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "yuv420p10le",
        [
            "-c:v",
            "libx265",
            "-profile:v",
            "main10",
            "-preset",
            "fast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p10le",
            "-tag:v",
            "hvc1",
            "-x265-params",
            (
                "keyint=30:min-keyint=30:colorprim=bt2020:transfer=arib-std-b67:"
                "colormatrix=bt2020nc:range=limited:log-level=error"
            ),
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-color_range",
            "tv",
        ],
        frames(),
        ffmpeg_in_args=[
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-color_range",
            "tv",
        ],
    )


def generate_av1_mp4(cache_dir: Path = CACHE_DIR) -> Path:
    """AV1 MP4 (av01 via libsvtav1, 640x360, 60 frames, GOP=30)."""
    out = cache_dir / "av1_mp4.mp4"
    w, h, n = 640, 360, 60

    def frames():
        for i in range(n):
            yield make_indexed_rgb_frame(w, h, i, n).tobytes()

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
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def generate_vp9_mp4(cache_dir: Path = CACHE_DIR) -> Path:
    """VP9 MP4 (vp09 via libvpx-vp9, 640x360, 60 frames, GOP=30)."""
    out = cache_dir / "vp9_mp4.mp4"
    w, h, n = 640, 360, 60

    def frames():
        for i in range(n):
            yield make_indexed_rgb_frame(w, h, i, n).tobytes()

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
            "libvpx-vp9",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-g",
            "30",
            "-b:v",
            "1500k",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def generate_odd_res(cache_dir: Path = CACHE_DIR) -> Path:
    """Odd-chroma-dimension video (642x362 -> UV plane is 321x181) with edge borders."""
    out = cache_dir / "odd_res.mp4"
    w, h, n = 642, 362, 30

    def frames():
        for i in range(n):
            yield make_indexed_rgb_frame(w, h, i, n, border_px=4).tobytes()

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
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def generate_high_freq_zoneplate(cache_dir: Path = CACHE_DIR) -> Path:
    """4K (3840x2160) high-frequency checkerboard + radial zoneplate for AA testing."""
    out = cache_dir / "high_freq_zoneplate.mp4"
    w, h, n = 3840, 2160, 10
    if out.exists() and out.stat().st_size > 0:
        return out

    # Build a rich 4K high-frequency pattern (checkerboards + radial zoneplate)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Top-left: 2-pixel alternating black/white checkerboard (severe aliasing if single-tap!)
    cb2 = (((xx[: h // 2, : w // 2] // 2) + (yy[: h // 2, : w // 2] // 2)) & 1).astype(np.uint8) * 235 + 10
    img[: h // 2, : w // 2, :] = cb2[:, :, None]

    # Top-right: 4-pixel colored checkerboard (red/cyan -> gray ~128 when antialiased!)
    cb4 = (((xx[: h // 2, w // 2 :] // 4) + (yy[: h // 2, w // 2 :] // 4)) & 1).astype(np.uint8)
    img[: h // 2, w // 2 :, 0] = cb4 * 230 + 10
    img[: h // 2, w // 2 :, 1] = (1 - cb4) * 230 + 10
    img[: h // 2, w // 2 :, 2] = (1 - cb4) * 230 + 10

    # Bottom-left: fine 2-pixel alternating horizontal/vertical stripes
    st = ((xx[h // 2 :, : w // 2] // 2) & 1).astype(np.uint8) * 235 + 10
    img[h // 2 :, : w // 2, :] = st[:, :, None]

    # Bottom-right: radial sinusoidal zoneplate (frequency sweeps from DC to Nyquist)
    sub_h = h - h // 2
    sub_w = w - w // 2
    ry = np.linspace(-1.0, 1.0, sub_h, dtype=np.float32)[:, None]
    rx = np.linspace(-1.0, 1.0, sub_w, dtype=np.float32)[None, :]
    r2 = rx * rx + ry * ry
    zp = (127.5 + 110.0 * np.cos(math.pi * 420.0 * r2)).clip(0, 255).astype(np.uint8)
    img[h // 2 :, w // 2 :, :] = zp[:, :, None]

    frame_bytes = img.tobytes()

    def frames():
        for _ in range(n):
            yield frame_bytes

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
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "keyint=10:colorprim=bt709:transfer=bt709:colormatrix=bt709:log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def generate_leak_test_500f(cache_dir: Path = CACHE_DIR) -> Path:
    """500-frame 320x180 H.264 stream for IOSurface & pool leak stress testing."""
    out = cache_dir / "leak_test_500f.mp4"
    w, h, n = 320, 180, 500

    def frames():
        for i in range(n):
            yield make_indexed_rgb_frame(w, h, i & 0xFF, 256).tobytes()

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
            "26",
            "-g",
            "50",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        frames(),
    )


def ensure_all_test_videos(cache_dir: Path = CACHE_DIR) -> Dict[str, Path]:
    return {
        "h264_bpyramid": generate_h264_bpyramid(cache_dir),
        "hevc_8bit_4k": generate_hevc_8bit_4k(cache_dir),
        "hevc_10bit_hdr_hlg": generate_hevc_10bit_hdr_hlg(cache_dir),
        "av1_mp4": generate_av1_mp4(cache_dir),
        "vp9_mp4": generate_vp9_mp4(cache_dir),
        "odd_res": generate_odd_res(cache_dir),
        "high_freq_zoneplate": generate_high_freq_zoneplate(cache_dir),
        "leak_test_500f": generate_leak_test_500f(cache_dir),
    }


def decode_ground_truth_pyav(video_path: Path, indices: list[int] | None = None) -> Dict[int, np.ndarray]:
    """Decode exact RGB24 frames using PyAV as reference ground truth."""
    import av

    target_set = set(indices) if indices is not None else None
    max_idx = max(indices) if indices else None
    results: Dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if target_set is None or idx in target_set:
                results[idx] = frame.to_ndarray(format="rgb24")
            if max_idx is not None and idx >= max_idx and len(results) == len(target_set):
                break
    return results


def decode_ground_truth_exact_bt709(video_path: Path, indices: list[int]) -> Dict[int, np.ndarray]:
    """Decode exact YUV420p planes via PyAV and apply float32 ITU-R BT.709 YCbCr->RGB.

    Used on odd-chroma-width videos (e.g. 642x362 where width % 4 != 0) because FFmpeg's
    default swscale unaligned fallback quantizes RGB output to multiples of 4.
    """
    import av
    import cv2

    target_set = set(indices)
    max_idx = max(indices)
    results: Dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if idx in target_set:
                h, w = frame.height, frame.width
                y = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(h, frame.planes[0].line_size)[:, :w].astype(np.float32)
                u = np.frombuffer(frame.planes[1], dtype=np.uint8).reshape(h // 2, frame.planes[1].line_size)[:, : w // 2].astype(np.float32)
                v = np.frombuffer(frame.planes[2], dtype=np.uint8).reshape(h // 2, frame.planes[2].line_size)[:, : w // 2].astype(np.float32)
                u_up = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
                v_up = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)
                yn = (y - 16.0) / 219.0
                cb = (u_up - 128.0) / 224.0
                cr = (v_up - 128.0) / 224.0
                rgb = np.stack(
                    [
                        yn + 1.5748 * cr,
                        yn - 0.18732427 * cb - 0.46812427 * cr,
                        yn + 1.8556 * cb,
                    ],
                    axis=-1,
                )
                results[idx] = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
            if idx >= max_idx and len(results) == len(target_set):
                break
    return results


@pytest.fixture(scope="session")
def test_videos() -> Dict[str, Path]:
    return ensure_all_test_videos(CACHE_DIR)


@pytest.fixture(scope="session")
def h264_bpyramid_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["h264_bpyramid"]


@pytest.fixture(scope="session")
def hevc_8bit_4k_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["hevc_8bit_4k"]


@pytest.fixture(scope="session")
def hevc_10bit_hdr_hlg_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["hevc_10bit_hdr_hlg"]


@pytest.fixture(scope="session")
def av1_mp4_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["av1_mp4"]


@pytest.fixture(scope="session")
def vp9_mp4_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["vp9_mp4"]


@pytest.fixture(scope="session")
def odd_res_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["odd_res"]


@pytest.fixture(scope="session")
def high_freq_zoneplate_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["high_freq_zoneplate"]


@pytest.fixture(scope="session")
def leak_test_500f_path(test_videos: Dict[str, Path]) -> Path:
    return test_videos["leak_test_500f"]
