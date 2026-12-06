"""Color accuracy (BT.709 SDR, 10-bit BT.2020 HLG HDR) and 4x4 antialiasing quality tests."""

from __future__ import annotations

import math
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

import metalcv
from conftest import (
    BT709_TO_BT2020,
    CACHE_DIR,
    _encode_raw_frames,
    decode_ground_truth_exact_bt709,
    decode_ground_truth_pyav,
    hdr_patch_slice,
    make_indexed_rgb_frame,
)


class TestSDRColorAccuracy:
    @pytest.mark.parametrize("video_fixture", ["h264_bpyramid_path", "hevc_8bit_4k_path", "odd_res_path"])
    def test_bt709_rgb_and_bgr_mae_vs_pyav_and_cv2(self, request, video_fixture: str):
        video_path: Path = request.getfixturevalue(video_fixture)
        is_odd = video_fixture == "odd_res_path"
        ref_rgb = (
            decode_ground_truth_exact_bt709(video_path, [0])[0]
            if is_odd
            else decode_ground_truth_pyav(video_path, [0, 5])[0]
        )

        # OpenCV reference frame 0 (BGR24)
        cv_cap = cv2.VideoCapture(str(video_path))
        ok, cv_bgr = cv_cap.read()
        cv_cap.release()
        assert ok and cv_bgr is not None

        with metalcv.VideoCapture(str(video_path), format="RGB", dtype="uint8", layout="HWC", device="numpy") as cap:
            ok, m_rgb = cap.read()
            assert ok
            m_rgb = m_rgb.copy()

        with metalcv.VideoCapture(str(video_path), format="BGR", dtype="uint8", layout="HWC", device="numpy") as cap:
            ok, m_bgr = cap.read()
            assert ok
            m_bgr = m_bgr.copy()

        mae_rgb_ref = float(np.mean(np.abs(m_rgb.astype(np.float32) - ref_rgb.astype(np.float32))))
        mae_bgr_ref = float(np.mean(np.abs(m_bgr.astype(np.float32) - ref_rgb[:, :, ::-1].astype(np.float32))))

        assert mae_rgb_ref < 2.0, f"{video_path.name}: RGB MAE vs reference = {mae_rgb_ref:.3f} (>= 2.0)"
        assert mae_bgr_ref < 2.0, f"{video_path.name}: BGR MAE vs reference = {mae_bgr_ref:.3f} (>= 2.0)"
        if not is_odd:
            mae_bgr_cv2 = float(np.mean(np.abs(m_bgr.astype(np.float32) - cv_bgr.astype(np.float32))))
            assert mae_bgr_cv2 < 2.0, f"{video_path.name}: BGR MAE vs cv2 = {mae_bgr_cv2:.3f} (>= 2.0)"

        # Per-channel MAE check so no single channel (e.g., R/B swap or chroma offset) hides in mean
        for ch, name in enumerate(("R", "G", "B")):
            ch_mae = float(np.mean(np.abs(m_rgb[:, :, ch].astype(np.float32) - ref_rgb[:, :, ch].astype(np.float32))))
            assert ch_mae < 2.0, f"{video_path.name}: channel {name} MAE={ch_mae:.3f}"


class TestHDR10BitHLGAccuracy:
    def test_hdr_10bit_hlg_to_srgb_gamut_and_tone_mapping(self, hevc_10bit_hdr_hlg_path: Path):
        """Verify 10-bit P010 BT.2020 HLG -> sRGB has accurate gamut mapping & neutral grays.

        Without HLG inverse EOTF + BT.2020->BT.709 gamut matrix, pure BT.709 red encoded in
        BT.2020 HLG has raw R'=0.654, G'=0.234 (~60/255!), B'=0.114 (~29/255!) — a 5x+ G/B
        washout error. With proper HDR->sRGB mapping, G and B stay near 0!
        """
        with metalcv.VideoCapture(
            str(hevc_10bit_hdr_hlg_path),
            format="RGB",
            dtype="uint8",
            layout="HWC",
            color_space="srgb",
            device="numpy",
        ) as cap:
            assert cap.info.is_hdr_10bit is True, "Expected is_hdr_10bit=True on 10-bit HLG Main10 stream"
            ok, srgb = cap.read()
            assert ok
            srgb = srgb.copy()

        h, w = srgb.shape[:2]
        assert (h, w) == (360, 640)

        def patch_mean(name: str) -> np.ndarray:
            ys, xs = hdr_patch_slice(h, w, name)
            return srgb[ys, xs].astype(np.float32).mean(axis=(0, 1))

        red = patch_mean("pure_red")
        green = patch_mean("pure_green")
        blue = patch_mean("pure_blue")
        dark_gray = patch_mean("dark_gray")
        mid_gray = patch_mean("mid_gray")
        white_75 = patch_mean("white_75")

        # 1. Pure BT.709 Red MUST NOT blow up G/B (catches missing HLG/BT.2020->709 gamut mapping!)
        assert red[0] > 120.0, f"Pure red R too dim: {red}"
        assert red[1] < 15.0, f"Pure red G blew up (missing HLG/gamut map? raw HLG gives ~60): {red}"
        assert red[2] < 15.0, f"Pure red B blew up (missing HLG/gamut map? raw HLG gives ~29): {red}"
        assert red[1] / red[0] < 0.08 and red[2] / red[0] < 0.08, f"Pure red desaturation too high: {red}"

        # 2. Pure BT.709 Green and Blue primaries
        assert green[1] > 120.0 and green[0] < 15.0 and green[2] < 15.0, f"Pure green wrong: {green}"
        assert blue[2] > 120.0 and blue[0] < 15.0 and blue[1] < 15.0, f"Pure blue wrong: {blue}"

        # 3. Neutral gray patches: balanced R ≈ G ≈ B and monotonically increasing
        for name, vals in [("dark_gray", dark_gray), ("mid_gray", mid_gray), ("white_75", white_75)]:
            spread = float(vals.max() - vals.min())
            assert spread < 5.0, f"Gray patch {name} is tinted (spread={spread:.2f}): {vals}"

        assert dark_gray.mean() < mid_gray.mean() < white_75.mean(), (
            f"Gray ramp not monotonic: dark={dark_gray.mean():.1f}, mid={mid_gray.mean():.1f}, white75={white_75.mean():.1f}"
        )
        assert white_75.mean() > 165.0, f"75% HLG white too dark in sRGB: {white_75}"

    def test_hdr_10bit_hlg_bt2020_passthrough_p010_range(self, hevc_10bit_hdr_hlg_path: Path):
        """Verify ColorSpace.BT2020_HDR preserves exact P010 upper-10-bit HLG R'G'B' values."""
        with metalcv.VideoCapture(
            str(hevc_10bit_hdr_hlg_path),
            format="RGB",
            dtype="float32",
            layout="HWC",
            color_space="bt2020_hdr",
            device="numpy",
        ) as cap:
            ok, hdr = cap.read()
            assert ok
            hdr = hdr.copy()

        h, w = hdr.shape[:2]

        def patch_mean(name: str) -> np.ndarray:
            ys, xs = hdr_patch_slice(h, w, name)
            return hdr[ys, xs].mean(axis=(0, 1))

        mid_gray = patch_mean("mid_gray")
        white_75 = patch_mean("white_75")
        pure_red = patch_mean("pure_red")

        # Exact mathematical HLG E' values encoded in _build_hlg_yuv420p10le_frame:
        # mid_gray -> E' = 0.500, white_75 -> E' = 0.750, pure_red -> (0.654, 0.234, 0.114)
        np.testing.assert_allclose(mid_gray, [0.50, 0.50, 0.50], atol=0.03)
        np.testing.assert_allclose(white_75, [0.75, 0.75, 0.75], atol=0.03)
        np.testing.assert_allclose(pure_red, [0.654, 0.234, 0.114], atol=0.035)


class TestAntialiasingQuality:
    def test_4k_zoneplate_auto_antialias_vs_bilinear_and_cv2_inter_area(
        self, high_freq_zoneplate_path: Path
    ):
        """4K -> 224x224 (>17x downscale): 4x4 64-texel AUTO_ANTIALIAS must crush BILINEAR aliasing."""
        pyav_4k = decode_ground_truth_pyav(high_freq_zoneplate_path, [0])[0]
        ref_area = cv2.resize(pyav_4k, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)

        with metalcv.VideoCapture(
            str(high_freq_zoneplate_path),
            resize=(224, 224),
            format="RGB",
            dtype="uint8",
            layout="HWC",
            resize_mode="auto_antialias",
            device="numpy",
        ) as cap_aa:
            ok, img_aa = cap_aa.read()
            assert ok
            img_aa = img_aa.astype(np.float32)

        with metalcv.VideoCapture(
            str(high_freq_zoneplate_path),
            resize=(224, 224),
            format="RGB",
            dtype="uint8",
            layout="HWC",
            resize_mode="bilinear",
            device="numpy",
        ) as cap_bi:
            ok, img_bi = cap_bi.read()
            assert ok
            img_bi = img_bi.astype(np.float32)

        mae_aa = float(np.mean(np.abs(img_aa - ref_area)))
        mae_bi = float(np.mean(np.abs(img_bi - ref_area)))

        # Full-frame MAE against cv2.INTER_AREA: 4x4 AA must be dramatically better than single-tap bilinear
        assert mae_aa < 15.0, f"AUTO_ANTIALIAS MAE vs cv2.INTER_AREA too high: {mae_aa:.2f}"
        assert mae_aa < mae_bi * 0.5, (
            f"AUTO_ANTIALIAS did not beat BILINEAR decisively: mae_aa={mae_aa:.2f}, mae_bi={mae_bi:.2f}"
        )

        # Top-left quadrant (interior [10:100, 10:100]): 2px B/W checkerboard should average to smooth gray
        aa_tl_err = float(np.mean(np.abs(img_aa[10:100, 10:100] - ref_area[10:100, 10:100])))
        bi_tl_err = float(np.mean(np.abs(img_bi[10:100, 10:100] - ref_area[10:100, 10:100])))
        assert aa_tl_err < 12.0, f"AUTO_ANTIALIAS checkerboard error too high: {aa_tl_err:.2f}"
        assert aa_tl_err < bi_tl_err * 0.35, (
            f"AUTO_ANTIALIAS checkerboard failed to beat BILINEAR: aa={aa_tl_err:.2f}, bi={bi_tl_err:.2f}"
        )

        # Top-right quadrant (interior [10:100, 124:214]): 4px red/cyan checkerboard -> chromatic Moiré suppression
        aa_chroma = float(np.mean(np.abs(img_aa[10:100, 124:214, 0] - img_aa[10:100, 124:214, 1])))
        bi_chroma = float(np.mean(np.abs(img_bi[10:100, 124:214, 0] - img_bi[10:100, 124:214, 1])))
        assert aa_chroma < bi_chroma * 0.5, (
            f"AUTO_ANTIALIAS chromatic aliasing did not beat BILINEAR: aa={aa_chroma:.2f}, bi={bi_chroma:.2f}"
        )


# ---------------------------------------------------------------------------
# Additional Color & Bit-Depth Coverage (10-bit SDR, PQ HDR, Display P3, 10-bit Full-Range)
# ---------------------------------------------------------------------------

_P3_TO_BT709 = np.array(
    [
        [1.2249401, -0.2249401, 0.0],
        [-0.0420569, 1.0420569, 0.0],
        [-0.0196376, -0.0786361, 1.0982737],
    ],
    dtype=np.float64,
)
_BT709_TO_P3 = np.linalg.inv(_P3_TO_BT709)


def _pq_oetf(disp_10k: np.ndarray) -> np.ndarray:
    m1 = 0.1593017578125
    m2 = 78.84375
    c1 = 0.8359375
    c2 = 18.8515625
    c3 = 18.6875
    lm1 = np.power(np.clip(disp_10k, 0.0, 1.0), m1)
    return np.power((c1 + c2 * lm1) / (1.0 + c3 * lm1), m2)


def _srgb_oetf(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def _build_pq_yuv420p10le_frame(width: int, height: int) -> bytes:
    """Build 10-bit limited-range BT.2020 PQ frame with known BT.709 primaries and gray ramp."""
    patches = {
        "pure_red": (0.015, 0.0, 0.0),      # 150 nits pure BT.709 red
        "pure_green": (0.0, 0.015, 0.0),
        "pure_blue": (0.0, 0.0, 0.015),
        "dark_gray": (0.002, 0.002, 0.002),  # 20 nits
        "mid_gray": (0.010, 0.010, 0.010),   # 100 nits -> PQ E' ≈ 0.5081
        "white_203": (0.0203, 0.0203, 0.0203),  # 203 nits -> PQ E' ≈ 0.5807
    }
    order = [
        ("pure_red", "pure_green", "pure_blue"),
        ("dark_gray", "mid_gray", "white_203"),
    ]
    y_plane = np.zeros((height, width), dtype=np.uint16)
    u_plane = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v_plane = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    row_h = height // 2
    col_edges = [0, (width // 3) & ~1, ((2 * width) // 3) & ~1, width]
    kr, kg, kb = 0.2627, 0.6780, 0.0593

    for r_idx in range(2):
        y0, y1 = r_idx * row_h, (r_idx + 1) * row_h
        for c_idx in range(3):
            x0, x1 = col_edges[c_idx], col_edges[c_idx + 1]
            lin_709 = np.array(patches[order[r_idx][c_idx]], dtype=np.float64)
            rgb_pq = _pq_oetf(BT709_TO_BT2020 @ lin_709)
            rp, gp, bp = float(rgb_pq[0]), float(rgb_pq[1]), float(rgb_pq[2])
            yp = kr * rp + kg * gp + kb * bp
            cb = (bp - yp) / (2.0 * (1.0 - kb))
            cr = (rp - yp) / (2.0 * (1.0 - kr))
            y_plane[y0:y1, x0:x1] = int(np.clip(round(64.0 + 876.0 * yp), 0, 1023))
            u_plane[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = int(np.clip(round(512.0 + 896.0 * cb), 0, 1023))
            v_plane[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = int(np.clip(round(512.0 + 896.0 * cr), 0, 1023))

    return y_plane.astype("<u2").tobytes() + u_plane.astype("<u2").tobytes() + v_plane.astype("<u2").tobytes()


def _build_10bit_full_range_bt709_frame(width: int, height: int) -> bytes:
    """Build 10-bit FULL-range BT.709 yuv420p10le frame (black=0, mid=512, white=1023, color patches)."""
    patches_rgb = [
        (0.0, 0.0, 0.0),      # pure black (Y=0)
        (0.5, 0.5, 0.5),      # mid gray
        (1.0, 1.0, 1.0),      # pure white (Y=1023)
        (0.9, 0.1, 0.1),      # red
        (0.1, 0.9, 0.1),      # green
        (0.1, 0.1, 0.9),      # blue
    ]
    y_plane = np.zeros((height, width), dtype=np.uint16)
    u_plane = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v_plane = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    row_h = height // 2
    col_edges = [0, (width // 3) & ~1, ((2 * width) // 3) & ~1, width]
    kr, kg, kb = 0.2126, 0.7152, 0.0722

    for idx, (rp, gp, bp) in enumerate(patches_rgb):
        r_idx, c_idx = divmod(idx, 3)
        y0, y1 = r_idx * row_h, (r_idx + 1) * row_h
        x0, x1 = col_edges[c_idx], col_edges[c_idx + 1]
        yp = kr * rp + kg * gp + kb * bp
        cb = (bp - yp) / (2.0 * (1.0 - kb))
        cr = (rp - yp) / (2.0 * (1.0 - kr))
        y_plane[y0:y1, x0:x1] = int(np.clip(round(1023.0 * yp), 0, 1023))
        u_plane[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = int(np.clip(round(512.0 + 1023.0 * cb), 0, 1023))
        v_plane[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2] = int(np.clip(round(512.0 + 1023.0 * cr), 0, 1023))

    return y_plane.astype("<u2").tobytes() + u_plane.astype("<u2").tobytes() + v_plane.astype("<u2").tobytes()


@pytest.fixture(scope="module")
def hevc_10bit_sdr_bt709_path() -> Path:
    out = CACHE_DIR / "hevc_10bit_sdr_bt709_30f.mp4"
    w, h, n = 320, 180, 30
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p10le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v",
            "libx265",
            "-profile:v",
            "main10",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p10le",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "keyint=15:min-keyint=15:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        (make_indexed_rgb_frame(w, h, i, n).tobytes() for i in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_10bit_hdr_pq_path() -> Path:
    out = CACHE_DIR / "hevc_10bit_hdr_pq_15f.mp4"
    w, h, n = 640, 360, 15
    fb = _build_pq_yuv420p10le_frame(w, h)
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
            "keyint=15:min-keyint=15:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error",
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-color_range",
            "tv",
        ],
        (fb for _ in range(n)),
        ffmpeg_in_args=[
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-color_range",
            "tv",
        ],
    )


@pytest.fixture(scope="module")
def hevc_p3_sdr_path() -> Path:
    out = CACHE_DIR / "hevc_p3_sdr_15f.mp4"
    w, h, n = 640, 360, 15
    # Encode pure BT.709 red/green/blue primaries inside Display P3 RGB container
    img = np.zeros((h, w, 3), dtype=np.uint8)
    row_h = h // 2
    col_edges = [0, (w // 3) & ~1, ((2 * w) // 3) & ~1, w]
    patches_709 = [
        [(0.8, 0.0, 0.0), (0.0, 0.8, 0.0), (0.0, 0.0, 0.8)],
        [(0.2, 0.2, 0.2), (0.5, 0.5, 0.5), (0.85, 0.85, 0.85)],
    ]
    for r_idx in range(2):
        for c_idx in range(3):
            lin_709 = np.array(patches_709[r_idx][c_idx], dtype=np.float64)
            lin_p3 = _BT709_TO_P3 @ lin_709
            srgb_p3 = np.clip(np.rint(_srgb_oetf(lin_p3) * 255.0), 0, 255).astype(np.uint8)
            img[r_idx * row_h : (r_idx + 1) * row_h, col_edges[c_idx] : col_edges[c_idx + 1]] = srgb_p3
    fb = img.tobytes()
    return _encode_raw_frames(
        out,
        w,
        h,
        30,
        "rgb24",
        [
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=bt709:color_primaries=smpte432:color_trc=bt709:range=tv",
            "-c:v",
            "libx265",
            "-preset",
            "fast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "keyint=15:min-keyint=15:colorprim=smpte432:transfer=bt709:colormatrix=bt709:range=limited:log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "smpte432",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
        (fb for _ in range(n)),
    )


@pytest.fixture(scope="module")
def hevc_10bit_full_range_bt709_path() -> Path:
    out = CACHE_DIR / "hevc_10bit_full_range_bt709_15f.mp4"
    w, h, n = 640, 360, 15
    fb = _build_10bit_full_range_bt709_frame(w, h)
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
            "8",
            "-pix_fmt",
            "yuv420p10le",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "keyint=15:min-keyint=15:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=full:log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "pc",
        ],
        (fb for _ in range(n)),
        ffmpeg_in_args=[
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "pc",
        ],
    )


class TestBitDepthAndColorMetadata:
    def test_10bit_sdr_bt709_not_marked_as_hdr(self, hevc_10bit_sdr_bt709_path: Path):
        """HEVC Main10 + BT.709 SDR must report is_10bit=True, is_hdr=False, is_hdr_10bit=False."""
        gt = decode_ground_truth_pyav(hevc_10bit_sdr_bt709_path, [0, 10, 29])

        with metalcv.VideoCapture(
            str(hevc_10bit_sdr_bt709_path), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as cap:
            assert cap.info.is_10bit is True
            assert cap.info.is_hdr is False
            assert cap.info.is_hdr_10bit is False
            frames = [f.copy() for f in cap]
            assert len(frames) == 30
            for idx in (0, 10, 29):
                mae = float(np.mean(np.abs(frames[idx].astype(np.float32) - gt[idx].astype(np.float32))))
                assert mae < 2.5, f"10-bit SDR VideoCapture frame {idx} MAE={mae:.2f}"

        with metalcv.VideoReader(
            str(hevc_10bit_sdr_bt709_path), format="RGB", dtype="uint8", layout="HWC", device="numpy"
        ) as vr:
            assert vr.info.is_10bit is True
            assert vr.info.is_hdr is False
            assert vr.info.is_hdr_10bit is False
            batch = vr.get_batch([0, 10, -1]).copy()
            for b, idx in enumerate((0, 10, 29)):
                mae = float(np.mean(np.abs(batch[b].astype(np.float32) - gt[idx].astype(np.float32))))
                assert mae < 2.5, f"10-bit SDR VideoReader frame {idx} MAE={mae:.2f}"

    def test_hdr_10bit_hlg_video_reader_get_batch(self, hevc_10bit_hdr_hlg_path: Path):
        """Verify VideoReader.get_batch matches VideoCapture HDR HLG -> sRGB and BT2020_HDR."""
        with metalcv.VideoReader(str(hevc_10bit_hdr_hlg_path), device="numpy") as vr:
            assert vr.info.is_10bit is True
            assert vr.info.is_hdr is True
            assert vr.info.is_hdr_10bit is True

            srgb_batch = vr.get_batch(
                [0, 15, -1], format="RGB", dtype="uint8", layout="HWC", color_space="srgb"
            ).copy()
            hdr_batch = vr.get_batch(
                [0, 15, -1], format="RGB", dtype="float32", layout="HWC", color_space="bt2020_hdr"
            ).copy()

        assert srgb_batch.shape == (3, 360, 640, 3)
        assert hdr_batch.shape == (3, 360, 640, 3)
        for b in range(3):
            ys_r, xs_r = hdr_patch_slice(360, 640, "pure_red")
            red = srgb_batch[b, ys_r, xs_r].astype(np.float32).mean(axis=(0, 1))
            assert red[0] > 120.0 and red[1] < 15.0 and red[2] < 15.0, f"VideoReader HLG red wrong: {red}"

            ys_w, xs_w = hdr_patch_slice(360, 640, "white_75")
            w75 = hdr_batch[b, ys_w, xs_w].mean(axis=(0, 1))
            np.testing.assert_allclose(w75, [0.75, 0.75, 0.75], atol=0.03)

    def test_hdr_10bit_pq_capture_and_reader(self, hevc_10bit_hdr_pq_path: Path):
        """Verify 10-bit SMPTE ST 2084 PQ HDR -> sRGB tone/gamut mapping and bt2020_hdr passthrough."""
        with metalcv.VideoCapture(
            str(hevc_10bit_hdr_pq_path), format="RGB", dtype="uint8", layout="HWC", color_space="srgb", device="numpy"
        ) as cap:
            assert cap.info.is_10bit is True
            assert cap.info.is_hdr is True
            assert cap.info.is_hdr_10bit is True
            ok, pq_srgb = cap.read()
            assert ok
            pq_srgb = pq_srgb.copy()

        with metalcv.VideoReader(str(hevc_10bit_hdr_pq_path), device="numpy") as vr:
            assert vr.info.is_10bit is True
            assert vr.info.is_hdr is True
            assert vr.info.is_hdr_10bit is True
            vr_srgb = vr.get_batch([0, 7], format="RGB", dtype="uint8", color_space="srgb").copy()
            vr_hdr = vr.get_batch([0], format="RGB", dtype="float32", color_space="bt2020_hdr").copy()[0]

        np.testing.assert_allclose(vr_srgb[0], pq_srgb, atol=1)

        ys_r, xs_r = hdr_patch_slice(360, 640, "pure_red")
        red = pq_srgb[ys_r, xs_r].astype(np.float32).mean(axis=(0, 1))
        assert red[0] > 130.0 and red[1] < 15.0 and red[2] < 15.0, f"PQ pure red wrong: {red}"

        ys_g, xs_g = hdr_patch_slice(360, 640, "pure_green")
        green = pq_srgb[ys_g, xs_g].astype(np.float32).mean(axis=(0, 1))
        assert green[1] > 130.0 and green[0] < 15.0 and green[2] < 15.0, f"PQ pure green wrong: {green}"

        ys_d, xs_d = hdr_patch_slice(360, 640, "dark_gray")
        ys_m, xs_m = hdr_patch_slice(360, 640, "mid_gray")
        ys_w, xs_w = hdr_patch_slice(360, 640, "white_75")
        dark = pq_srgb[ys_d, xs_d].astype(np.float32).mean(axis=(0, 1))
        mid = pq_srgb[ys_m, xs_m].astype(np.float32).mean(axis=(0, 1))
        white = pq_srgb[ys_w, xs_w].astype(np.float32).mean(axis=(0, 1))
        for vals in (dark, mid, white):
            assert float(vals.max() - vals.min()) < 5.0
        assert dark.mean() < mid.mean() < white.mean()

        # Verify PQ E' passthrough values: 100 nits -> ~0.508, 203 nits -> ~0.581
        np.testing.assert_allclose(vr_hdr[ys_m, xs_m].mean(axis=(0, 1)), [0.5081, 0.5081, 0.5081], atol=0.03)
        np.testing.assert_allclose(vr_hdr[ys_w, xs_w].mean(axis=(0, 1)), [0.5807, 0.5807, 0.5807], atol=0.03)

    def test_display_p3_sdr_gamut_mapping(self, hevc_p3_sdr_path: Path):
        """Verify Display P3 SDR maps P3->sRGB gamut cleanly without marking video as HDR."""
        with metalcv.VideoCapture(
            str(hevc_p3_sdr_path), format="RGB", dtype="uint8", layout="HWC", color_space="srgb", device="numpy"
        ) as cap:
            assert cap.info.is_hdr is False
            assert cap.info.is_hdr_10bit is False
            ok, cap_img = cap.read()
            assert ok
            cap_img = cap_img.copy()

        with metalcv.VideoReader(str(hevc_p3_sdr_path), device="numpy") as vr:
            assert vr.info.is_hdr is False
            vr_img = vr.get_batch([0, 7], format="RGB", dtype="uint8", color_space="srgb").copy()[0]

        np.testing.assert_allclose(vr_img, cap_img, atol=1)
        ys_r, xs_r = hdr_patch_slice(360, 640, "pure_red")
        red = cap_img[ys_r, xs_r].astype(np.float32).mean(axis=(0, 1))
        # Without P3->709 gamut map, G would be ~46/255; with gamut map, G & B stay near 0!
        assert red[0] > 200.0 and red[1] < 20.0 and red[2] < 20.0, f"P3 pure red wrong: {red}"

    def test_10bit_full_range_bt709(self, hevc_10bit_full_range_bt709_path: Path):
        """Verify 10-bit full-range (x42f) preserves true black (0) and white (255) without clipping."""
        with metalcv.VideoCapture(
            str(hevc_10bit_full_range_bt709_path), format="RGB", dtype="float32", layout="HWC", device="numpy"
        ) as cap:
            assert cap.info.is_10bit is True
            assert cap.info.is_hdr is False
            assert cap.info.is_hdr_10bit is False
            ok, cap_f32 = cap.read()
            assert ok
            cap_f32 = cap_f32.copy()

        with metalcv.VideoReader(str(hevc_10bit_full_range_bt709_path), device="numpy") as vr:
            assert vr.info.is_10bit is True
            assert vr.info.is_hdr is False
            vr_f32 = vr.get_batch([0, -1], format="RGB", dtype="float32").copy()[0]

        np.testing.assert_allclose(vr_f32, cap_f32, atol=1e-3)
        ys_b, xs_b = hdr_patch_slice(360, 640, "pure_red")   # slot (0,0) = pure black
        ys_m, xs_m = hdr_patch_slice(360, 640, "pure_green") # slot (0,1) = mid gray (0.5)
        ys_w, xs_w = hdr_patch_slice(360, 640, "pure_blue")  # slot (0,2) = pure white (1.0)
        np.testing.assert_allclose(cap_f32[ys_b, xs_b].mean(axis=(0, 1)), [0.0, 0.0, 0.0], atol=0.03)
        np.testing.assert_allclose(cap_f32[ys_m, xs_m].mean(axis=(0, 1)), [0.5, 0.5, 0.5], atol=0.03)
        np.testing.assert_allclose(cap_f32[ys_w, xs_w].mean(axis=(0, 1)), [1.0, 1.0, 1.0], atol=0.03)
