"""Color accuracy (BT.709 SDR, 10-bit BT.2020 HLG HDR) and 4x4 antialiasing quality tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import metalcv
from conftest import decode_ground_truth_exact_bt709, decode_ground_truth_pyav, hdr_patch_slice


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
