"""Comprehensive frame-exact tests for metalcv.VideoReader and metalcv.decord."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import metalcv
from metalcv import decord
from conftest import decode_frame_id, decode_ground_truth_pyav


def _resolve_indices(indices: list[int], length: int) -> list[int]:
    return [i + length if i < 0 else i for i in indices]


def _assert_batch_matches_pyav(
    video_path: Path,
    indices: list[int],
    batch_np: np.ndarray,
    total_frames: int,
    max_mae: float = 2.5,
) -> None:
    resolved = _resolve_indices(indices, total_frames)
    assert batch_np.shape[0] == len(resolved)
    gt = decode_ground_truth_pyav(video_path, sorted(set(resolved)))
    for out_pos, frame_idx in enumerate(resolved):
        got = batch_np[out_pos]
        expected = gt[frame_idx]
        assert got.shape == expected.shape, f"Shape mismatch at slot {out_pos} (frame {frame_idx})"
        decoded_id = decode_frame_id(got)
        assert decoded_id == frame_idx, (
            f"{video_path.name}: slot {out_pos} requested frame {frame_idx}, decoded frame ID {decoded_id}"
        )
        mae = float(np.mean(np.abs(got.astype(np.float32) - expected.astype(np.float32))))
        assert mae < max_mae, (
            f"{video_path.name}: frame {frame_idx} MAE={mae:.3f} exceeds {max_mae} vs PyAV"
        )


class TestCodecProbe:
    def test_probe_codecs_apple_silicon(self):
        support = metalcv.probe_codecs()
        assert support.h264 is True
        assert support.hevc is True
        # VP9 supplemental decoder registration unlocks hardware VP9 on Apple Silicon
        assert support.vp9 is True
        # AV1 hardware decode is available on M3/M4
        assert isinstance(support.av1, bool)


class TestVideoReaderMultiCodec:
    @pytest.mark.parametrize(
        "indices",
        [
            [0, 5, 10, 29],            # sorted
            [24, 0, 8],                # unsorted
            [5, 5, 10],                # duplicates
            [24, 0, 24, 0, 8],         # unsorted + duplicates
            [-1, -5],                  # negative
            [-1, 0, -90],              # negative boundary
            [1, 3, 7, 11, 15, 22, 27], # intra-GOP (exercises cursor resume & B-pyramid)
            [2, 32, 62, 88],           # cross-GOP (all 3 GOPs)
            [89, 59, 29, 0],           # reverse cross-GOP
        ],
    )
    def test_h264_bpyramid_frame_exact(self, h264_bpyramid_path: Path, indices: list[int]):
        """H.264 B-pyramid WITHOUT sdtp box: tests 1-byte NAL header B-frame skip fallback."""
        with metalcv.VideoReader(str(h264_bpyramid_path), device="numpy") as vr:
            assert len(vr) == 90
            batch = vr.get_batch(indices)
            assert batch.dtype == np.uint8
            assert batch.shape == (len(indices), 720, 1280, 3)
            _assert_batch_matches_pyav(h264_bpyramid_path, indices, batch, 90)

    @pytest.mark.parametrize(
        "indices",
        [
            [0, 15, 30, 59],           # intra-GOP 4K
            [24, 0, 8],                # unsorted
            [5, 5, 10],                # duplicates
            [-1, -5],                  # negative
            [5, 65, 125, 149],         # cross-GOP (GOP=60, 150 frames)
            [130, 70, 10, 130],        # reverse cross-GOP + duplicate
        ],
    )
    def test_hevc_8bit_4k_frame_exact(self, hevc_8bit_4k_path: Path, indices: list[int]):
        with metalcv.VideoReader(str(hevc_8bit_4k_path), device="numpy") as vr:
            assert len(vr) == 150
            assert vr.info.width == 3840 and vr.info.height == 2160
            batch = vr.get_batch(indices)
            assert batch.shape == (len(indices), 2160, 3840, 3)
            _assert_batch_matches_pyav(hevc_8bit_4k_path, indices, batch, 150)

    @pytest.mark.parametrize(
        "indices",
        [
            [0, 7, 15, 29],
            [24, 0, 8],
            [5, 5, 10],
            [-1, -5],
            [2, 32, 58],
        ],
    )
    def test_av1_mp4_frame_exact(self, av1_mp4_path: Path, indices: list[int]):
        """Verify native Apple Silicon AV1 decode on av01 MP4."""
        try:
            vr = metalcv.VideoReader(str(av1_mp4_path), device="numpy")
        except RuntimeError as exc:
            if "-12906" in str(exc):
                pytest.skip(f"No VideoToolbox AV1 decoder available on this host/VM: {exc}")
            raise
        with vr:
            assert len(vr) == 60
            batch = vr.get_batch(indices)
            assert batch.shape == (len(indices), 360, 640, 3)
            _assert_batch_matches_pyav(av1_mp4_path, indices, batch, 60)

    @pytest.mark.parametrize(
        "indices",
        [
            [0, 7, 15, 29],
            [24, 0, 8],
            [5, 5, 10],
            [-1, -5],
            [2, 32, 58],
        ],
    )
    def test_vp9_mp4_frame_exact(self, vp9_mp4_path: Path, indices: list[int]):
        """Verify VTRegisterSupplementalVideoDecoderIfAvailable unlocks native VP9 decode."""
        with metalcv.VideoReader(str(vp9_mp4_path), device="numpy") as vr:
            assert len(vr) == 60
            assert vr.info.has_hardware_decode is True
            batch = vr.get_batch(indices)
            assert batch.shape == (len(indices), 360, 640, 3)
            _assert_batch_matches_pyav(vp9_mp4_path, indices, batch, 60)

    def test_get_batch_fused_preprocess_options(self, h264_bpyramid_path: Path):
        indices = [24, 0, 8, 55]
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        with metalcv.VideoReader(str(h264_bpyramid_path), device="numpy") as vr:
            raw_f32 = vr.get_batch(indices, resize=(224, 224), format="RGB", dtype="float32", layout="HWC").copy()
            norm_f16 = vr.get_batch(
                indices,
                resize=(224, 224),
                format="RGB",
                dtype="float16",
                layout="NCHW",
                mean=mean,
                std=std,
            ).copy()

        assert raw_f32.shape == (4, 224, 224, 3) and raw_f32.dtype == np.float32
        assert norm_f16.shape == (4, 3, 224, 224) and norm_f16.dtype == np.float16
        for b, fid in enumerate(indices):
            assert decode_frame_id(raw_f32[b]) == fid

        mean_arr = np.array(mean, dtype=np.float32)[None, :, None, None]
        std_arr = np.array(std, dtype=np.float32)[None, :, None, None]
        expected = (np.transpose(raw_f32, (0, 3, 1, 2)) - mean_arr) / std_arr
        np.testing.assert_allclose(norm_f16.astype(np.float32), expected, atol=1e-2)

    def test_single_index_and_out_of_bounds(self, h264_bpyramid_path: Path):
        with metalcv.VideoReader(str(h264_bpyramid_path), device="numpy") as vr:
            f0 = vr[0]
            assert f0.shape == (720, 1280, 3)
            assert decode_frame_id(f0) == 0

            flast = vr[-1]
            assert flast.shape == (720, 1280, 3)
            assert decode_frame_id(flast) == 89

            with pytest.raises((IndexError, ValueError)):
                _ = vr.get_batch([90])
            with pytest.raises((IndexError, ValueError)):
                _ = vr.get_batch([-91])
            with pytest.raises((IndexError, ValueError)):
                _ = vr[90]


class TestDecordCompatibility:
    def test_decord_drop_in_api(self, h264_bpyramid_path: Path):
        """Verify `from metalcv import decord` drop-in VideoReader compatibility."""
        vr = decord.VideoReader(str(h264_bpyramid_path), ctx=decord.cpu(0))
        assert len(vr) == 90
        assert abs(vr.get_avg_fps() - 30.0) < 0.5

        f12 = vr[12].asnumpy()
        assert f12.shape == (720, 1280, 3)
        assert f12.dtype == np.uint8
        assert decode_frame_id(f12) == 12

        indices = [24, 0, 8, 8, -1]
        batch = vr.get_batch(indices).asnumpy()
        assert batch.shape == (5, 720, 1280, 3)
        _assert_batch_matches_pyav(h264_bpyramid_path, indices, batch, 90)

        # Resize via width / height constructor args (decord convention)
        vr_small = decord.VideoReader(str(h264_bpyramid_path), ctx=decord.cpu(0), width=320, height=180)
        b_small = vr_small.get_batch([0, 15, 45]).asnumpy()
        assert b_small.shape == (3, 180, 320, 3)
        for pos, fid in enumerate([0, 15, 45]):
            assert decode_frame_id(b_small[pos]) == fid
