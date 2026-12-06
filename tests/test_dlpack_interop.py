"""DLPack v1.0, Python Buffer Protocol, PyTorch MPS async GPU hazard, and MLX lazy-eval tests."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest

import metalcv


class TestNumPyZeroCopy:
    @pytest.mark.parametrize("dtype,np_dtype", [("uint8", np.uint8), ("float16", np.float16), ("float32", np.float32)])
    @pytest.mark.parametrize("layout", ["HWC", "NCHW"])
    def test_frame_dlpack_and_buffer_protocol_zero_copy(
        self, h264_bpyramid_path: Path, dtype: str, np_dtype, layout: str
    ):
        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(160, 90), format="RGB", dtype=dtype, layout=layout, device="raw"
        ) as cap:
            ok, frame = cap.read()
            assert ok and frame is not None

            cpu_ptr = frame._debug_cpu_ptr()
            assert cpu_ptr != 0
            assert frame._debug_mtl_buffer_ptr() != 0
            assert frame._debug_dlpack_refcount() == 0

            # 1. np.from_dlpack (explicit CPU dl_device or CPU default)
            arr_dl = np.from_dlpack(frame, device="cpu") if hasattr(np, "from_dlpack") else np.from_dlpack(frame)
            assert arr_dl.dtype == np_dtype
            expected_shape = (90, 160, 3) if layout == "HWC" else (3, 90, 160)
            assert arr_dl.shape == expected_shape
            assert arr_dl.__array_interface__["data"][0] == cpu_ptr, "np.from_dlpack made a copy!"
            assert frame._debug_dlpack_refcount() == 1

            # 2. np.asarray(..., copy=False) via Frame.__array__ AND direct MetalTensor Buffer Protocol
            arr_buf = np.asarray(frame, copy=False)
            assert arr_buf.dtype == np_dtype
            assert arr_buf.shape == expected_shape
            assert arr_buf.__array_interface__["data"][0] == cpu_ptr, "np.asarray(copy=False) made a copy!"
            assert frame._debug_dlpack_refcount() == 2

            arr_raw_buf = np.asarray(frame.tensor, copy=False)
            assert arr_raw_buf.dtype == np_dtype
            assert arr_raw_buf.shape == expected_shape
            assert arr_raw_buf.__array_interface__["data"][0] == cpu_ptr, "MetalTensor Py_bf_getbuffer made a copy!"
            assert frame._debug_dlpack_refcount() == 3

            # 3. memoryview via Python Buffer Protocol
            mv = memoryview(frame)
            assert frame._debug_dlpack_refcount() == 4
            assert np.array_equal(arr_dl, arr_buf)
            assert np.array_equal(arr_dl, arr_raw_buf)

            mv.release()
            del mv
            assert frame._debug_dlpack_refcount() == 3

            del arr_raw_buf
            gc.collect()
            assert frame._debug_dlpack_refcount() == 2

            del arr_buf
            gc.collect()
            assert frame._debug_dlpack_refcount() == 1

            del arr_dl
            gc.collect()
            assert frame._debug_dlpack_refcount() == 0

    def test_batch_dlpack_zero_copy_and_lifetime_after_batch_deleted(self, h264_bpyramid_path: Path):
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            batch = vr.get_batch([0, 10, 20], resize=(160, 90), format="RGB", dtype="uint8", layout="HWC")
            cpu_ptr = batch._debug_cpu_ptr()
            arr = np.from_dlpack(batch, device="cpu")
            assert arr.shape == (3, 90, 160, 3)
            assert arr.__array_interface__["data"][0] == cpu_ptr
            snapshot = arr.copy()

            # Drop Python Batch wrapper while NumPy DLPack consumer is still alive
            del batch
            gc.collect()

            # Allocate several new batches to force pool activity; `arr` MUST NOT be overwritten!
            for _ in range(5):
                other = vr.get_batch([5, 15, 25], resize=(160, 90), format="RGB", dtype="uint8", layout="HWC")
                del other
            np.testing.assert_array_equal(arr, snapshot)
            del arr
            gc.collect()


class TestPyTorchMPSInterop:
    def test_mps_from_dlpack_conv2d_sdpa_slice_backward(self, h264_bpyramid_path: Path):
        torch = pytest.importorskip("torch")
        assert torch.backends.mps.is_available(), "PyTorch MPS must be available on Apple Silicon"

        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            batch_f32 = vr.get_batch([0, 8, 16, 24], resize=(64, 64), format="RGB", dtype="float32", layout="NCHW")
            np_ref = np.asarray(batch_f32, copy=False).copy()

            t = torch.from_dlpack(batch_f32)
            assert t.device.type == "mps", f"Expected MPS tensor, got {t.device}"
            assert t.dtype == torch.float32
            assert tuple(t.shape) == (4, 3, 64, 64)
            assert t.is_contiguous()
            np.testing.assert_allclose(t.cpu().numpy(), np_ref, atol=1e-6)

            # Slicing t[1]
            s1 = t[1]
            assert s1.device.type == "mps"
            np.testing.assert_allclose(s1.cpu().numpy(), np_ref[1], atol=1e-6)

            # nn.Conv2d + scaled_dot_product_attention + loss.backward()
            conv = torch.nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1).to("mps")
            feat = conv(t)  # (4, 16, 32, 32)
            # Treat spatial tokens (B, H=2, L=64, D=8) for SDPA
            pooled = torch.nn.functional.adaptive_avg_pool2d(feat, (8, 8))  # (4, 16, 8, 8)
            tokens = pooled.view(4, 2, 8, 64).transpose(2, 3).contiguous()  # (4, 2, 64, 8)
            attn = torch.nn.functional.scaled_dot_product_attention(tokens, tokens, tokens)
            loss = attn.pow(2).mean()
            loss.backward()

            assert conv.weight.grad is not None
            assert torch.isfinite(conv.weight.grad).all()
            assert float(conv.weight.grad.abs().sum().item()) > 0.0

            # Also verify FP16 MPS zero-copy import
            batch_f16 = vr.get_batch([0, 8], resize=(64, 64), format="RGB", dtype="float16", layout="NCHW")
            t16 = torch.from_dlpack(batch_f16)
            assert t16.device.type == "mps" and t16.dtype == torch.float16
            assert torch.isfinite(t16).all()
            torch.mps.synchronize()

    def test_mps_async_matmul_corruption_stress_get_batch(self, h264_bpyramid_path: Path):
        """CRITICAL Dual-Gate Reclamation stress test (100+ async 4096x4096 MPS matmuls).

        Each batch has shape (4, 1024, 1024, 4) float32 == 4096*4096 floats (64 MB MTLBuffer).
        Immediately deletes the batch & Tensor after queuing `t @ W` on MPSStream (so PyTorch
        fires DLManagedTensor.deleter eagerly on CPU while GPU GEMM is STILL running!), and
        immediately calls `get_batch` with different frames to provoke buffer pool reuse.
        Gate 2 (`CFGetRetainCount == 1`) MUST prevent any slot overwrite -> 0% corruption!
        """
        torch = pytest.importorskip("torch")
        assert torch.backends.mps.is_available()
        torch.manual_seed(42)
        W = (torch.randn(4096, 4096, device="mps", dtype=torch.float32) * 0.01).contiguous()
        torch.mps.synchronize()

        index_sets = [
            [0, 10, 20, 30],
            [5, 15, 25, 35],
            [2, 12, 22, 32],
            [8, 18, 28, 38],
        ]

        # 1. Compute exact synchronized ground-truth matmul signatures for each index set
        ref_signatures: list[tuple[float, float]] = []
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            for idxs in index_sets:
                b = vr.get_batch(idxs, resize=(1024, 1024), format="RGBA", dtype="float32", layout="HWC")
                t = torch.from_dlpack(b).view(4096, 4096)
                out = t @ W
                torch.mps.synchronize()
                sig = (float(out.sum().item()), float(out[::64, ::64].abs().mean().item()))
                ref_signatures.append(sig)
                del out, t, b
                torch.mps.synchronize()

            # Verify the distinct frame sets genuinely produce distinct matmul signatures
            # (so an overwrite with another frame's data is GUARANTEED to be detected!)
            assert len({round(s[0], 1) for s in ref_signatures}) == len(index_sets), (
                f"Expected distinct matmul signatures across frame sets, got {ref_signatures}"
            )

            # 2. Run 104 back-to-back UNSYNCHRONIZED async matmuls + immediate pool pressure
            gc.collect()
            stats_before = metalcv.pool_stats()
            pending: list[tuple[int, torch.Tensor, torch.Tensor]] = []
            num_iters = 104
            for it in range(num_iters):
                k = it % len(index_sets)
                b = vr.get_batch(index_sets[k], resize=(1024, 1024), format="RGBA", dtype="float32", layout="HWC")
                t = torch.from_dlpack(b).view(4096, 4096)
                # Enqueue heavy 4096x4096 GEMM directly reading metalcv's MTLBuffer on GPU
                out = t @ W
                s_sum = out.sum()
                s_mean = out[::64, ::64].abs().mean()
                # IMMEDIATELY drop Python Tensor & Batch BEFORE GPU finishes!
                # PyTorch calls DLManagedTensor.deleter right here on CPU while MPSStream
                # still holds MTLBuffer on GPU.
                del out, t, b
                pending.append((k, s_sum, s_mean))

                # Periodically check completed scalars so GPU queue stays saturated but bounded
                if len(pending) >= 8:
                    torch.mps.synchronize()
                    for pk, ps, pm in pending:
                        ref_sum, ref_mean = ref_signatures[pk]
                        got_sum = float(ps.item())
                        got_mean = float(pm.item())
                        assert abs(got_sum - ref_sum) <= max(1e-2, abs(ref_sum) * 1e-3), (
                            f"ASYNC MPS CORRUPTION detected (set {pk}): sum got={got_sum}, expected={ref_sum}"
                        )
                        assert abs(got_mean - ref_mean) <= max(1e-4, abs(ref_mean) * 1e-3), (
                            f"ASYNC MPS CORRUPTION detected (set {pk}): mean got={got_mean}, expected={ref_mean}"
                        )
                    pending.clear()

            if pending:
                torch.mps.synchronize()
                for pk, ps, pm in pending:
                    ref_sum, ref_mean = ref_signatures[pk]
                    assert abs(float(ps.item()) - ref_sum) <= max(1e-2, abs(ref_sum) * 1e-3)
                    assert abs(float(pm.item()) - ref_mean) <= max(1e-4, abs(ref_mean) * 1e-3)
                pending.clear()

        torch.mps.synchronize()
        gc.collect()
        stats_after = metalcv.pool_stats()
        # Verify DualGateBufferPool actually reclaimed slots once GPU work finished
        assert stats_after.reclaimed_count > stats_before.reclaimed_count, (
            f"Expected slots to be reclaimed after MPS work finished: before={stats_before}, after={stats_after}"
        )
        assert stats_after.active_slots == 0, f"Active slots leaked after MPS stress: {stats_after}"

    def test_mps_async_matmul_corruption_stress_stream_capture(self, h264_bpyramid_path: Path):
        """Also verify Dual-Gate Reclamation under VideoCapture streaming with 4096x4096 MPS matmuls."""
        torch = pytest.importorskip("torch")
        assert torch.backends.mps.is_available()
        torch.manual_seed(7)
        W = (torch.randn(4096, 4096, device="mps", dtype=torch.float32) * 0.01).contiguous()
        torch.mps.synchronize()

        # First compute reference sums for frames 0..15 cleanly
        ref_sums: list[float] = []
        with metalcv.VideoCapture(
            str(h264_bpyramid_path), resize=(2048, 2048), format="RGBA", dtype="float32", layout="HWC", device="raw"
        ) as cap:
            for _ in range(16):
                ok, f = cap.read()
                assert ok
                t = torch.from_dlpack(f).view(4096, 4096)
                out = t @ W
                torch.mps.synchronize()
                ref_sums.append(float(out.sum().item()))
                del out, t, f
                torch.mps.synchronize()

            # Now run 32 async streaming iterations (2 passes of frames 0..15)
            pending: list[tuple[int, torch.Tensor]] = []
            for _pass in range(2):
                assert cap.seek(0)
                for idx in range(16):
                    ok, f = cap.read()
                    assert ok
                    t = torch.from_dlpack(f).view(4096, 4096)
                    out = t @ W
                    pending.append((idx, out.sum()))
                    del out, t, f
                    if len(pending) >= 6:
                        torch.mps.synchronize()
                        for pidx, psum in pending:
                            got = float(psum.item())
                            exp = ref_sums[pidx]
                            assert abs(got - exp) <= max(1e-2, abs(exp) * 1e-3), (
                                f"VideoCapture async MPS corruption at frame {pidx}: got={got}, expected={exp}"
                            )
                        pending.clear()

            if pending:
                torch.mps.synchronize()
                for pidx, psum in pending:
                    got = float(psum.item())
                    exp = ref_sums[pidx]
                    assert abs(got - exp) <= max(1e-2, abs(exp) * 1e-3)
                pending.clear()

        torch.mps.synchronize()
        gc.collect()


class TestMLXInterop:
    @pytest.mark.parametrize("dtype", ["uint8", "float16", "float32"])
    def test_mlx_from_dlpack_accuracy(self, h264_bpyramid_path: Path, dtype: str):
        mx = pytest.importorskip("mlx.core")
        mx_dtype = getattr(mx, dtype)
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            batch = vr.get_batch([0, 12, 24], resize=(128, 128), format="RGB", dtype=dtype, layout="HWC")
            np_ref = np.asarray(batch, copy=False).copy()

            m = mx.from_dlpack(batch)
            assert m.dtype == mx_dtype
            assert tuple(m.shape) == (3, 128, 128, 3)
            mx.eval(m)
            np.testing.assert_allclose(np.array(m), np_ref, atol=1e-5)

    def test_mlx_lazy_eval_no_corruption_no_deadlock_and_full_reclaim(self, h264_bpyramid_path: Path):
        """CRITICAL MLX lazy-eval test: queue lazy ops BEFORE mx.eval while decoding more batches.

        Verifies:
        1. DualGateBufferPool never overwrites buffers held inside unevaluated MLX graphs.
        2. MLX background Metal completion handler calling DLManagedTensor.deleter NEVER deadlocks GIL.
        3. Full pool reclamation after mx.eval + del.
        """
        mx = pytest.importorskip("mlx.core")
        gc.collect()
        stats_start = metalcv.pool_stats()

        lazy_results = []
        expected_results = []
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            for step in range(20):
                idxs = [(step * 3) % 90, (step * 3 + 1) % 90]
                batch = vr.get_batch(idxs, resize=(160, 160), format="RGB", dtype="float32", layout="HWC")
                # Reference copy computed via CPU pointer before dropping Python batch
                ref = np.asarray(batch, copy=False).copy() * 2.0 + 1.0
                expected_results.append(ref)

                # Import into MLX and build lazy graph WITHOUT calling mx.eval yet!
                arr = mx.from_dlpack(batch)
                y = arr * 2.0 + 1.0
                lazy_results.append(y)

                # Immediately drop Python references to `arr` and `batch` while `y` is unevaluated
                del arr, batch

        # Evaluate ALL 20 lazy graphs together (exercises MLX async completion deleters!)
        mx.eval(*lazy_results)
        mx.synchronize()

        for step, (y, exp) in enumerate(zip(lazy_results, expected_results)):
            got = np.array(y)
            np.testing.assert_allclose(
                got, exp, atol=1e-5, err_msg=f"MLX lazy graph step {step} was corrupted before mx.eval!"
            )

        # Drop all MLX outputs and verify full pool reclamation
        del lazy_results, expected_results
        mx.synchronize()
        gc.collect()

        # Perform one small read to trigger pool reclamation check / verify slots are idle
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            b_final = vr.get_batch([0, 1], resize=(160, 160), format="RGB", dtype="float32", layout="HWC")
            del b_final
        gc.collect()

        stats_end = metalcv.pool_stats()
        assert stats_end.active_slots == 0, f"MLX leaked active pool slots after eval+del: {stats_end}"
        assert stats_end.reclaimed_count > stats_start.reclaimed_count, (
            f"Expected pool reclamation after MLX release: start={stats_start}, end={stats_end}"
        )


class TestDLPackEdgeCases:
    def test_dlpack_copy_true_max_version_and_invalid_args(self, h264_bpyramid_path: Path):
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            batch = vr.get_batch([0, 5], resize=(64, 64), format="RGB", dtype="float32", layout="HWC")
            orig_ptr = batch._debug_cpu_ptr()

            # 1. copy=True allocates an independent buffer and isolates mutations
            copied = np.from_dlpack(batch, device="cpu", copy=True)
            assert copied.__array_interface__["data"][0] != orig_ptr
            np.testing.assert_array_equal(copied, batch.numpy())
            copied[0, 0, 0, 0] = -999.0
            assert float(batch.numpy()[0, 0, 0, 0]) != -999.0
            del copied

            # 2. max_version=(0, 8) yields legacy "dltensor" capsule, (1, 0) yields "dltensor_versioned"
            import ctypes
            pyapi = ctypes.pythonapi
            pyapi.PyCapsule_GetName.restype = ctypes.c_char_p
            pyapi.PyCapsule_GetName.argtypes = [ctypes.py_object]

            cap_v0 = batch.__dlpack__(max_version=(0, 8), dl_device=(1, 0))
            assert pyapi.PyCapsule_GetName(cap_v0) == b"dltensor"
            del cap_v0

            cap_v1 = batch.__dlpack__(max_version=(1, 0), dl_device=(8, 0))
            assert pyapi.PyCapsule_GetName(cap_v1) == b"dltensor_versioned"
            del cap_v1

            # 3. Invalid max_version & invalid dl_device raise appropriate errors
            with pytest.raises(ValueError):
                batch.__dlpack__(max_version=(-1, 0))
            with pytest.raises(ValueError):
                batch.__dlpack__(max_version=(1,))
            with pytest.raises(BufferError):
                batch.__dlpack__(dl_device=(2, 0))  # kDLCUDA unsupported
            with pytest.raises(BufferError):
                batch.__dlpack__(dl_device=(1, 1))  # non-zero device_id unsupported
            with pytest.raises(BufferError):
                batch.__dlpack__(dl_device=(1,))

            assert batch._debug_dlpack_refcount() == 0
            del batch
        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_empty_batch_dlpack_exports(self, h264_bpyramid_path: Path):
        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            empty_b = vr.get_batch([], resize=(64, 64), format="RGB", dtype="float32", layout="HWC")
            assert len(empty_b) == 0
            assert empty_b.shape == (0, 64, 64, 3)

            arr = empty_b.numpy()
            assert arr.shape == (0, 64, 64, 3) and arr.dtype == np.float32
            del arr

            try:
                import torch
                if torch.backends.mps.is_available():
                    t_mps = empty_b.mps()
                    assert tuple(t_mps.shape) == (0, 64, 64, 3) and t_mps.device.type == "mps"
                    del t_mps
            except ImportError:
                pass

            try:
                import mlx.core as mx
                m = empty_b.mlx()
                assert tuple(m.shape) == (0, 64, 64, 3)
                del m
            except ImportError:
                pass

            del empty_b
        gc.collect()
        assert metalcv.pool_stats().active_slots == 0

    def test_batch_slicing_preserves_batch_type_metadata_and_exports(self, h264_bpyramid_path: Path):
        torch = pytest.importorskip("torch")
        mx = pytest.importorskip("mlx.core")

        with metalcv.VideoReader(str(h264_bpyramid_path), device="raw") as vr:
            batch = vr.get_batch(
                [0, 5, 10, 15, 20], resize=(64, 64), format="RGB", dtype="float32", layout="NCHW"
            )
            full_np = batch.numpy().copy()
            orig_slot_id = batch._debug_slot_id()

            # Contiguous slices stay zero-copy on the same BufferSlot
            s_tail = batch[1:]
            assert isinstance(s_tail, metalcv.Batch)
            assert s_tail.shape == (4, 3, 64, 64)
            assert s_tail.device == batch.device
            assert s_tail.format == batch.format
            assert s_tail.layout == batch.layout
            assert s_tail.dtype == batch.dtype
            assert s_tail._debug_slot_id() == orig_slot_id
            np.testing.assert_allclose(s_tail.asnumpy(), full_np[1:], atol=1e-6)
            np.testing.assert_allclose(s_tail.mps().cpu().numpy(), full_np[1:], atol=1e-6)
            np.testing.assert_allclose(s_tail.torch("cpu").numpy(), full_np[1:], atol=1e-6)
            np.testing.assert_allclose(np.array(s_tail.mlx()), full_np[1:], atol=1e-6)

            s_head = batch[:2]
            assert isinstance(s_head, metalcv.Batch)
            assert s_head._debug_slot_id() == orig_slot_id
            np.testing.assert_allclose(s_head.numpy(), full_np[:2], atol=1e-6)

            # Strided & reversed slices return contiguous metalcv.Batch supporting MLX/MPS
            s_strided = batch[::2]
            assert isinstance(s_strided, metalcv.Batch)
            assert s_strided.shape == (3, 3, 64, 64)
            np.testing.assert_allclose(s_strided.mps().cpu().numpy(), full_np[::2], atol=1e-6)
            np.testing.assert_allclose(np.array(s_strided.mlx()), full_np[::2], atol=1e-6)

            s_rev = batch[::-1]
            assert isinstance(s_rev, metalcv.Batch)
            assert s_rev.shape == (5, 3, 64, 64)
            np.testing.assert_allclose(s_rev.mps().cpu().numpy(), full_np[::-1], atol=1e-6)
            np.testing.assert_allclose(np.array(s_rev.mlx()), full_np[::-1], atol=1e-6)

            # Empty slice
            s_empty = batch[1:1]
            assert isinstance(s_empty, metalcv.Batch)
            assert s_empty.shape == (0, 3, 64, 64)
            assert tuple(s_empty.mps().shape) == (0, 3, 64, 64)
            assert tuple(s_empty.mlx().shape) == (0, 3, 64, 64)

            # Strict torch() device validation
            f0 = batch[0]
            assert isinstance(f0, metalcv.Frame)
            for bad_dev in ("cuda", "cuda:0", "mps:1", "tpu", "", 123):
                with pytest.raises(ValueError):
                    f0.torch(bad_dev)  # type: ignore[arg-type]
                with pytest.raises(ValueError):
                    batch.torch(bad_dev)  # type: ignore[arg-type]

            assert f0.torch("mps").device.type == "mps"
            assert f0.torch("cpu").device.type == "cpu"

            del f0, s_tail, s_head, s_strided, s_rev, s_empty, batch
        torch.mps.synchronize()
        mx.synchronize()
        gc.collect()
        assert metalcv.pool_stats().active_slots == 0
