#!/usr/bin/env python3
"""Reproducible Apple Silicon benchmark comparing metalcv vs OpenCV vs PyAV.

Default clip (generated once and cached under `<tempdir>/metalcv_bench_videos_v1`):
  - Realistic high-texture 4K (3840x2160) 8-bit BT.709 HEVC (~40 Mbps, 240 frames / 8s,
    GOP=60, bframes=3, complex moving texture + film grain noise).
  - Pass `--video /path/to/your_4k.mp4` to benchmark any custom clip.

Fairness invariants:
  - Every comparison group matches BOTH reader lifecycle AND output device:
      * Sequential workloads: every engine opens, decodes all frames, and closes inside the timer.
      * Random-access get_batch(8) is reported separately for:
          - Cold (open + first batch + close): measures end-to-end startup + indexing + decode.
          - Warm (reused open reader): measures steady-state batch decoding throughput/latency.
      * Output device is unified per group (NumPy vs NumPy, MLX vs -> MLX, PyTorch MPS vs -> MPS).

Usage:
  .venv/bin/python benchmarks/bench_all.py [--video PATH] [--repeats 3]
"""

from __future__ import annotations

import argparse
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import av
import cv2
import numpy as np

import metalcv

try:
    import mlx.core as mx
except ImportError:
    mx = None

try:
    import torch
except ImportError:
    torch = None

BENCH_CACHE_DIR = Path(tempfile.gettempdir()) / "metalcv_bench_videos_v1"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MEAN_NP = np.array(MEAN, dtype=np.float32)[:, None, None]
STD_NP = np.array(STD, dtype=np.float32)[:, None, None]


@dataclass
class BenchResult:
    workload: str
    engine: str
    median_sec: float
    cpu_cores: float
    frames: int
    is_batch: bool = False

    @property
    def fps(self) -> float:
        return self.frames / self.median_sec if self.median_sec > 0 else 0.0

    @property
    def ms_per_unit(self) -> float:
        if self.is_batch:
            return self.median_sec * 1000.0
        return (self.median_sec / max(1, self.frames)) * 1000.0


def generate_realistic_4k_hevc(cache_dir: Path = BENCH_CACHE_DIR) -> Path:
    """Generate a realistic ~40 Mbps high-texture 4K HEVC clip (240 frames, GOP=60, bframes=3)."""
    out = cache_dir / "bench_4k_hevc_complex_40mbps.mp4"
    if out.exists() and out.stat().st_size > 10_000_000:
        return out

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to generate the default 4K HEVC benchmark clip")

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    if tmp.exists():
        tmp.unlink()

    lavfi_src = (
        "testsrc2=size=3840x2160:rate=30:duration=8,"
        "noise=alls=16:allf=t+u,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    )

    vt_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        lavfi_src,
        "-c:v",
        "hevc_videotoolbox",
        "-b:v",
        "40M",
        "-g",
        "60",
        "-bf",
        "3",
        "-allow_sw",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-tag:v",
        "hvc1",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    res = subprocess.run(vt_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        x265_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            lavfi_src,
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-b:v",
            "40M",
            "-pix_fmt",
            "yuv420p",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "keyint=60:min-keyint=60:scenecut=0:bframes=3:b-adapt=0:b-pyramid=1:log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        res2 = subprocess.run(x265_cmd, capture_output=True, text=True)
        if res2.returncode != 0:
            if tmp.exists():
                tmp.unlink()
            raise RuntimeError(
                f"Failed to generate benchmark clip.\nVT stderr:\n{res.stderr}\nx265 stderr:\n{res2.stderr}"
            )

    os.replace(tmp, out)
    return out


def _hw_summary() -> str:
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        cores = subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip()
        mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024**3)
        return f"{cpu} ({cores} cores, {mem_gb} GB UMA, macOS {platform.mac_ver()[0]})"
    except Exception:
        return platform.platform()


def _bench(fn: Callable[[], int], *, warmup: int = 1, repeats: int = 3) -> tuple[float, float, int]:
    """Run warmup + repeats, returning (median_wall_sec, matching_cpu_cores, frame_count)."""
    frames = 0
    for _ in range(warmup):
        frames = fn()

    samples: list[tuple[float, float]] = []
    for _ in range(repeats):
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        frames = fn()
        wall = time.perf_counter() - t0
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        cpu_sec = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        cpu_cores = cpu_sec / wall if wall > 0 else 0.0
        samples.append((wall, cpu_cores))

    samples.sort(key=lambda s: s[0])
    med_wall, med_cores = samples[len(samples) // 2]
    return med_wall, med_cores, frames


def _finalize_device_array(arr: np.ndarray, device: str) -> None:
    """Transfer a NumPy array to the target device so baselines match metalcv's output device."""
    if device == "numpy":
        _ = arr.shape
    elif device == "mlx" and mx is not None:
        m = mx.array(arr)
        mx.eval(m)
    elif device == "mps" and torch is not None:
        t = torch.from_numpy(arr).to("mps")
        _ = t.shape


def _sync_device(device: str) -> None:
    if device == "mlx" and mx is not None:
        mx.synchronize()
    elif device == "mps" and torch is not None:
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Workload 1: 4K HEVC Sequential -> 224x224 FP16 NCHW (ImageNet normalized)
# ---------------------------------------------------------------------------

def seq_224_metalcv(video_path: str, device: str) -> int:
    n = 0
    with metalcv.VideoCapture(
        video_path,
        resize=(224, 224),
        format="RGB",
        dtype="float16",
        layout="NCHW",
        mean=MEAN,
        std=STD,
        device=device,
    ) as cap:
        for frame in cap:
            if device == "mlx" and mx is not None:
                mx.eval(frame)
            elif device == "mps" and torch is not None:
                _ = frame.shape
            n += 1
    _sync_device(device)
    return n


def seq_224_cv2(video_path: str, device: str) -> int:
    cap = cv2.VideoCapture(video_path)
    n = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        resized = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        f32 = rgb.astype(np.float32) * (1.0 / 255.0)
        nchw = np.transpose(f32, (2, 0, 1))
        out = ((nchw - MEAN_NP) / STD_NP).astype(np.float16)
        _finalize_device_array(out, device)
        n += 1
    cap.release()
    _sync_device(device)
    return n


def seq_224_pyav(video_path: str, device: str) -> int:
    n = 0
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            rgb = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
            f32 = rgb.astype(np.float32) * (1.0 / 255.0)
            nchw = np.transpose(f32, (2, 0, 1))
            out = ((nchw - MEAN_NP) / STD_NP).astype(np.float16)
            _finalize_device_array(out, device)
            n += 1
    _sync_device(device)
    return n


# ---------------------------------------------------------------------------
# Workload 2: 4K HEVC Sequential -> 640x640 BGR24 HWC (YOLO / Detection)
# ---------------------------------------------------------------------------

def seq_640_metalcv(video_path: str) -> int:
    n = 0
    with metalcv.VideoCapture(
        video_path,
        resize=(640, 640),
        format="BGR",
        dtype="uint8",
        layout="HWC",
        device="numpy",
    ) as cap:
        for frame in cap:
            _ = frame.shape
            n += 1
    return n


def seq_640_cv2(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    n = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        out = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
        _ = out.shape
        n += 1
    cap.release()
    return n


def seq_640_pyav(video_path: str) -> int:
    n = 0
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            out = frame.reformat(width=640, height=640, format="bgr24").to_ndarray()
            _ = out.shape
            n += 1
    return n


# ---------------------------------------------------------------------------
# Workload 3: 4K HEVC Cross-GOP get_batch(8) -> 224x224 FP16 NCHW
#   - Cold: open file + decode first batch + close (end-to-end)
#   - Warm: reused open reader + decode batch (steady-state)
#   - Matched output device per group (numpy / mlx / mps)
# ---------------------------------------------------------------------------

def _batch8_metalcv_on_reader(vr: metalcv.VideoReader, indices: list[int], device: str) -> int:
    out = vr.get_batch(
        indices,
        resize=(224, 224),
        format="RGB",
        dtype="float16",
        layout="NCHW",
        mean=MEAN,
        std=STD,
        device=device,
    )
    if device == "mlx" and mx is not None:
        mx.eval(out)
        mx.synchronize()
    elif device == "mps" and torch is not None:
        torch.mps.synchronize()
    else:
        _ = out.shape
    return len(indices)


def batch8_metalcv_cold(video_path: str, indices: list[int], device: str) -> int:
    with metalcv.VideoReader(video_path) as vr:
        return _batch8_metalcv_on_reader(vr, indices, device)


def _batch8_cv2_on_cap(cap: cv2.VideoCapture, indices: list[int], device: str) -> int:
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"cv2 seek failed at frame {idx}")
        resized = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        f32 = rgb.astype(np.float32) * (1.0 / 255.0)
        nchw = np.transpose(f32, (2, 0, 1))
        frames.append(((nchw - MEAN_NP) / STD_NP).astype(np.float16))
    batch = np.stack(frames, axis=0)
    _finalize_device_array(batch, device)
    _sync_device(device)
    return len(indices)


def batch8_cv2_cold(video_path: str, indices: list[int], device: str) -> int:
    cap = cv2.VideoCapture(video_path)
    try:
        return _batch8_cv2_on_cap(cap, indices, device)
    finally:
        cap.release()


def _batch8_pyav_on_container(container: av.container.InputContainer, indices: list[int], device: str) -> int:
    stream = container.streams.video[0]
    target_set = set(indices)
    max_idx = max(indices)
    decoded: dict[int, np.ndarray] = {}
    container.seek(0)
    for idx, frame in enumerate(container.decode(stream)):
        if idx in target_set:
            rgb = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
            f32 = rgb.astype(np.float32) * (1.0 / 255.0)
            nchw = np.transpose(f32, (2, 0, 1))
            decoded[idx] = ((nchw - MEAN_NP) / STD_NP).astype(np.float16)
            if len(decoded) == len(target_set):
                break
        if idx >= max_idx:
            break
    if len(decoded) != len(target_set):
        raise RuntimeError(f"PyAV decoded only {len(decoded)}/{len(target_set)} requested frames")
    batch = np.stack([decoded[i] for i in indices], axis=0)
    _finalize_device_array(batch, device)
    _sync_device(device)
    return len(indices)


def batch8_pyav_cold(video_path: str, indices: list[int], device: str) -> int:
    with av.open(video_path) as container:
        container.streams.video[0].thread_type = "AUTO"
        return _batch8_pyav_on_container(container, indices, device)


def print_markdown_table(results: List[BenchResult]) -> None:
    by_workload: dict[str, list[BenchResult]] = {}
    for r in results:
        by_workload.setdefault(r.workload, []).append(r)

    print("\n| Workload | Engine | Throughput | Latency | CPU Cores | vs OpenCV | vs PyAV |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for workload, rows in by_workload.items():
        cv2_row = next((r for r in rows if "OpenCV" in r.engine), None)
        pyav_row = next((r for r in rows if "PyAV" in r.engine), None)
        for r in rows:
            unit_lbl = "ms/batch" if r.is_batch else "ms/frame"
            tput_lbl = f"{r.fps:,.1f} fps" if not r.is_batch else f"{1.0 / r.median_sec:,.1f} batches/s"
            lat_lbl = f"{r.ms_per_unit:.2f} {unit_lbl}"
            cpu_lbl = f"{r.cpu_cores:.2f}"
            sp_cv2 = f"{cv2_row.median_sec / r.median_sec:.2f}x" if cv2_row else "-"
            sp_pyav = f"{pyav_row.median_sec / r.median_sec:.2f}x" if pyav_row else "-"
            print(f"| {workload} | {r.engine} | {tput_lbl} | {lat_lbl} | {cpu_lbl} | {sp_cv2} | {sp_pyav} |")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark metalcv vs OpenCV vs PyAV on Apple Silicon.")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to 4K HEVC video (default: generated high-texture ~40 Mbps 4K HEVC clip).",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per benchmark (median reported).")
    args = parser.parse_args()

    video_path = Path(args.video) if args.video else generate_realistic_4k_hevc()
    video_str = str(video_path)

    with metalcv.VideoReader(video_str) as vr:
        info = vr.info
        total_frames = len(vr)

    size_bytes = video_path.stat().st_size
    bitrate_mbps = (size_bytes * 8.0 / info.duration_sec / 1e6) if info.duration_sec > 0 else 0.0

    print("## metalcv Apple Silicon Benchmark")
    print(f"- **Hardware**: {_hw_summary()}")
    print(
        f"- **Video**: `{video_path.name}` ({info.width}x{info.height}, {info.codec}, "
        f"{total_frames} frames, {info.fps:.1f} fps, {bitrate_mbps:.1f} Mbps, GOP=60, bframes=3)"
    )
    print(f"- **Codecs HW**: {metalcv.probe_codecs()}")
    print("- **CPU Cores**: `(ru_utime + ru_stime) / wall_time` (lower = more CPU left free for training/inference)")
    print("- **Fairness**: Every comparison group uses the exact same reader lifecycle (cold vs warm) and output device.")

    results: List[BenchResult] = []
    devices: list[tuple[str, str]] = [("numpy", "numpy")]
    if mx is not None:
        devices.append(("mlx", "mlx"))
    if torch is not None and torch.backends.mps.is_available():
        devices.append(("mps", "torch.mps"))

    # 1. Sequential 4K -> 224x224 FP16 NCHW (unified output device per group)
    for dev, dev_lbl in devices:
        w = f"4K HEVC Seq -> 224x224 FP16 NCHW ({dev_lbl})"
        t, c, n = _bench(lambda d=dev: seq_224_metalcv(video_str, d), warmup=1, repeats=args.repeats)
        results.append(BenchResult(w, f"metalcv ({dev_lbl})", t, c, n))

        t, c, n = _bench(lambda d=dev: seq_224_cv2(video_str, d), warmup=1, repeats=args.repeats)
        results.append(BenchResult(w, f"OpenCV ({dev_lbl})", t, c, n))

        t, c, n = _bench(lambda d=dev: seq_224_pyav(video_str, d), warmup=1, repeats=args.repeats)
        results.append(BenchResult(w, f"PyAV ({dev_lbl})", t, c, n))

    # 2. Sequential 4K -> 640x640 BGR24 HWC (NumPy)
    w2 = "4K HEVC Seq -> 640x640 BGR24 HWC (numpy)"
    t, c, n = _bench(lambda: seq_640_metalcv(video_str), warmup=1, repeats=args.repeats)
    results.append(BenchResult(w2, "metalcv (numpy)", t, c, n))

    t, c, n = _bench(lambda: seq_640_cv2(video_str), warmup=1, repeats=args.repeats)
    results.append(BenchResult(w2, "OpenCV (numpy)", t, c, n))

    t, c, n = _bench(lambda: seq_640_pyav(video_str), warmup=1, repeats=args.repeats)
    results.append(BenchResult(w2, "PyAV (numpy)", t, c, n))

    # 3A. Cross-GOP get_batch(8) — COLD (open + first batch + close, unified output device)
    batch_indices = [int(i * (total_frames - 1) / 7) for i in range(8)]
    for dev, dev_lbl in devices:
        w = f"4K HEVC get_batch(8) Cold: Open+Batch ({dev_lbl})"
        t, c, n = _bench(
            lambda d=dev: batch8_metalcv_cold(video_str, batch_indices, d),
            warmup=1,
            repeats=max(5, args.repeats),
        )
        results.append(BenchResult(w, f"metalcv ({dev_lbl})", t, c, n, is_batch=True))

        t, c, n = _bench(
            lambda d=dev: batch8_cv2_cold(video_str, batch_indices, d),
            warmup=1,
            repeats=args.repeats,
        )
        results.append(BenchResult(w, f"OpenCV ({dev_lbl})", t, c, n, is_batch=True))

        t, c, n = _bench(
            lambda d=dev: batch8_pyav_cold(video_str, batch_indices, d),
            warmup=1,
            repeats=args.repeats,
        )
        results.append(BenchResult(w, f"PyAV ({dev_lbl})", t, c, n, is_batch=True))

    # 3B. Cross-GOP get_batch(8) — WARM (reused open reader, unified output device)
    for dev, dev_lbl in devices:
        w = f"4K HEVC get_batch(8) Warm: Reused Reader ({dev_lbl})"
        with metalcv.VideoReader(video_str) as vr:
            t, c, n = _bench(
                lambda d=dev: _batch8_metalcv_on_reader(vr, batch_indices, d),
                warmup=2,
                repeats=max(5, args.repeats),
            )
            results.append(BenchResult(w, f"metalcv ({dev_lbl})", t, c, n, is_batch=True))

        cap = cv2.VideoCapture(video_str)
        try:
            t, c, n = _bench(
                lambda d=dev: _batch8_cv2_on_cap(cap, batch_indices, d),
                warmup=1,
                repeats=args.repeats,
            )
            results.append(BenchResult(w, f"OpenCV ({dev_lbl})", t, c, n, is_batch=True))
        finally:
            cap.release()

        with av.open(video_str) as container:
            container.streams.video[0].thread_type = "AUTO"
            t, c, n = _bench(
                lambda d=dev: _batch8_pyav_on_container(container, batch_indices, d),
                warmup=1,
                repeats=args.repeats,
            )
            results.append(BenchResult(w, f"PyAV ({dev_lbl})", t, c, n, is_batch=True))

    print_markdown_table(results)


if __name__ == "__main__":
    main()
