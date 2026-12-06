<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BUKOWSKIREAL/metalcv/main/assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/BUKOWSKIREAL/metalcv/main/assets/logo-light.svg" />
    <img alt="metalcv" src="https://raw.githubusercontent.com/BUKOWSKIREAL/metalcv/main/assets/logo-light.svg" width="340" />
  </picture>
</p>

<p align="center">
  <strong>Zero-dependency Apple Silicon zero-copy video decoding and fused Metal preprocessing engine.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/metalcv/"><img src="https://img.shields.io/pypi/v/metalcv.svg" alt="PyPI" /></a>
  <a href="https://github.com/BUKOWSKIREAL/metalcv/actions/workflows/ci.yml"><img src="https://github.com/BUKOWSKIREAL/metalcv/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/BUKOWSKIREAL/metalcv/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Platform-Apple%20Silicon%20(macOS)-black.svg" alt="Platform: Apple Silicon" /></a>
  <a href="https://pypi.org/project/metalcv/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" /></a>
</p>

`metalcv` decodes hardware-accelerated video directly through Apple's native system frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `VideoToolbox`, `Metal`)—with **zero FFmpeg or Homebrew runtime dependencies**—runs fused GPU preprocessing in a single Metal compute pass over unified memory (UMA), and exports true zero-copy tensors via **DLPack v1.0** and the **Python Buffer Protocol** to **NumPy**, **MLX**, **PyTorch MPS**, and **C++ / OpenCV (`cv::Mat`)**.

## Highlights

- **Zero External Runtime Dependencies**: Built strictly against macOS system frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `VideoToolbox`, `Metal`, `Foundation`, `IOSurface`). Precompiled Metal shaders are embedded directly into the library.
- **Native Hardware Codecs**: H.264, HEVC (8-bit SDR & 10-bit HDR P010), AV1 (M3/M4+ hardware, graceful software fallback on M1/M2), and VP9 (unlocked via `VTRegisterSupplementalVideoDecoderIfAvailable`).
- **Fused Single-Pass Metal Compute Preprocessing**:
  - Compile-time **Metal Function Constants** specialization (zero runtime branches for SDR/HDR/layout/format/AA) + lock-free 512-slot completion ticket ring.
  - `CVImageBufferGetCleanRect` clean-aperture sampling and zero-copy `preferredTransform` auto-rotation (0° / 90° / 180° / 270°, matching OpenCV / iPhone portrait orientation via compile-time Metal Function Constant).
  - Adaptive **4×4 hardware-bilinear antialiasing** (64-texel area filter) when downscaling by `> 2×` (`AUTO_ANTIALIAS`), matching `cv2.INTER_AREA` / `torchvision(..., antialias=True)`.
  - Full 8-bit SDR & 10-bit HDR P010 (`x420`) pipeline with BT.601 / BT.709 / BT.2020 matrices and fused **HLG / PQ HDR → linear → tone mapping → BT.2020→BT.709 gamut mapping → sRGB OETF** (plus `BT2020_HDR` passthrough).
  - Format (`RGB`, `BGR`, `RGBA`), dtype (`uint8`, `float16`, `float32`), layout (`HWC`, `NCHW`), and channel normalization `(x - mean) / std` (defined in RGB channel order for `float16`/`float32`, with BGR swizzle applied afterward) fused in registers.
- **Direct Multi-GOP Streaming (`VideoCapture`) & Minimal-Closure Batch Decoding (`VideoReader.get_batch`)**:
  - Zero-copy `mmap` bitstream access + multi-worker GOP-parallel `VTDecompressionSession` streaming (automatically falling back to `AVAssetReader` for QuickTime `elst` edit-list trims or Dolby Vision Profile 5).
  - Pure native `AVSampleCursor` + `AVSampleBufferGenerator` + persistent `VTDecompressionSession` random access with **edit-list-aware visible frame mapping** (`track.segments`) and **true VFR presentation timestamps** (`get_frame_timestamp`, `CAP_PROP_POS_MSEC` get/set).
  - **ITU-T H.265 Short-Term RPS minimal dependency-closure pruning** (with §8.3.1 POC wraparound validation), intra-GOP cursor resume, and **dual non-reference B-frame skipping** (`AVSampleCursorDependencyInfo` + 1-byte H.264/HEVC NAL header fallback for MP4s without an ISO `sdtp` box).
  - Writes directly into a single contiguous UMA `MTLBuffer` in caller-requested order (supports negative, unsorted, and duplicate indices).
- **Safe Zero-Copy DLPack v1.0 & Dual-Gate Buffer Pool**:
  - Dual-device dispatch: `kDLCPU (1)` exposes `[mtlBuffer contents]`, while `kDLMetal (8)` exposes `(__bridge void*)id<MTLBuffer>` for direct zero-copy import into PyTorch MPS and MLX.
  - Lock-free, zero-GIL DLPack deleters (safe when MLX invokes deleters from Metal completion threads).
  - **Dual-Gate Reclamation** (`use_count == 1`, `dlpack_refcount == 0`, `gpu_in_flight == 0`, and `CFGetRetainCount(mtlBuffer) == 1`) with an eager configurable idle byte budget (`pool_set_soft_max_idle_bytes`, default 64 MiB) prevents premature buffer reuse while shedding excess idle buffers upon slot release.

## Installation

Requires macOS on Apple Silicon (M1/M2/M3/M4), Xcode Command Line Tools (`clang++`, `xcrun metal`, `xcrun metallib`), CMake >= 3.20, and Python >= 3.10.

Install the prebuilt wheel from PyPI (macOS 14+ on Apple Silicon, Python 3.10–3.13):

```
pip install metalcv
```

Or build from GitHub:

```bash
pip install git+https://github.com/BUKOWSKIREAL/metalcv.git
```

Or install locally in editable mode for development:

```bash
git clone https://github.com/BUKOWSKIREAL/metalcv.git
cd metalcv
uv pip install --no-build-isolation -e .
```

## Quickstart

### Sequential Decoding (`cv2.VideoCapture`-compatible)

```python
import metalcv

with metalcv.VideoCapture(
    "video.mp4",
    resize=(224, 224),
    format="RGB",
    dtype="float16",
    layout="NCHW",
    normalize="imagenet",
) as cap:
    print(cap.info)
    for frame in cap:
        # Zero-copy exports from unified memory:
        mlx_arr = frame.mlx()       # mlx.core.array on GPU (kDLMetal)
        mps_ten = frame.mps()       # torch.Tensor on MPS (kDLMetal)
        np_arr  = frame.numpy()     # np.ndarray on CPU (kDLCPU)
```

Or request framework tensors directly via `device`:

```python
cap = metalcv.VideoCapture("video.mp4", resize=(640, 640), format="BGR", device="numpy")
ret, bgr_frame = cap.read()
```

Supported `device` values: `"auto"` (returns `Frame`/`Batch` defaulting to `kDLMetal`), `"metal"`, `"cpu"`, `"numpy"`, `"mlx"`, `"mps"` / `"torch"`, `"torch_cpu"`.

### Random-Access Batch Decoding (`decord.VideoReader`-compatible)

```python
import mlx.core as mx
import torch
import metalcv

vr = metalcv.VideoReader("video.mp4", resize=(224, 224), dtype="float16", layout="NCHW")
batch = vr.get_batch([0, 15, 30, -1])  # single contiguous UMA buffer

x_mlx = mx.from_dlpack(batch)          # zero-copy MLX GPU array
x_mps = torch.from_dlpack(batch)       # zero-copy PyTorch MPS tensor
x_np  = batch.asnumpy()                # zero-copy NumPy array
```

Drop-in `decord` shim:

```python
from metalcv import decord

vr = decord.VideoReader("video.mp4", ctx=decord.cpu(0))
frames = vr.get_batch([0, 8, 16, 24]).asnumpy()
```

### Codec Probing

```python
import metalcv

print(metalcv.probe_codecs())  # {'h264': True, 'hevc': True, 'av1': True, 'vp9': True}
```

## Pure C++17 & Zero-Copy OpenCV (`cv::Mat`) API

All headers under `include/metalcv/` are **100% pure C++17** (no Objective-C syntax), exposing CMake target `metalcv::metalcv` (both via `add_subdirectory` and `cmake --install` + `find_package`):

```cmake
# Option A: subproject
add_subdirectory(metalcv)
target_link_libraries(my_app PRIVATE metalcv::metalcv)

# Option B: installed CMake package
find_package(metalcv CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE metalcv::metalcv)
```

> **Notes & Guarantees:**
> - **Metadata & Thread Safety**: `VideoInfo` exposes `is_10bit`, `is_hdr`, and `is_hdr_10bit` (`is_10bit && is_hdr`). Metadata/error getters return consistent snapshots and decode/seek/close calls on a single `VideoCapture`/`VideoReader` instance are thread-safe.
> - **Normalization & Chroma**: `mean`/`std` (and `"imagenet"`/`"clip"` presets) are always specified in RGB order (`float16`/`float32` only; BGR swizzle happens after normalization). Video decoding targets 4:2:0 YCbCr (NV12 / P010) and BGRA/RGBA inputs; 4:2:2 and 4:4:4 chroma subsampling are not currently targeted.

```cpp
#include <metalcv/metalcv.hpp>
#include <metalcv/opencv_adapter.hpp>  // optional zero-copy cv::Mat adapter

int main() {
    metalcv::PreprocessConfig cfg;
    cfg.width = 640;
    cfg.height = 640;
    cfg.format = metalcv::PixelFormat::BGR;

    metalcv::VideoCapture cap("video.mp4", cfg);
    metalcv::Frame frame;
    while (cap.read(frame)) {
        cv::Mat mat = metalcv::to_cv_mat(frame);  // zero-copy, refcounted BufferSlot lifetime
    }
}
```

## Benchmarks (Apple M4 Pro)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BUKOWSKIREAL/metalcv/main/assets/benchmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/BUKOWSKIREAL/metalcv/main/assets/benchmark-light.svg" />
    <img alt="metalcv Apple M4 Pro Benchmarks" src="https://raw.githubusercontent.com/BUKOWSKIREAL/metalcv/main/assets/benchmark-light.svg" width="760" />
  </picture>
</p>

- **Hardware**: Apple M4 Pro (12 cores, 24 GB UMA, macOS)
- **Video**: 4K `3840x2160` 8-bit BT.709 HEVC (`hvc1`, 240 frames / 8s @ 30 fps, **41.8 Mbps**, `GOP=60`, `bframes=3`, high-texture moving scene)
- **Fairness**: Every comparison group matches both reader lifecycle (cold open+batch vs warm reused reader) and output device (`numpy` vs `numpy`, `mlx` vs `mlx`, `torch.mps` vs `torch.mps`).
- **Reproduce**: `.venv/bin/python benchmarks/bench_all.py` (or `--video /path/to/4k.mp4`)
- **CPU Cores**: `(ru_utime + ru_stime) / wall_time` (lower = more CPU left free for training/inference)

| Workload | Engine | Throughput | Latency | CPU Cores | vs OpenCV | vs PyAV |
|---|---|---:|---:|---:|---:|---:|
| 4K HEVC Seq -> 224x224 FP16 NCHW (numpy) | **metalcv (numpy)** | **577.5 fps** | **1.73 ms/frame** | **0.20** | **21.23x** | **4.05x** |
| 4K HEVC Seq -> 224x224 FP16 NCHW (numpy) | OpenCV (numpy) | 27.2 fps | 36.76 ms/frame | 1.73 | 1.00x | 0.19x |
| 4K HEVC Seq -> 224x224 FP16 NCHW (numpy) | PyAV (numpy) | 142.7 fps | 7.01 ms/frame | 4.10 | 5.24x | 1.00x |
| 4K HEVC Seq -> 224x224 FP16 NCHW (mlx) | **metalcv (mlx)** | **573.2 fps** | **1.74 ms/frame** | **0.17** | **21.04x** | **4.03x** |
| 4K HEVC Seq -> 224x224 FP16 NCHW (mlx) | OpenCV (mlx) | 27.2 fps | 36.70 ms/frame | 1.73 | 1.00x | 0.19x |
| 4K HEVC Seq -> 224x224 FP16 NCHW (mlx) | PyAV (mlx) | 142.1 fps | 7.04 ms/frame | 4.05 | 5.22x | 1.00x |
| 4K HEVC Seq -> 224x224 FP16 NCHW (torch.mps) | **metalcv (torch.mps)** | **571.1 fps** | **1.75 ms/frame** | **0.19** | **21.24x** | **4.08x** |
| 4K HEVC Seq -> 224x224 FP16 NCHW (torch.mps) | OpenCV (torch.mps) | 26.9 fps | 37.18 ms/frame | 1.71 | 1.00x | 0.19x |
| 4K HEVC Seq -> 224x224 FP16 NCHW (torch.mps) | PyAV (torch.mps) | 140.1 fps | 7.14 ms/frame | 4.02 | 5.21x | 1.00x |
| 4K HEVC Seq -> 640x640 BGR24 HWC (numpy) | **metalcv (numpy)** | **572.1 fps** | **1.75 ms/frame** | **0.17** | **6.01x** | **3.99x** |
| 4K HEVC Seq -> 640x640 BGR24 HWC (numpy) | OpenCV (numpy) | 95.1 fps | 10.51 ms/frame | 6.70 | 1.00x | 0.66x |
| 4K HEVC Seq -> 640x640 BGR24 HWC (numpy) | PyAV (numpy) | 143.4 fps | 6.97 ms/frame | 4.26 | 1.51x | 1.00x |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (numpy) | **metalcv (numpy)** | **6.3 batches/s** | **158.39 ms/batch** | **0.11** | **25.71x** | **10.43x** |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (numpy) | OpenCV (numpy) | 0.2 batches/s | 4072.92 ms/batch | 2.89 | 1.00x | 0.41x |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (numpy) | PyAV (numpy) | 0.6 batches/s | 1652.17 ms/batch | 3.80 | 2.47x | 1.00x |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (mlx) | **metalcv (mlx)** | **5.8 batches/s** | **171.48 ms/batch** | **0.12** | **23.89x** | **9.59x** |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (mlx) | OpenCV (mlx) | 0.2 batches/s | 4096.74 ms/batch | 2.90 | 1.00x | 0.40x |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (mlx) | PyAV (mlx) | 0.6 batches/s | 1645.09 ms/batch | 3.81 | 2.49x | 1.00x |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (torch.mps) | **metalcv (torch.mps)** | **6.1 batches/s** | **162.79 ms/batch** | **0.11** | **24.99x** | **10.11x** |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (torch.mps) | OpenCV (torch.mps) | 0.2 batches/s | 4067.86 ms/batch | 2.89 | 1.00x | 0.40x |
| 4K HEVC `get_batch(8)` Cold: Open+Batch (torch.mps) | PyAV (torch.mps) | 0.6 batches/s | 1646.18 ms/batch | 3.78 | 2.47x | 1.00x |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (numpy) | **metalcv (numpy)** | **7.7 batches/s** | **130.45 ms/batch** | **0.11** | **29.37x** | **12.49x** |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (numpy) | OpenCV (numpy) | 0.3 batches/s | 3831.86 ms/batch | 2.92 | 1.00x | 0.43x |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (numpy) | PyAV (numpy) | 0.6 batches/s | 1629.69 ms/batch | 3.80 | 2.35x | 1.00x |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (mlx) | **metalcv (mlx)** | **7.9 batches/s** | **127.13 ms/batch** | **0.11** | **30.12x** | **12.78x** |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (mlx) | OpenCV (mlx) | 0.3 batches/s | 3829.28 ms/batch | 2.92 | 1.00x | 0.42x |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (mlx) | PyAV (mlx) | 0.6 batches/s | 1625.07 ms/batch | 3.81 | 2.36x | 1.00x |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (torch.mps) | **metalcv (torch.mps)** | **7.6 batches/s** | **130.75 ms/batch** | **0.09** | **29.33x** | **12.44x** |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (torch.mps) | OpenCV (torch.mps) | 0.3 batches/s | 3835.07 ms/batch | 2.93 | 1.00x | 0.42x |
| 4K HEVC `get_batch(8)` Warm: Reused Reader (torch.mps) | PyAV (torch.mps) | 0.6 batches/s | 1626.60 ms/batch | 3.81 | 2.36x | 1.00x |

## Testing

```bash
.venv/bin/pytest
```

## License

MIT License — see [LICENSE](LICENSE).
