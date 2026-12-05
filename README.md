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
  - Format (`RGB`, `BGR`, `RGBA`), dtype (`uint8`, `float16`, `float32`), layout (`HWC`, `NCHW`), and channel normalization `(x - mean) / std` fused in registers.
- **Direct Multi-GOP Streaming (`VideoCapture`) & Minimal-Closure Batch Decoding (`VideoReader.get_batch`)**:
  - Zero-copy `mmap` bitstream access + multi-worker GOP-parallel `VTDecompressionSession` streaming (automatically falling back to `AVAssetReader` for QuickTime `elst` edit-list trims or Dolby Vision Profile 5).
  - Pure native `AVSampleCursor` + `AVSampleBufferGenerator` + persistent `VTDecompressionSession` random access.
  - **ITU-T H.265 Short-Term RPS minimal dependency-closure pruning** (with §8.3.1 POC wraparound validation), intra-GOP cursor resume, and **dual non-reference B-frame skipping** (`AVSampleCursorDependencyInfo` + 1-byte H.264/HEVC NAL header fallback for MP4s without an ISO `sdtp` box).
  - Writes directly into a single contiguous UMA `MTLBuffer` in caller-requested order (supports negative, unsorted, and duplicate indices).
- **Safe Zero-Copy DLPack v1.0 & Dual-Gate Buffer Pool**:
  - Dual-device dispatch: `kDLCPU (1)` exposes `[mtlBuffer contents]`, while `kDLMetal (8)` exposes `(__bridge void*)id<MTLBuffer>` for direct zero-copy import into PyTorch MPS and MLX.
  - Lock-free, zero-GIL DLPack deleters (safe when MLX invokes deleters from Metal completion threads).
  - **Dual-Gate Reclamation** (`use_count == 1`, `dlpack_refcount == 0`, `gpu_in_flight == 0`, and `CFGetRetainCount(mtlBuffer) == 1`) prevents premature buffer reuse while PyTorch MPS async GPU streams or MLX lazy graphs are still executing.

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

All headers under `include/metalcv/` are **100% pure C++17** (no Objective-C syntax), exposing CMake target `metalcv::metalcv`:

```cmake
add_subdirectory(metalcv)
target_link_libraries(my_app PRIVATE metalcv::metalcv)
```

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
- **Reproduce**: `.venv/bin/python benchmarks/bench_all.py` (or `--video /path/to/4k.mp4`)
- **CPU Cores**: `(ru_utime + ru_stime) / wall_time` (lower = more CPU left free for training/inference)

| Workload | Engine | Throughput | Latency | CPU Cores | vs OpenCV | vs PyAV |
|---|---|---:|---:|---:|---:|---:|
| 4K HEVC Seq -> 224x224 FP16 NCHW | **metalcv (numpy)** | **574.1 fps** | **1.74 ms/frame** | **0.15** | **19.91x** | **4.00x** |
| 4K HEVC Seq -> 224x224 FP16 NCHW | **metalcv (mlx)** | **576.1 fps** | **1.74 ms/frame** | **0.17** | **19.98x** | **4.01x** |
| 4K HEVC Seq -> 224x224 FP16 NCHW | **metalcv (torch.mps)** | **575.6 fps** | **1.74 ms/frame** | **0.19** | **19.96x** | **4.01x** |
| 4K HEVC Seq -> 224x224 FP16 NCHW | OpenCV (`cv2`) | 28.8 fps | 34.68 ms/frame | 1.76 | 1.00x | 0.20x |
| 4K HEVC Seq -> 224x224 FP16 NCHW | PyAV (FFmpeg) | 143.5 fps | 6.97 ms/frame | 4.08 | 4.98x | 1.00x |
| 4K HEVC Seq -> 640x640 BGR24 HWC | **metalcv (numpy)** | **576.7 fps** | **1.73 ms/frame** | **0.17** | **6.05x** | **4.02x** |
| 4K HEVC Seq -> 640x640 BGR24 HWC | OpenCV (`cv2`) | 95.3 fps | 10.50 ms/frame | 6.70 | 1.00x | 0.66x |
| 4K HEVC Seq -> 640x640 BGR24 HWC | PyAV (FFmpeg) | 143.3 fps | 6.98 ms/frame | 4.26 | 1.50x | 1.00x |
| 4K HEVC Cross-GOP `get_batch(8)` | **metalcv (mlx)** | **8.0 batches/s** | **125.78 ms/batch** | **0.11** | **32.26x** | **13.13x** |
| 4K HEVC Cross-GOP `get_batch(8)` | **metalcv (torch.mps)** | **7.9 batches/s** | **126.07 ms/batch** | **0.10** | **32.18x** | **13.10x** |
| 4K HEVC Cross-GOP `get_batch(8)` | **metalcv (numpy)** | **7.8 batches/s** | **127.45 ms/batch** | **0.09** | **31.83x** | **12.96x** |
| 4K HEVC Cross-GOP `get_batch(8)` | OpenCV (`cv2` seek) | 0.2 batches/s | 4057.24 ms/batch | 2.90 | 1.00x | 0.41x |
| 4K HEVC Cross-GOP `get_batch(8)` | PyAV (FFmpeg) | 0.6 batches/s | 1651.97 ms/batch | 3.80 | 2.46x | 1.00x |

## Testing

```bash
.venv/bin/pytest
```

## License

MIT License — see [LICENSE](LICENSE).
