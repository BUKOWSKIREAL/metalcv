"""metalcv: Zero-dependency Apple Silicon zero-copy video decoding & fused Metal preprocessing."""

from __future__ import annotations

import math
import numbers
import operator
import os
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from ._metalcv import (
    CodecSupport,
    ColorSpace,
    Device,
    DType,
    Layout,
    MetalTensor,
    NormalizeParams,
    PixelFormat,
    PoolStats,
    PreprocessConfig,
    RandomAccessDecoder,
    ResizeMode,
    StreamDecoder,
    VideoInfo,
    pool_max_buffer_bytes,
    pool_set_soft_max_idle_bytes,
    pool_set_soft_max_slots,
    pool_soft_max_idle_bytes,
    pool_soft_max_slots,
    pool_stats,
    pool_trim,
    probe_codecs as _probe_codecs_raw,
)

__version__ = "0.1.1"

trim_pool = pool_trim


class CodecSupportDict(dict):
    """Codec support mapping supporting both dict keys (support['h264']) and attributes (support.h264)."""

    def __getattr__(self, name: str) -> bool:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def probe_codecs() -> CodecSupportDict:
    """Probe native Apple Silicon VideoToolbox hardware decode support."""
    raw = _probe_codecs_raw()
    if isinstance(raw, dict):
        return CodecSupportDict({str(k): bool(v) for k, v in raw.items()})
    return CodecSupportDict(
        h264=bool(raw.h264),
        hevc=bool(raw.hevc),
        av1=bool(raw.av1),
        vp9=bool(raw.vp9),
    )

# OpenCV-compatible VideoCapture property IDs
CAP_PROP_POS_MSEC = 0
CAP_PROP_POS_FRAMES = 1
CAP_PROP_FRAME_WIDTH = 3
CAP_PROP_FRAME_HEIGHT = 4
CAP_PROP_FPS = 5
CAP_PROP_FRAME_COUNT = 7
CAP_PROP_ORIENTATION_META = 48
CAP_PROP_ORIENTATION_AUTO = 49

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_MAX_OUTPUT_DIMENSION = 32768


def _coerce_index(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("Frame index must be an integer, not bool")
    if type(value) is int:
        return value
    return operator.index(value)


def _coerce_indices(indices: Iterable[Any]) -> list[int]:
    if isinstance(indices, (str, bytes, bytearray)):
        raise TypeError(
            f"Frame indices must be an iterable of integers, not {type(indices).__name__}"
        )
    if type(indices) is list and all(type(i) is int for i in indices):
        return indices
    return [_coerce_index(i) for i in indices]


def _coerce_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    dim = operator.index(value)
    if dim < 0 or dim > _MAX_OUTPUT_DIMENSION:
        raise ValueError(f"{name} must be in [0, {_MAX_OUTPUT_DIMENSION}], got {dim}")
    return dim


def _coerce_format(value: str | PixelFormat) -> PixelFormat:
    if isinstance(value, PixelFormat):
        return value
    key = str(value).strip().lower()
    mapping = {
        "rgb": PixelFormat.RGB,
        "rgb24": PixelFormat.RGB,
        "bgr": PixelFormat.BGR,
        "bgr24": PixelFormat.BGR,
        "rgba": PixelFormat.RGBA,
        "rgba32": PixelFormat.RGBA,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported pixel format {value!r}; expected one of RGB, BGR, RGBA")
    return mapping[key]


def _coerce_dtype(value: Any) -> DType:
    if isinstance(value, DType):
        return value
    key = getattr(value, "__name__", None) or str(value)
    key = key.strip().lower().removeprefix("numpy.").removeprefix("torch.").removeprefix("mlx.core.")
    mapping = {
        "uint8": DType.UINT8,
        "u8": DType.UINT8,
        "byte": DType.UINT8,
        "float16": DType.FLOAT16,
        "fp16": DType.FLOAT16,
        "f16": DType.FLOAT16,
        "half": DType.FLOAT16,
        "float32": DType.FLOAT32,
        "fp32": DType.FLOAT32,
        "f32": DType.FLOAT32,
        "float": DType.FLOAT32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {value!r}; expected uint8, float16, or float32")
    return mapping[key]


def _coerce_layout(value: str | Layout) -> Layout:
    if isinstance(value, Layout):
        return value
    key = str(value).strip().lower()
    mapping = {
        "hwc": Layout.HWC,
        "nhwc": Layout.HWC,
        "bhwc": Layout.HWC,
        "nchw": Layout.NCHW,
        "chw": Layout.NCHW,
        "bchw": Layout.NCHW,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported layout {value!r}; expected HWC or NCHW")
    return mapping[key]


def _coerce_color_space(value: str | ColorSpace) -> ColorSpace:
    if isinstance(value, ColorSpace):
        return value
    key = str(value).strip().lower()
    mapping = {
        "srgb": ColorSpace.SRGB,
        "bt709": ColorSpace.SRGB,
        "sdr": ColorSpace.SRGB,
        "bt2020_hdr": ColorSpace.BT2020_HDR,
        "bt2020": ColorSpace.BT2020_HDR,
        "hdr": ColorSpace.BT2020_HDR,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported color_space {value!r}; expected SRGB or BT2020_HDR")
    return mapping[key]


def _coerce_resize_mode(value: str | ResizeMode) -> ResizeMode:
    if isinstance(value, ResizeMode):
        return value
    key = str(value).strip().lower()
    mapping = {
        "auto": ResizeMode.AUTO_ANTIALIAS,
        "auto_antialias": ResizeMode.AUTO_ANTIALIAS,
        "antialias": ResizeMode.AUTO_ANTIALIAS,
        "area": ResizeMode.AUTO_ANTIALIAS,
        "bilinear": ResizeMode.BILINEAR,
        "linear": ResizeMode.BILINEAR,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported resize_mode {value!r}; expected AUTO_ANTIALIAS or BILINEAR"
        )
    return mapping[key]


def _validate_triple(
    values: Sequence[float], name: str, *, positive: bool = False
) -> list[float]:
    seq = [float(v) for v in values]
    if len(seq) != 3:
        raise ValueError(f"{name} must contain exactly 3 floats, got {len(seq)}")
    if not all(math.isfinite(v) for v in seq):
        raise ValueError(f"{name} elements must be finite, got {seq}")
    if positive and any(v <= 0.0 for v in seq):
        raise ValueError(f"{name} elements must be strictly positive, got {seq}")
    return seq


def _coerce_normalize(
    normalize: Any,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> NormalizeParams:
    params = NormalizeParams()
    if isinstance(normalize, NormalizeParams):
        params.mean = _validate_triple(normalize.mean, "mean")
        params.std = _validate_triple(normalize.std, "std", positive=True)
        params.enabled = bool(normalize.enabled)
    elif normalize is True or (isinstance(normalize, str) and normalize.strip().lower() == "imagenet"):
        params.mean = list(_IMAGENET_MEAN)
        params.std = list(_IMAGENET_STD)
        params.enabled = True
    elif isinstance(normalize, str) and normalize.strip().lower() == "clip":
        params.mean = list(_CLIP_MEAN)
        params.std = list(_CLIP_STD)
        params.enabled = True
    elif isinstance(normalize, dict):
        params.mean = _validate_triple(normalize.get("mean", (0.0, 0.0, 0.0)), "mean")
        params.std = _validate_triple(normalize.get("std", (1.0, 1.0, 1.0)), "std", positive=True)
        params.enabled = bool(normalize.get("enabled", True))
    elif isinstance(normalize, (tuple, list)) and len(normalize) == 2:
        params.mean = _validate_triple(normalize[0], "mean")
        params.std = _validate_triple(normalize[1], "std", positive=True)
        params.enabled = True
    elif normalize not in (None, False):
        raise ValueError(
            f"Unsupported normalize specification {normalize!r}; expected None, bool, "
            "'imagenet', 'clip', (mean, std), dict, or NormalizeParams"
        )

    if mean is not None or std is not None:
        params.mean = _validate_triple(mean if mean is not None else params.mean, "mean")
        params.std = _validate_triple(std if std is not None else params.std, "std", positive=True)
        params.enabled = True

    return params


def _copy_config(src: PreprocessConfig) -> PreprocessConfig:
    dst = PreprocessConfig()
    dst.width = int(src.width)
    dst.height = int(src.height)
    dst.format = src.format
    dst.dtype = src.dtype
    dst.layout = src.layout
    dst.color_space = src.color_space
    dst.resize_mode = src.resize_mode
    dst.auto_rotate = bool(src.auto_rotate)
    dst.rotation = int(src.rotation)
    norm = NormalizeParams()
    norm.mean = list(src.normalize.mean)
    norm.std = list(src.normalize.std)
    norm.enabled = bool(src.normalize.enabled)
    dst.normalize = norm
    return dst


def build_config(
    *,
    base: PreprocessConfig | None = None,
    resize: tuple[int, int] | None = None,
    width: int | None = None,
    height: int | None = None,
    format: str | PixelFormat | None = None,
    dtype: Any = None,
    layout: str | Layout | None = None,
    color_space: str | ColorSpace | None = None,
    resize_mode: str | ResizeMode | None = None,
    normalize: Any = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    auto_rotate: bool | None = None,
    rotation: int | None = None,
) -> PreprocessConfig:
    """Construct a PreprocessConfig from ergonomic Python arguments."""
    cfg = _copy_config(base) if base is not None else PreprocessConfig()
    if resize is not None:
        if len(resize) != 2:
            raise ValueError(f"resize must be a (width, height) 2-tuple, got {resize!r}")
        cfg.width = _coerce_dimension(resize[0], "width")
        cfg.height = _coerce_dimension(resize[1], "height")
    if width is not None:
        cfg.width = _coerce_dimension(width, "width")
    if height is not None:
        cfg.height = _coerce_dimension(height, "height")
    if format is not None:
        cfg.format = _coerce_format(format)
    if dtype is not None:
        new_dtype = _coerce_dtype(dtype)
        if cfg.normalize.enabled and new_dtype == DType.UINT8:
            raise ValueError(
                "Normalization requires a floating-point dtype ('float16' or 'float32'), got 'uint8'"
            )
        cfg.dtype = new_dtype
    if layout is not None:
        cfg.layout = _coerce_layout(layout)
    if color_space is not None:
        cfg.color_space = _coerce_color_space(color_space)
    if resize_mode is not None:
        cfg.resize_mode = _coerce_resize_mode(resize_mode)
    if normalize is not None or mean is not None or std is not None:
        norm = _coerce_normalize(normalize, mean=mean, std=std)
        if norm.enabled and cfg.dtype == DType.UINT8:
            raise ValueError(
                "Normalization requires a floating-point dtype ('float16' or 'float32'), got 'uint8'"
            )
        cfg.normalize = norm
    if cfg.normalize.enabled and cfg.dtype == DType.UINT8:
        raise ValueError(
            "Normalization requires a floating-point dtype ('float16' or 'float32'), got 'uint8'"
        )
    if auto_rotate is not None:
        cfg.auto_rotate = bool(auto_rotate)
    if rotation is not None:
        if isinstance(rotation, bool):
            raise TypeError("rotation must be an integer, not bool")
        rot = operator.index(rotation)
        if rot not in (-1, 0, 90, 180, 270, -90, -180, -270):
            raise ValueError(f"rotation must be a multiple of 90 (or -1 for auto), got {rotation!r}")
        cfg.rotation = rot if rot == -1 else (rot % 360)
    return cfg


def _normalize_device_mode(device: str | Device | None) -> str:
    if device is None:
        return "auto"
    if isinstance(device, Device):
        return "cpu" if device == Device.CPU else "metal"
    key = str(device).strip().lower()
    aliases = {
        "auto": "auto",
        "raw": "metal",
        "frame": "metal",
        "metal": "metal",
        "gpu": "metal",
        "cpu": "cpu",
        "numpy": "numpy",
        "np": "numpy",
        "mlx": "mlx",
        "mps": "mps",
        "torch": "mps",
        "pytorch": "mps",
        "torch_cpu": "torch_cpu",
        "torch:cpu": "torch_cpu",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported device {device!r}; expected one of "
            "'auto', 'metal', 'cpu', 'numpy', 'mlx', 'mps', 'torch', 'torch_cpu'"
        )
    return aliases[key]


def _default_dlpack_device(device_mode: str) -> Device:
    if device_mode in ("cpu", "numpy", "torch_cpu"):
        return Device.CPU
    return Device.METAL


class _TensorView:
    """Zero-copy wrapper around a Metal-backed UMA tensor supporting DLPack & Buffer Protocol."""

    __slots__ = ("_tensor",)

    def __init__(self, tensor: MetalTensor) -> None:
        self._tensor = tensor

    @property
    def tensor(self) -> MetalTensor:
        return self._tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(self._tensor.strides)

    @property
    def dtype(self) -> DType:
        return self._tensor.dtype

    @property
    def format(self) -> PixelFormat:
        return self._tensor.format

    @property
    def layout(self) -> Layout:
        return self._tensor.layout

    @property
    def device(self) -> Device:
        return self._tensor.device

    @property
    def nbytes(self) -> int:
        return int(self._tensor.nbytes)

    @property
    def ndim(self) -> int:
        return int(self._tensor.ndim)

    def __dlpack__(
        self,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        return self._tensor.__dlpack__(
            stream=stream,
            max_version=max_version,
            dl_device=dl_device,
            copy=copy,
        )

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._tensor.__dlpack_device__()

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._tensor)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        asarray = _EXPORT_FN_CACHE.get("np_asarray")
        if asarray is None:
            import numpy as np

            asarray = np.asarray
            _EXPORT_FN_CACHE["np_asarray"] = asarray

        arr = asarray(self._tensor, copy=False)
        if dtype is not None:
            return arr.astype(dtype, copy=True if copy is None else bool(copy))
        if copy:
            return arr.copy()
        return arr

    def cpu(self) -> Any:
        """Return a zero-copy view whose default DLPack device is kDLCPU."""
        return type(self)(self._tensor.with_device(Device.CPU))

    as_cpu = cpu

    def metal(self) -> Any:
        """Return a zero-copy view whose default DLPack device is kDLMetal."""
        return type(self)(self._tensor.with_device(Device.METAL))

    as_metal = metal

    def numpy(self) -> Any:
        """Export a zero-copy NumPy ndarray view over unified memory."""
        fn = _get_exporter("numpy", is_batch=False)
        t = self._tensor
        if t.device != Device.CPU:
            t = t.with_device(Device.CPU)
        return fn(t)

    asnumpy = numpy

    def torch(self, device: str | Device = "mps") -> Any:
        """Export a zero-copy PyTorch tensor (MPS GPU by default, or CPU)."""
        if isinstance(device, Device):
            dev = device
        else:
            if isinstance(device, str):
                key = device.strip().lower()
            elif type(device).__name__ == "device":
                key = str(device).strip().lower()
            else:
                raise ValueError(
                    f"Unsupported torch device {device!r}; expected 'mps' or 'cpu'"
                )
            if key in ("cpu", "cpu:0"):
                dev = Device.CPU
            elif key in ("mps", "mps:0", "metal", "metal:0", "gpu"):
                dev = Device.METAL
            else:
                raise ValueError(
                    f"Unsupported torch device {device!r}; expected 'mps' or 'cpu'"
                )
        fn = _get_exporter("mps", is_batch=False)
        t = self._tensor
        if t.device != dev:
            t = t.with_device(dev)
        return fn(t)

    def mps(self) -> Any:
        """Export a zero-copy PyTorch MPS GPU tensor."""
        fn = _get_exporter("mps", is_batch=False)
        t = self._tensor
        if t.device != Device.METAL:
            t = t.with_device(Device.METAL)
        return fn(t)

    def mlx(self) -> Any:
        """Export a zero-copy MLX Metal GPU array."""
        fn = _get_exporter("mlx", is_batch=False)
        t = self._tensor
        if t.device != Device.METAL:
            t = t.with_device(Device.METAL)
        return fn(t)

    def _debug_cpu_ptr(self) -> int:
        return int(self._tensor._debug_cpu_ptr())

    def _debug_mtl_buffer_ptr(self) -> int:
        return int(self._tensor._debug_mtl_buffer_ptr())

    def _debug_metal_retain_count(self) -> int:
        return int(self._tensor._debug_metal_retain_count())

    def _debug_dlpack_refcount(self) -> int:
        return int(self._tensor._debug_dlpack_refcount())

    def _debug_slot_id(self) -> int:
        return int(self._tensor._debug_slot_id())

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(shape={self.shape}, dtype={self.dtype.name}, "
            f"format={self.format.name}, layout={self.layout.name}, device={self.device.name})"
        )


class Frame(_TensorView):
    """Single decoded & preprocessed video frame backed by a zero-copy UMA MTLBuffer."""

    __slots__ = ()


class Batch(_TensorView):
    """Contiguous batch of decoded & preprocessed frames backed by a single UMA MTLBuffer."""

    __slots__ = ()

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, bool):
            raise TypeError("Batch index must be an integer or slice, not bool")
        if isinstance(idx, numbers.Integral):
            return Frame(self._tensor.slice_first_dim(_coerce_index(idx)))
        if isinstance(idx, slice):
            return Batch(self._tensor.slice_first_dim_range(idx))
        raise TypeError(f"Batch indices must be integers or slices, not {type(idx).__name__}")


_EXPORT_FN_CACHE: dict[str, Any] = {}


def _get_exporter(device_mode: str, *, is_batch: bool) -> Any:
    if device_mode == "numpy":
        fn = _EXPORT_FN_CACHE.get("numpy")
        if fn is None:
            import numpy as np

            fn = np.from_dlpack
            _EXPORT_FN_CACHE["numpy"] = fn
        return fn
    if device_mode == "mlx":
        fn = _EXPORT_FN_CACHE.get("mlx")
        if fn is None:
            import mlx.core as mx

            fn = mx.from_dlpack
            _EXPORT_FN_CACHE["mlx"] = fn
        return fn
    if device_mode in ("mps", "torch_cpu"):
        fn = _EXPORT_FN_CACHE.get("torch")
        if fn is None:
            import torch

            fn = torch.from_dlpack
            _EXPORT_FN_CACHE["torch"] = fn
        return fn
    return Batch if is_batch else Frame


def _export_tensor(tensor: MetalTensor, device_mode: str, *, is_batch: bool) -> Any:
    target_dev = _default_dlpack_device(device_mode)
    if tensor.device != target_dev:
        tensor = tensor.with_device(target_dev)
    return _get_exporter(device_mode, is_batch=is_batch)(tensor)


class VideoCapture:
    """Sequential zero-copy video decoder compatible with cv2.VideoCapture."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        resize: tuple[int, int] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
        format: str | PixelFormat | None = None,
        dtype: Any = None,
        layout: str | Layout | None = None,
        color_space: str | ColorSpace | None = None,
        resize_mode: str | ResizeMode | None = None,
        normalize: Any = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        auto_rotate: bool | None = None,
        rotation: int | None = None,
        device: str | Device = "auto",
        prefetch_depth: int = 4,
        prefetch: int | None = None,
        config: PreprocessConfig | None = None,
    ) -> None:
        self._decoder = StreamDecoder()
        self._device_mode = _normalize_device_mode(device)
        self._dlpack_device = _default_dlpack_device(self._device_mode)
        self._exporter = _get_exporter(self._device_mode, is_batch=False)
        self._config = build_config(
            base=config,
            resize=resize,
            width=width,
            height=height,
            format=format,
            dtype=dtype,
            layout=layout,
            color_space=color_space,
            resize_mode=resize_mode,
            normalize=normalize,
            mean=mean,
            std=std,
            auto_rotate=auto_rotate,
            rotation=rotation,
        )
        self._path = os.fspath(path)
        effective_prefetch = int(prefetch if prefetch is not None else prefetch_depth)
        self._decoder.open(self._path, self._config, effective_prefetch)

    def isOpened(self) -> bool:
        return bool(self._decoder.is_opened())

    is_opened = isOpened

    @property
    def info(self) -> VideoInfo:
        return self._decoder.info()

    @property
    def config(self) -> PreprocessConfig:
        return self._decoder.config()

    @property
    def width(self) -> int:
        return int(self.info.width)

    @property
    def height(self) -> int:
        return int(self.info.height)

    @property
    def rotation(self) -> int:
        return int(self.info.rotation)

    @property
    def fps(self) -> float:
        return float(self.info.fps)

    @property
    def frame_count(self) -> int:
        return int(self.info.frame_count)

    @property
    def duration(self) -> float:
        return float(self.info.duration_sec)

    @property
    def codec(self) -> str:
        return str(self.info.codec)

    @property
    def current_frame_index(self) -> int:
        return int(self._decoder.current_frame_index())

    @property
    def current_pos_msec(self) -> float:
        return float(self._decoder.current_pos_msec())

    @property
    def last_error(self) -> str:
        return str(self._decoder.last_error())

    def read(self) -> tuple[bool, Any]:
        tensor = self._decoder.read_next(self._dlpack_device)
        if tensor is None:
            return False, None
        return True, self._exporter(tensor)

    def seek(self, frame_idx: int) -> bool:
        return bool(self._decoder.seek_frame(_coerce_index(frame_idx)))

    def seek_msec(self, msec: float) -> bool:
        return bool(self._decoder.seek_msec(float(msec)))

    def get_frame_timestamp(self, idx: int | Iterable[int]) -> Any:
        if isinstance(idx, bool):
            raise TypeError("Frame index must be an integer or iterable of integers, not bool")
        if isinstance(idx, numbers.Integral):
            s, e = self._decoder.frame_timestamp(_coerce_index(idx))
            return (float(s), float(e))
        return [
            (float(s), float(e))
            for s, e in (self._decoder.frame_timestamp(i) for i in _coerce_indices(idx))
        ]

    def get(self, prop_id: int) -> float:
        if not self.isOpened():
            return 0.0
        if prop_id == CAP_PROP_POS_FRAMES:
            return float(self.current_frame_index)
        if prop_id == CAP_PROP_POS_MSEC:
            return float(self._decoder.current_pos_msec())
        if prop_id == CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop_id == CAP_PROP_FPS:
            return float(self.fps)
        if prop_id == CAP_PROP_FRAME_COUNT:
            return float(self.frame_count)
        if prop_id == CAP_PROP_ORIENTATION_META:
            return float(self.rotation)
        if prop_id == CAP_PROP_ORIENTATION_AUTO:
            return 1.0 if bool(self._config.auto_rotate) else 0.0
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        if not self.isOpened():
            return False
        if prop_id == CAP_PROP_POS_FRAMES:
            return self.seek(int(round(value)))
        if prop_id == CAP_PROP_POS_MSEC:
            return self.seek_msec(float(value))
        return False

    def release(self) -> None:
        self._decoder.close()

    close = release

    def __len__(self) -> int:
        return self.frame_count

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        tensor = self._decoder.read_next(self._dlpack_device)
        if tensor is None:
            raise StopIteration
        return self._exporter(tensor)

    def __enter__(self) -> VideoCapture:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class VideoReader:
    """High-speed random-access batch video reader compatible with decord.VideoReader."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        resize: tuple[int, int] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
        format: str | PixelFormat | None = None,
        dtype: Any = None,
        layout: str | Layout | None = None,
        color_space: str | ColorSpace | None = None,
        resize_mode: str | ResizeMode | None = None,
        normalize: Any = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        auto_rotate: bool | None = None,
        rotation: int | None = None,
        device: str | Device = "auto",
        config: PreprocessConfig | None = None,
    ) -> None:
        self._path = os.fspath(path)
        if not os.path.exists(self._path):
            raise FileNotFoundError(f"Video file not found: {self._path}")

        self._decoder = RandomAccessDecoder()
        if not self._decoder.open(self._path):
            err = self._decoder.last_error() or f"Failed to open video: {self._path}"
            raise RuntimeError(err)

        self._device_mode = _normalize_device_mode(device)
        self._dlpack_device = _default_dlpack_device(self._device_mode)
        self._exporter = _get_exporter(self._device_mode, is_batch=True)
        self._default_config = build_config(
            base=config,
            resize=resize,
            width=width,
            height=height,
            format=format,
            dtype=dtype,
            layout=layout,
            color_space=color_space,
            resize_mode=resize_mode,
            normalize=normalize,
            mean=mean,
            std=std,
            auto_rotate=auto_rotate,
            rotation=rotation,
        )
        self._cursor = 0

    def is_opened(self) -> bool:
        return bool(self._decoder.is_opened())

    @property
    def info(self) -> VideoInfo:
        return self._decoder.info()

    @property
    def width(self) -> int:
        info = self.info
        track_swap = info.rotation in (90, 270)
        eff_rot = self._default_config.effective_rotation(info.rotation)
        eff_swap = eff_rot in (90, 270)
        return int(info.height if track_swap != eff_swap else info.width)

    @property
    def height(self) -> int:
        info = self.info
        track_swap = info.rotation in (90, 270)
        eff_rot = self._default_config.effective_rotation(info.rotation)
        eff_swap = eff_rot in (90, 270)
        return int(info.width if track_swap != eff_swap else info.height)

    @property
    def rotation(self) -> int:
        return int(self.info.rotation)

    @property
    def fps(self) -> float:
        return float(self.info.fps)

    @property
    def frame_count(self) -> int:
        return int(self._decoder.frame_count())

    @property
    def duration(self) -> float:
        return float(self.info.duration_sec)

    @property
    def codec(self) -> str:
        return str(self.info.codec)

    @property
    def default_config(self) -> PreprocessConfig:
        return self._default_config

    @property
    def last_error(self) -> str:
        return str(self._decoder.last_error())

    def __len__(self) -> int:
        return self.frame_count

    def get_batch(
        self,
        indices: Iterable[int],
        *,
        resize: tuple[int, int] | None = None,
        width: int | None = None,
        height: int | None = None,
        format: str | PixelFormat | None = None,
        dtype: Any = None,
        layout: str | Layout | None = None,
        color_space: str | ColorSpace | None = None,
        resize_mode: str | ResizeMode | None = None,
        normalize: Any = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        auto_rotate: bool | None = None,
        rotation: int | None = None,
        device: str | Device | None = None,
        config: PreprocessConfig | None = None,
    ) -> Any:
        idx_list = _coerce_indices(indices)
        if (
            resize is None
            and width is None
            and height is None
            and format is None
            and dtype is None
            and layout is None
            and color_space is None
            and resize_mode is None
            and normalize is None
            and mean is None
            and std is None
            and auto_rotate is None
            and rotation is None
        ):
            cfg = config if config is not None else self._default_config
        else:
            cfg = build_config(
                base=config if config is not None else self._default_config,
                resize=resize,
                width=width,
                height=height,
                format=format,
                dtype=dtype,
                layout=layout,
                color_space=color_space,
                resize_mode=resize_mode,
                normalize=normalize,
                mean=mean,
                std=std,
                auto_rotate=auto_rotate,
                rotation=rotation,
            )
        if device is None:
            tensor = self._decoder.get_batch(idx_list, cfg, self._dlpack_device)
            return self._exporter(tensor)
        dev_mode = _normalize_device_mode(device)
        dl_dev = _default_dlpack_device(dev_mode)
        tensor = self._decoder.get_batch(idx_list, cfg, dl_dev)
        return _get_exporter(dev_mode, is_batch=True)(tensor)

    def __getitem__(self, key: int | slice | Iterable[int]) -> Any:
        if isinstance(key, bool):
            raise TypeError(
                "VideoReader index must be an integer, slice, or iterable of integers, not bool"
            )
        if isinstance(key, numbers.Integral):
            idx = _coerce_index(key)
            n = len(self)
            if idx < 0:
                idx += n
            if idx < 0 or idx >= n:
                raise IndexError(f"Frame index {key} out of range for video with {n} frames")
            batch = self.get_batch([idx])
            return batch[0]
        if isinstance(key, slice):
            return self.get_batch(range(*key.indices(len(self))))
        if isinstance(key, Iterable):
            return self.get_batch(key)
        raise TypeError(f"Unsupported VideoReader index type: {type(key).__name__}")

    def get_avg_fps(self) -> float:
        return self.fps

    def get_frame_timestamp(self, idx: int | Iterable[int]) -> Any:
        if isinstance(idx, bool):
            raise TypeError("Frame index must be an integer or iterable of integers, not bool")
        if isinstance(idx, numbers.Integral):
            s, e = self._decoder.frame_timestamp(_coerce_index(idx))
            return (float(s), float(e))
        idx_list = _coerce_indices(idx)
        return [(float(s), float(e)) for s, e in self._decoder.frame_timestamps(idx_list)]

    def seek(self, pos: int) -> None:
        self._cursor = max(0, min(_coerce_index(pos), len(self)))

    seek_accurate = seek

    def skip_frames(self, num: int = 1) -> None:
        self._cursor = max(0, min(self._cursor + _coerce_index(num), len(self)))

    def next(self) -> Any:
        if self._cursor >= len(self):
            raise StopIteration
        frame = self[self._cursor]
        self._cursor += 1
        return frame

    def close(self) -> None:
        self._decoder.close()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def __getattr__(name: str) -> Any:
    if name == "decord":
        import importlib

        mod = importlib.import_module(".decord", __name__)
        globals()["decord"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "Batch",
    "CAP_PROP_FPS",
    "CAP_PROP_FRAME_COUNT",
    "CAP_PROP_FRAME_HEIGHT",
    "CAP_PROP_FRAME_WIDTH",
    "CAP_PROP_ORIENTATION_AUTO",
    "CAP_PROP_ORIENTATION_META",
    "CAP_PROP_POS_FRAMES",
    "CAP_PROP_POS_MSEC",
    "CodecSupport",
    "CodecSupportDict",
    "ColorSpace",
    "DType",
    "Device",
    "Frame",
    "Layout",
    "MetalTensor",
    "NormalizeParams",
    "PixelFormat",
    "PoolStats",
    "PreprocessConfig",
    "RandomAccessDecoder",
    "ResizeMode",
    "StreamDecoder",
    "VideoCapture",
    "VideoInfo",
    "VideoReader",
    "build_config",
    "pool_max_buffer_bytes",
    "pool_set_soft_max_idle_bytes",
    "pool_set_soft_max_slots",
    "pool_soft_max_idle_bytes",
    "pool_soft_max_slots",
    "pool_stats",
    "pool_trim",
    "probe_codecs",
    "trim_pool",
]
