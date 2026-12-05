"""Drop-in decord compatibility shim backed by metalcv (Apple Silicon Metal + VideoToolbox).

Usage::

    from metalcv import decord

    vr = decord.VideoReader("video.mp4", ctx=decord.cpu(0))
    batch = vr.get_batch([0, 10, 20])
    arr = batch.asnumpy()  # zero-copy UMA NumPy view
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from . import VideoReader as _MetalVideoReader

_CURRENT_BRIDGE: str = "native"


@dataclass(frozen=True)
class Context:
    """Lightweight decord-compatible device context."""

    device_type: str = "cpu"
    device_id: int = 0

    def __repr__(self) -> str:
        return f"{self.device_type}({self.device_id})"


def cpu(device_id: int = 0) -> Context:
    """Return a CPU context (decord.cpu drop-in)."""
    return Context("cpu", int(device_id))


def gpu(device_id: int = 0) -> Context:
    """Return a Metal GPU context (decord.gpu drop-in)."""
    return Context("metal", int(device_id))


class _BridgeNamespace:
    """Drop-in replacement for decord.bridge."""

    @staticmethod
    def set_bridge(new_bridge: str) -> None:
        global _CURRENT_BRIDGE
        key = str(new_bridge).strip().lower()
        if key not in ("native", "numpy", "torch", "mlx", "mps"):
            raise ValueError(
                f"Unsupported bridge {new_bridge!r}; expected 'native', 'numpy', 'torch', 'mps', or 'mlx'"
            )
        _CURRENT_BRIDGE = key

    @staticmethod
    def get_bridge() -> str:
        return _CURRENT_BRIDGE


bridge = _BridgeNamespace()


def _resolve_device(ctx: Context | None, explicit_device: Any) -> str:
    if explicit_device is not None:
        return str(explicit_device)
    if _CURRENT_BRIDGE != "native":
        if _CURRENT_BRIDGE == "torch":
            return "torch_cpu" if (ctx is not None and ctx.device_type == "cpu") else "mps"
        return _CURRENT_BRIDGE
    if ctx is not None and ctx.device_type == "cpu":
        return "cpu"
    return "metal"


class VideoReader(_MetalVideoReader):
    """Drop-in replacement for decord.VideoReader."""

    def __init__(
        self,
        uri: str | os.PathLike[str],
        ctx: Context | None = None,
        width: int = -1,
        height: int = -1,
        num_threads: int = 0,
        fault_tol: int = -1,
        **kwargs: Any,
    ) -> None:
        # num_threads and fault_tol are accepted for API parity with decord.VideoReader.
        del num_threads, fault_tol
        resolved_ctx = cpu(0) if ctx is None else ctx
        explicit_device = kwargs.pop("device", None)
        resolved_device = _resolve_device(resolved_ctx, explicit_device)
        super().__init__(
            uri,
            width=max(0, int(width)) if width is not None and int(width) > 0 else 0,
            height=max(0, int(height)) if height is not None and int(height) > 0 else 0,
            device=resolved_device,
            **kwargs,
        )
        self._ctx = resolved_ctx

    @property
    def ctx(self) -> Context:
        return self._ctx


__all__ = [
    "Context",
    "VideoReader",
    "bridge",
    "cpu",
    "gpu",
]
