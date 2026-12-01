"""Portable WebGPU implementations; projections use the shared tiled GEMM."""

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple(c for c in _CHOICES if c.provider == "webgpu")
