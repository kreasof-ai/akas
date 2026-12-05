"""WebGPU inventory for Qwen4 operations (currently CUDA-only)."""

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "webgpu")
