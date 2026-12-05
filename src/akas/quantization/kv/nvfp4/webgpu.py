"""WebGPU does not yet implement NVFP4 KV storage."""

from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES

AVAILABLE = "webgpu" in dict(FORMAT.providers)
CAPABILITIES = ()
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "webgpu")
