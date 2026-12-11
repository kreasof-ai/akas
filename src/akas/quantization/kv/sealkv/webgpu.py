"""WebGPU declaration: SealKV K4V4 is CUDA-only."""

from akas.quantization.kv.sealkv.definition import IMPLEMENTATIONS as _CHOICES


def bind(shape, *, chunk=1, value_offset=0, **options):
    raise ValueError("SealKV K4V4 has no WebGPU provider")


AVAILABLE = False
CAPABILITIES = ()
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "webgpu")
