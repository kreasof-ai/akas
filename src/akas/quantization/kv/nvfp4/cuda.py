"""CUDA specializations and shared bindings for NVFP4 KV."""

from akas.quantization.kv.nvfp4.definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def bind(shape, *, chunk=1, value_offset=0, **options):
    from .kernel import bind as bind_nvfp4

    return bind_nvfp4(shape, chunk=chunk, value_offset=value_offset, **options)


def kv_encode(spec, schedule):
    from .kernel import quantize

    return quantize(spec, schedule, provider="cuda")


def kv_decode(spec, schedule):
    from .kernel import dequantize

    return dequantize(spec, schedule, provider="cuda")


AVAILABLE = "cuda" in dict(FORMAT.providers)
CAPABILITIES = ("read", "write_pair", "quantize", "dequantize")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "cuda")
