"""CUDA specializations and shared bindings for NF12 weights."""

from akas.quantization.weights.nf12.definition import (
    FORMAT,
    IMPLEMENTATIONS as _CHOICES,
)


def bind(shape, *, escapes=1, exp_base=0, **options):
    from .kernel import bind as bind_nf12

    return bind_nf12(shape, escapes=escapes, exp_base=exp_base, **options)


def dequantize(spec, schedule):
    from .kernel import dequantize as decode

    return decode(spec, schedule, provider="cuda")


AVAILABLE = "cuda" in dict(FORMAT.providers)
CAPABILITIES = ("read", "read_tile", "dequantize")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "cuda")
