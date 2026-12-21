"""HIP bindings for FP8 KV-cache storage."""

from functools import partial

from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES
from .kernel import reference_decoder as _decoder
from .kernel import reference_writer as _writer

reference_writer = partial(_writer, provider="hip")
reference_decoder = partial(_decoder, provider="hip")


def bind(shape, *, chunk=1, value_offset=0):
    from .kernel import binding

    return binding(shape, provider="hip", chunk=chunk, value_offset=value_offset)


def quantize(spec, schedule):
    from .kernel import quantize as implementation

    return implementation(spec, schedule, provider="hip")


def dequantize(spec, schedule):
    from .kernel import dequantize as implementation

    return implementation(spec, schedule, provider="hip")


def stage(spec, schedule):
    from .kernel import stage as implementation

    return implementation(spec, schedule, provider="hip")


AVAILABLE = "hip" in dict(FORMAT.providers)
CAPABILITIES = ("read", "read_tile", "write", "quantize", "dequantize", "stage")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
