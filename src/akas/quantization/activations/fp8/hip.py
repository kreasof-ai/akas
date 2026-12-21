"""HIP bindings for FP8 activation storage."""

from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def quantize(spec, schedule):
    from .kernel import quantize as implementation

    return implementation(spec, schedule, provider="hip")


def dequantize(spec, schedule):
    from .kernel import dequantize as implementation

    return implementation(spec, schedule, provider="hip")


def bind(shape):
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader
    from .kernel import reader

    storage = FORMAT.storage(shape, provider="hip")
    read = reader(shape, provider="hip")
    return Codec(storage, read, bind_reader(read, shape)[1])


AVAILABLE = "hip" in dict(FORMAT.providers)
CAPABILITIES = ("dequantize", "read", "read_tile", "quantize")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
