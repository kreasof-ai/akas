"""HIP bindings for GGML weight storage."""

from . import kernel as _kernel
from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def decoder(encoding, depth):
    return _kernel.resolve("weight_decoder")(encoding, depth, packed_words=True)


def supports(capability, shape, *, encoding, layout="raw"):
    from .definition import validate_layout

    validate_layout(shape, encoding=encoding, layout=layout)
    if layout == "planar":
        return capability in ("read", "read_tile", "dot_float")
    if capability == "dot_float":
        return encoding == 2 and shape[-1] % 256 == 0
    return capability in CAPABILITIES


def planar_binding(shape, *, encoding):
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader

    storage = FORMAT.storage(shape, provider="hip", encoding=encoding, layout="planar")
    read = _kernel.resolve("planar_reader")(shape)
    return Codec(
        storage,
        read,
        bind_reader(read, shape)[1],
        dot_float=_kernel.resolve("planar_dot_float")(shape),
    )


def bind(shape, *, encoding, layout="raw"):
    if layout == "planar":
        return planar_binding(shape, encoding=encoding)
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader

    storage = FORMAT.storage(shape, provider="hip", encoding=encoding)
    read, tile = bind_reader(decoder(encoding, shape[-1]), shape, separate=True)
    return Codec(
        storage,
        read,
        tile,
        dot_float=_kernel.resolve("packed_dot_float")(shape)
        if supports("dot_float", shape, encoding=encoding)
        else None,
    )


def dequantize(spec, schedule):
    return _kernel.resolve("dequantize")(spec, schedule, provider="hip")


AVAILABLE = "hip" in dict(FORMAT.providers)
CAPABILITIES = ("read", "read_tile", "dot_float", "dequantize")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
