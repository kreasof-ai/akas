"""WebGPU bindings for GGML storage."""

from . import kernel as _kernel

_SHARED = {
    "gemv_terms",
    "integer_rhs",
    "packed_dot_float",
    "planar_dot_float",
    "planar_reader",
    "q8_aligned_words",
    "q8_dot",
    "q8_integer_rhs",
    "q8_vector_dot",
}


def __getattr__(name):
    if name in _SHARED:
        return _kernel.resolve(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


packed_dot_float = _kernel.packed_dot_float
planar_dot_float = _kernel.planar_dot_float
from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def decoder(encoding, depth):
    from akas.quantization.weights.ggml.kernel import weight_decoder

    return weight_decoder(encoding, depth, packed_words=True)


def bind(shape, *, encoding, layout="raw"):
    if layout == "planar":
        return planar_binding(shape, encoding=encoding)
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader
    from .definition import FORMAT

    storage = FORMAT.storage(shape, provider="webgpu", encoding=encoding)
    read, tile = bind_reader(decoder(encoding, shape[-1]), shape, separate=True)
    return Codec(
        storage,
        read,
        tile,
        dot_float=packed_dot_float(shape)
        if supports("dot_float", shape, encoding=encoding)
        else None,
    )


def dequantize(spec, schedule):
    from .kernel import dequantize

    return dequantize(spec, schedule, provider="webgpu")


AVAILABLE = "webgpu" in dict(FORMAT.providers)
CAPABILITIES = ("read", "read_tile", "dot_float", "dequantize")
IMPLEMENTATIONS = tuple((choice for choice in _CHOICES if choice.provider == "webgpu"))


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
    from .definition import FORMAT

    storage = FORMAT.storage(
        shape, provider="webgpu", encoding=encoding, layout="planar"
    )
    read = _kernel.resolve("planar_reader")(shape)
    return Codec(
        storage, read, bind_reader(read, shape)[1], dot_float=planar_dot_float(shape)
    )
