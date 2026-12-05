"""Contracts and implementation choices for ggml."""

from akas.quantization.formats import Format
from akas.kernels.spec import Implementation, OutputABI
from akas.quantization.storage.ggml import ENCODINGS
from .validation import validation


def weight_storage(kind, elements, *, packed_words=False):
    if kind not in ENCODINGS:
        raise ValueError(f"unsupported GGML encoding: {kind}")
    _, block, size = ENCODINGS[kind]
    if type(elements) is not int or elements <= 0 or elements % block:
        raise ValueError(
            f"GGML {ENCODINGS[kind][0]} requires whole blocks of {block} values"
        )
    if kind in (0, 1):
        return (elements, "float16" if kind == 1 else "float32")
    count = elements // block * size
    if packed_words:
        return ((count + 3) // 4, "uint32")
    return (count, "uint8")


def layout(shape, *, encoding, layout="raw"):
    validate_layout(shape, encoding=encoding, layout=layout)
    from math import prod
    from akas.memory.state import BufferSpec
    from akas.quantization.formats import Storage

    weight_storage(encoding, shape[-1])
    count, dtype = weight_storage(encoding, prod(shape))
    return Storage(BufferSpec((count,), dtype))


def webgpu_layout(shape, *, encoding, layout="raw"):
    validate_layout(shape, encoding=encoding, layout=layout)
    if encoding == 8 and layout == "planar":
        raise ValueError("planar Q8_0 requires CUDA")
    from math import prod
    from akas.memory.state import BufferSpec
    from akas.quantization.formats import Storage

    weight_storage(encoding, shape[-1])
    count, dtype = weight_storage(encoding, prod(shape), packed_words=True)
    return Storage(BufferSpec((count,), dtype))


def integer_layout(shape, *, prepacked=False):
    """Derived Q4_0 word cache used by packed integer consumers."""
    if not prepacked:
        return webgpu_layout(shape, encoding=2)
    from math import prod
    from akas.memory.state import BufferSpec
    from akas.quantization.formats import Storage

    weight_storage(2, shape[-1])
    return Storage(BufferSpec((prod(shape) // 32 * 9,), "uint32"))


FORMAT = Format(
    "ggml",
    layout,
    (
        ("cuda", "akas.quantization.weights.ggml.cuda"),
        ("webgpu", "akas.quantization.weights.ggml.webgpu"),
    ),
    layouts=(("webgpu", webgpu_layout),),
)


OUTPUT_ARGUMENTS = {
    "*": {
        "dequantize_ggml": OutputABI((-1,), ("out",)),
    },
}

VALIDATIONS = {kind: validation for kind in ("dequantize_ggml",)}
IMPLEMENTATIONS = tuple(
    Implementation(
        "dequantize_ggml",
        f"akas.quantization.weights.ggml.{provider}",
        "*",
        factory="dequantize",
        provider=provider,
    )
    for provider in ("cuda", "webgpu")
)


def validate_layout(shape, *, encoding, layout="raw"):
    """Physical permutations keep source encoding and allocation size explicit."""
    if encoding == 40:
        raise ValueError(
            "GGML NVFP4 must be unpacked before binding the native NVFP4 codec"
        )
    if layout not in ("raw", "planar"):
        raise ValueError("GGML weight layout must be raw or planar")
    if layout == "planar" and not (
        (encoding == 2 and shape[-1] % 256 == 0)
        or (encoding == 8 and shape[-1] % 32 == 0)
    ):
        raise ValueError("planar storage requires aligned Q4_0 or Q8_0 rows")
