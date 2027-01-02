"""Contracts and implementation choices for ggml."""

from akas.quantization.formats import Format
from akas.kernels.spec import Implementation, OutputABI
from akas.quantization.storage.ggml import ENCODINGS
from .validation import validation
from .kernel import integer_layout, weight_storage

__all__ = ["ENCODINGS", "FORMAT", "integer_layout", "weight_storage"]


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


FORMAT = Format(
    "ggml",
    layout,
    (
        ("cuda", "akas.quantization.weights.ggml.cuda"),
        ("webgpu", "akas.quantization.weights.ggml.webgpu"),
        ("hip", "akas.quantization.weights.ggml.hip"),
    ),
    layouts=(("webgpu", webgpu_layout), ("hip", webgpu_layout)),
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
    if layout not in ("raw", "planar", "planar8", "planar16"):
        raise ValueError("GGML weight layout must be raw, planar, planar8 or planar16")
    if layout in ("planar8", "planar16") and not (
        encoding == 2 and shape[-1] % 256 == 0 and shape[0] % int(layout[6:]) == 0
    ):
        raise ValueError("planar8/16 storage requires aligned Q4_0 output groups")
    if layout == "planar" and not (
        (encoding == 2 and shape[-1] % 256 == 0)
        or (encoding == 8 and shape[-1] % 32 == 0)
    ):
        raise ValueError(
            "planar storage requires Q4_0 rows divisible by 256 or Q8_0 rows divisible by 32"
        )


# HIP registers portable implementations from kernel.py and keeps provider-
# specific codec bindings in hip.py.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {"dequantize": "dequantize"}


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        if source == "webgpu":
            factory = HIP_DIRECT_KERNELS.get(item.factory)
            if factory is None:
                continue
        elif source == "kernel":
            shared = SHARED_KERNELS.get(item.factory, item.factory)
            factory = f"_kernel_{shared}"
        else:
            continue
        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += _hip_implementations()
