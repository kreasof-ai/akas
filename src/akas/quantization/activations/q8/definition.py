"""Contracts and implementation choices for q8."""

from math import prod
from akas.memory.state import BufferSpec
from akas.quantization.formats import Format, Storage
from akas.kernels.spec import OutputABI
from akas.kernels.spec import Implementation
from akas.quantization.activations.q8.validation import validation

BLOCK = 32


def layout(shape):
    depth = shape[-1]
    if depth % BLOCK:
        raise ValueError("Q8 channels must be divisible by {}".format(BLOCK))
    rows = prod(shape[:-1])
    blocks = 1 * rows * depth // BLOCK
    return Storage(
        BufferSpec((1 * rows * depth // 4,), "uint32"),
        (BufferSpec((blocks,), "float32"), BufferSpec((blocks,), "int32")),
        ("scales", "sums"),
    )


FORMAT = Format(
    "q8",
    layout,
    (
        ("cuda", "akas.quantization.activations.q8.cuda"),
        ("webgpu", "akas.quantization.activations.q8.webgpu"),
        ("hip", "akas.quantization.activations.q8.hip"),
    ),
)


OUTPUT_ARGUMENTS = {
    "*": {
        "quantize_q8": OutputABI((1, 2, 3), ("out", "scales", "sums")),
        "dequantize_q8": OutputABI((-1,), ("out",)),
        "pack_q8_scales": OutputABI((2,), ("out",)),
        "quantize_q8_packed": OutputABI(
            (1, 2, 3, 4, 5),
            ("out", "scales", "sums", "packed_scales", "fp16_scales"),
        ),
        "quantize_q8_residual": OutputABI(
            (1, 2, 3, 4, 5),
            ("out", "scales", "sums", "packed_scales", "fp16_scales"),
        ),
        "quantize_q8_residual2": OutputABI(
            (5, 6, 7, 8, 9),
            ("out", "scales", "sums", "packed_scales", "fp16_scales"),
        ),
    },
}

VALIDATIONS = {
    "quantize_q8": validation,
    "dequantize_q8": validation,
    "pack_q8_scales": validation,
    "quantize_q8_packed": validation,
    "quantize_q8_residual": validation,
    "quantize_q8_residual2": validation,
}
IMPLEMENTATIONS = (
    (
        Implementation(
            "quantize_q8",
            "akas.quantization.activations.q8.webgpu",
            "packed",
            provider="webgpu",
            priority=20,
            factory="quantize",
            name="akas.quantization.activations.packing",
        ),
        Implementation(
            "quantize_q8",
            "akas.quantization.activations.q8.webgpu",
            "reference",
            provider="webgpu",
            priority=20,
            factory="quantize",
            name="akas.quantization.activations.packing",
        ),
    )
    + tuple(
        Implementation(
            "quantize_q8",
            "akas.quantization.activations.q8.cuda",
            contract,
            factory="quantize",
            provider="cuda",
        )
        for contract in ("reference", "packed")
    )
    + tuple(
        Implementation(
            "dequantize_q8",
            f"akas.quantization.activations.q8.{provider}",
            "*",
            factory="dequantize",
            provider=provider,
        )
        for provider in ("cuda", "webgpu")
    )
)


# HIP registers portable implementations from kernel.py and keeps provider-
# specific codec bindings in hip.py.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {"quantize": "quantize", "dequantize": "dequantize"}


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
IMPLEMENTATIONS += (
    Implementation(
        "pack_q8_scales",
        "akas.quantization.activations.q8.hip",
        "reference",
        provider="hip",
        factory="pack_scales",
        name="q8.hip.pack_scales",
    ),
    Implementation(
        "quantize_q8_packed",
        "akas.quantization.activations.q8.hip",
        "reference",
        provider="hip",
        factory="quantize_packed",
        name="q8.hip.quantize_packed",
    ),
    Implementation(
        "quantize_q8_residual",
        "akas.quantization.activations.q8.hip",
        "reference",
        provider="hip",
        factory="quantize_residual",
        name="q8.hip.quantize_residual",
    ),
    Implementation(
        "quantize_q8_residual2",
        "akas.quantization.activations.q8.hip",
        "reference",
        provider="hip",
        factory="quantize_residual_second",
        name="q8.hip.quantize_residual_second",
    ),
)
