"""Contracts and implementation choices for fp8."""

from akas.memory.state import BufferSpec
from akas.quantization.formats import Format, Storage
from akas.kernels.spec import Implementation
from akas.quantization.activations.fp8.validation import validation
from akas.kernels.spec import OutputABI

BLOCK = 128


def layout(shape):
    depth = shape[-1]
    if depth % BLOCK:
        raise ValueError("FP8 channels must be divisible by {}".format(BLOCK))
    return Storage(
        BufferSpec(shape, "uint8"),
        (BufferSpec((*shape[:-1], depth // BLOCK), "float32"),),
        ("scales",),
    )


def webgpu_layout(shape):
    original = layout(shape)
    return Storage(
        BufferSpec((*shape[:-1], shape[-1] // 4), "uint32"),
        original.metadata,
        original.metadata_names,
    )


FORMAT = Format(
    "fp8",
    layout,
    (
        ("cuda", "akas.quantization.activations.fp8.cuda"),
        ("webgpu", "akas.quantization.activations.fp8.webgpu"),
        ("hip", "akas.quantization.activations.fp8.hip"),
    ),
    layouts=(("webgpu", webgpu_layout), ("hip", webgpu_layout)),
)


OUTPUT_ARGUMENTS = {
    "*": {
        "dequantize_fp8": OutputABI((-1,), ("out",)),
        "quantize": OutputABI((1, 2), ("out", "scales")),
    },
}

VALIDATIONS = {kind: validation for kind in ("quantize", "dequantize_fp8")}
IMPLEMENTATIONS = (
    (
        Implementation(
            "quantize",
            "akas.quantization.activations.fp8.cuda",
            "block-fp8",
            factory="quantize",
            name="akas.quantization.activations.fp8",
        ),
    )
    + tuple(
        Implementation(
            "dequantize_fp8",
            f"akas.quantization.activations.fp8.{provider}",
            "*",
            factory="dequantize",
            provider=provider,
        )
        for provider in ("cuda", "webgpu")
    )
    + (
        Implementation(
            "quantize",
            "akas.quantization.activations.fp8.webgpu",
            "block-fp8",
            factory="quantize",
            provider="webgpu",
        ),
    )
)

IMPLEMENTATIONS += (
    Implementation(
        "quantize",
        "akas.quantization.activations.fp8.cuda",
        "block-fp8",
        factory="warp_quantize",
        name="fp8.cuda.warp_quantize:prefill",
        phase="prefill",
        priority=-10,
        accepts=lambda p: p["r"] >= 128 and not p.get("top"),
        space=(("groups_per_block", (4, 8, 2)),),
    ),
    Implementation(
        "quantize",
        "akas.quantization.activations.fp8.cuda",
        "reference",
        factory="quantize",
        name="akas.quantization.activations.fp8:reference",
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "quantize",
        "akas.quantization.activations.fp8.cuda",
        "reference",
        factory="warp_quantize",
        name="fp8.cuda.warp_quantize",
        priority=-10,
        semantic_keys=("r", "k", "top", "input_dtype", "routed_input"),
        space=(("groups_per_block", (2, 4, 8)),),
    ),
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
