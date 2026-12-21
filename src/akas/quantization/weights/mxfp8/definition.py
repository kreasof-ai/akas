"""MXFP8 expert banks with row-expanded E8M0 block scales."""

from akas.memory.state import BufferSpec
from akas.kernels.spec import Implementation, OutputABI
from .validation import validation
from akas.quantization.formats import Format, Storage


def layout(shape):
    if len(shape) != 3 or any(size % 32 for size in shape[-2:]):
        raise ValueError("MXFP8 expert weights require complete 32x32 blocks")
    experts, rows, depth = shape
    return Storage(
        BufferSpec(shape, "uint8"),
        (BufferSpec((experts, rows, depth // 32), "uint8"),),
        ("scale",),
    )


FORMAT = Format("mxfp8", layout, (("cuda", "akas.quantization.weights.mxfp8.cuda"),))
OUTPUT_ARGUMENTS = {"*": {"dequantize_weight_mxfp8": OutputABI((-1,), ("out",))}}
VALIDATIONS = {"dequantize_weight_mxfp8": validation}
IMPLEMENTATIONS = (
    Implementation(
        "dequantize_weight_mxfp8",
        "akas.quantization.weights.mxfp8.cuda",
        "*",
        factory="dequantize",
    ),
)


# HIP registers portable implementations from kernel.py and keeps provider-
# specific codec bindings in hip.py.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {}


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
