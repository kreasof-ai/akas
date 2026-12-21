"""NVFP4 expert banks with row-local E4M3 and per-expert outer scales."""

from akas.memory.state import BufferSpec
from akas.kernels.spec import Implementation, OutputABI
from .validation import validation
from akas.quantization.formats import Format, Storage


def layout(shape, **_options):
    # Storage shape is identical for row-major and tile-major (same buffers, same
    # sizes; tile-major only permutes bytes within the payload), so layout options
    # do not change the declared storage.
    if len(shape) != 3 or shape[-1] % 16:
        raise ValueError("NVFP4 expert weights require complete 16-value blocks")
    experts, rows, depth = shape
    return Storage(
        BufferSpec((experts, rows, depth // 2), "uint8"),
        (
            BufferSpec((experts, rows, depth // 16), "uint8"),
            BufferSpec((experts,), "float32"),
            BufferSpec((1,), "float32"),
        ),
        ("scale", "amax", "denominator"),
    )


FORMAT = Format("nvfp4", layout, (("cuda", "akas.quantization.weights.nvfp4.cuda"),))
OUTPUT_ARGUMENTS = {"*": {"dequantize_weight_nvfp4": OutputABI((-1,), ("out",))}}
VALIDATIONS = {"dequantize_weight_nvfp4": validation}
IMPLEMENTATIONS = (
    Implementation(
        "dequantize_weight_nvfp4",
        "akas.quantization.weights.nvfp4.cuda",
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
