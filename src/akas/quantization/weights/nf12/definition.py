"""Lossless NF12 encoding of BF16 matrices."""

from akas.kernels.spec import Implementation
from akas.memory.state import BufferSpec
from akas.quantization.formats import Format, Storage


def layout(shape, *, escapes=1, exp_base=0, **_options):
    if len(shape) != 2 or shape[0] % 16 or shape[1] % 64:
        raise ValueError("NF12 requires a matrix with N%16 and K%64")
    rows, depth = shape
    return Storage(
        BufferSpec((rows * depth * 3 // 2,), "uint8"),
        (
            BufferSpec((max(1, escapes), 8), "int16"),
            BufferSpec((1,), "uint8"),
        ),
        ("escapes", "exp_base"),
    )


FORMAT = Format(
    "nf12",
    layout,
    (("cuda", "akas.quantization.weights.nf12.cuda"),),
)

OUTPUT_ARGUMENTS = {"*": {}}
VALIDATIONS = {}
IMPLEMENTATIONS = (
    Implementation(
        "nf12_dequantize",
        "akas.quantization.weights.nf12.cuda",
        "*",
        factory="dequantize",
        name="akas.quantization.weights.nf12",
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
