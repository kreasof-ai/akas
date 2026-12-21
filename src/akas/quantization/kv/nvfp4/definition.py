"""NVFP4 KV cache: packed E2M1 values and E4M3 block-16 scales."""

from akas.kernels.spec import Implementation, OutputABI
from akas.memory.state import BufferSpec
from akas.quantization.formats import Format, Storage

from .validation import validation

NAME = "nvfp4"
BLOCK = 16


def layout(shape, **_options):
    if len(shape) != 4 or shape[-1] % (2 * BLOCK):
        raise ValueError("NVFP4 KV requires [slots, heads, capacity, channels]")
    slots, heads, capacity, depth = shape
    return Storage(
        BufferSpec((slots, heads, capacity, depth // 2), "uint8"),
        (BufferSpec((slots, heads, capacity, depth // BLOCK), "uint8"),),
        ("scales",),
    )


FORMAT = Format(
    NAME,
    layout,
    (("cuda", "akas.quantization.kv.nvfp4.cuda"),),
)

OUTPUT_ARGUMENTS = {
    "*": {
        "kv_encode": OutputABI((4, 5, 6, 7), ("kc", "vc", "ks", "vs")),
        "kv_decode": OutputABI((-2, -1), ("keys", "values")),
    }
}

VALIDATIONS = {kind: validation for kind in ("kv_encode", "kv_decode")}
IMPLEMENTATIONS = (
    Implementation(
        "kv_encode",
        "akas.quantization.kv.nvfp4.cuda",
        "kv-pair",
        priority=20,
        accepts=lambda p: p.get("kv_dtype") == "nvfp4",
        factory="kv_encode",
        name="akas.quantization.kv.nvfp4",
    ),
    Implementation(
        "kv_decode",
        "akas.quantization.kv.nvfp4.cuda",
        "kv-pair",
        priority=20,
        accepts=lambda p: p.get("kv_dtype") == "nvfp4",
        factory="kv_decode",
        name="akas.quantization.kv.nvfp4",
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
