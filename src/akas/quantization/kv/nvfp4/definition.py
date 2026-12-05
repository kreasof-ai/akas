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
