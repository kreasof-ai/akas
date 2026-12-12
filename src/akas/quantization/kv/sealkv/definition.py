"""SealKV K4V4 storage: RHT, INT4 block means and CPTC-4 residual codes.

Each attention head keeps a 128-token BF16 sink and a 256-token BF16 ring window.
Complete 16-token blocks older than the window are sealed in the rotated basis:
an INT4 per-channel block mean (one BF16 scale per block), a per-token BF16
residual scale, and a 4-bit CPTC trellis symbol stream over the shared L=10
codebook.  The payload is 4.41 bits/value at head dimension 128, including
scales and mean records.
"""

from akas.kernels.spec import Implementation, OutputABI
from akas.memory.state import BufferSpec
from akas.quantization.formats import Format, Storage

NAME = "sealkv"
DEPTH = 64
BLOCK = 16
SINK = 128
WINDOW = 256
HEADER = 16
MEAN_RECORD = 72  # 64 INT4 mean bytes + 2 BF16 scale bytes + 6 padding bytes


def sealed_tokens(capacity, depth=DEPTH):
    """Sealed middle capacity, a whole number of 16-token blocks."""
    if capacity <= SINK + WINDOW:
        return 0
    available = capacity - SINK - WINDOW
    return (available + BLOCK - 1) // BLOCK * BLOCK


def geometry(capacity, depth=DEPTH):
    """Byte offsets of the per-(slot, head) metadata regions."""
    sealed = sealed_tokens(capacity, depth)
    sink = HEADER
    window = sink + SINK * depth * 2
    scales = window + WINDOW * depth * 2
    means = scales + sealed * 2
    blocks = sealed // BLOCK
    flags = means + blocks * MEAN_RECORD
    stride = flags + max(1, blocks)
    return dict(
        sealed=sealed,
        sink=sink,
        window=window,
        scales=scales,
        means=means,
        flags=flags,
        stride=stride,
    )


def layout(shape):
    if len(shape) != 4:
        raise ValueError("SealKV KV requires [slots, heads, capacity, channels]")
    slots, heads, capacity, depth = shape
    if depth != DEPTH:
        raise ValueError("SealKV K4V4 requires 64-channel attention heads")
    fields = geometry(capacity, depth)
    return Storage(
        BufferSpec((slots, heads, max(1, fields["sealed"]), depth // 2), "uint8"),
        (BufferSpec((slots, heads, fields["stride"]), "uint8"),),
        ("metadata",),
    )


FORMAT = Format(
    NAME,
    layout,
    (("cuda", "akas.quantization.kv.sealkv.cuda"),),
)


IMPLEMENTATIONS = (
    Implementation(
        "rht",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        accepts=lambda p: p.get("d") == DEPTH,
        factory="rht",
        name="akas.quantization.kv.sealkv.rht",
    ),
    Implementation(
        "cache_write",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=30,
        accepts=lambda p: p.get("kv_dtype") == NAME,
        factory="cache_write",
        name="akas.quantization.kv.sealkv.cache_write",
    ),
    Implementation(
        "seal",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=30,
        accepts=lambda p: (
            p.get("kv_dtype") == NAME
            and (p.get("chunk", 1) > WINDOW or p.get("chunk", 1) == 1)
        ),
        defaults=(("seal_warps", 4), ("seal_min_blocks", 1)),
        space=(("seal_warps", (4, 8, 16)), ("seal_min_blocks", (1, 2))),
        factory="seal",
        name="akas.quantization.kv.sealkv.seal",
    ),
    Implementation(
        "attention",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=50,
        accepts=lambda p: p.get("kv_dtype") == NAME,
        factory="attention",
        name="akas.quantization.kv.sealkv.attention",
    ),
    Implementation(
        "attention",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=40,
        accepts=lambda p: p.get("kv_dtype") == NAME,
        factory="attention_blocked",
        name="akas.quantization.kv.sealkv.attention_blocked",
    ),
    Implementation(
        "attention",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=70,
        accepts=lambda p: p.get("kv_dtype") == NAME and p.get("mixed_prefill", False),
        defaults=(("query_rows", 16), ("key_rows", 64), ("threads", 128)),
        space=(
            ("query_rows", (8, 16, 32)),
            ("key_rows", (32, 64)),
            ("threads", (128, 256)),
        ),
        factory="attention_mixed",
        name="akas.quantization.kv.sealkv.attention_mixed",
    ),
    Implementation(
        "attention",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=80,
        accepts=lambda p: p.get("kv_dtype") == NAME and p.get("dense_prefill", False),
        factory="attention_dense",
        name="akas.quantization.kv.sealkv.attention_dense",
    ),
    Implementation(
        "attention_partial",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=50,
        accepts=lambda p: p.get("kv_dtype") == NAME,
        factory="attention_partial",
        name="akas.quantization.kv.sealkv.attention_partial",
    ),
    Implementation(
        "attention_partial",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=60,
        defaults=(("key_rows", 64), ("stages", 2)),
        space=(("key_rows", (64, 128)), ("stages", (1, 2))),
        reference_keys=("key_rows",),
        accepts=lambda p: p.get("kv_dtype") == NAME,
        factory="attention_mma",
        name="akas.quantization.kv.sealkv.attention_mma",
    ),
)

OUTPUT_ARGUMENTS = {"*": {"rht": OutputABI((-1,), ("out",))}}
