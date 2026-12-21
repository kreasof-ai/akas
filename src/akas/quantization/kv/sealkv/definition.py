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


def checkpoint_ranges(plane, shape, capacity, position):
    """Live byte ranges in a slot-major K4V4 plane, in physical order."""
    fields = geometry(capacity)
    # Writing token 384 seals the first 16 rows. The header can lag on a
    # padded launch, so derive the extent from the committed token count.
    sealed = sealed_tokens(position)
    blocks = sealed // BLOCK
    if plane in ("kc", "vc"):
        stride = max(1, fields["sealed"]) * (DEPTH // 2)
        expected = (max(1, fields["sealed"]), DEPTH // 2)
        spans = ((0, sealed * (DEPTH // 2)),)
    elif plane in ("ks", "vs"):
        stride = fields["stride"]
        expected = (stride,)
        # Header, occupied BF16 sink/ring, and live scales are contiguous.
        dense = min(position, SINK + WINDOW)
        spans = (
            (0, HEADER + dense * DEPTH * 2 + sealed * 2),
            (fields["means"], blocks * MEAN_RECORD),
            (fields["flags"], blocks),
        )
    else:
        raise ValueError("unknown SealKV checkpoint plane")
    if shape[1:] != expected or not 0 <= position <= capacity:
        raise ValueError("SealKV checkpoint geometry mismatch")
    return tuple(
        (head * stride + offset, size)
        for head in range(shape[0])
        for offset, size in spans
        if size
    )


def snapshot_ranges(plane, shape, capacity, position, *, previous=None):
    """Split a live plane into private state or a new immutable extent.

    With no previous position, return the mutable header and physical ring.
    Otherwise include only newly committed sink rows and sealed records.
    """
    checkpoint_ranges(plane, shape, capacity, position)
    fields = geometry(capacity)
    if previous is not None and not 0 <= previous <= position:
        raise ValueError("invalid SealKV checkpoint predecessor")
    if plane in ("kc", "vc"):
        if previous is None:
            return ()
        stride = max(1, fields["sealed"]) * (DEPTH // 2)
        start = sealed_tokens(previous)
        spans = (
            (start * (DEPTH // 2), (sealed_tokens(position) - start) * (DEPTH // 2)),
        )
    else:
        stride = fields["stride"]
        if previous is None:
            spans = (
                (0, HEADER),
                (fields["window"], min(WINDOW, max(0, position - SINK)) * DEPTH * 2),
            )
        else:
            start = sealed_tokens(previous)
            new = sealed_tokens(position) - start
            sink = min(SINK, previous)
            spans = (
                (
                    fields["sink"] + sink * DEPTH * 2,
                    (min(position, SINK) - sink) * DEPTH * 2,
                ),
                (fields["scales"] + start * 2, new * 2),
                (
                    fields["means"] + start // BLOCK * MEAN_RECORD,
                    new // BLOCK * MEAN_RECORD,
                ),
                (fields["flags"] + start // BLOCK, new // BLOCK),
            )
    return tuple(
        (head * stride + offset, size)
        for head in range(shape[0])
        for offset, size in spans
        if size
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


def _cache_attention(p):
    return p.get("kv_dtype") == NAME and not any(
        p.get(mode) for mode in ("mixed_prefill", "dense_prefill", "staged_mixed")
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
        accepts=_cache_attention,
        factory="attention",
        name="akas.quantization.kv.sealkv.attention",
    ),
    Implementation(
        "attention",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=40,
        accepts=_cache_attention,
        factory="attention_blocked",
        name="akas.quantization.kv.sealkv.attention_blocked",
    ),
    Implementation(
        "sealkv_stage",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        accepts=lambda p: p.get("kv_dtype") == NAME and p["capacity"] % 512 == 0,
        defaults=(("stage_rows", 32),),
        space=(("stage_rows", (32, 64, 16)),),
        factory="stage",
        name="akas.quantization.kv.sealkv.stage",
    ),
    Implementation(
        "attention",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=80,
        accepts=lambda p: p.get("kv_dtype") == NAME and p.get("staged_mixed", False),
        defaults=(("query_rows", 128), ("key_rows", 64), ("stages", 2)),
        space=(("query_rows", (128, 64)), ("key_rows", (64, 128)), ("stages", (2, 1))),
        factory="attention_staged",
        name="akas.quantization.kv.sealkv.attention_staged",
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
        defaults=(("query_rows", 16), ("key_rows", 64), ("threads", 128)),
        space=(
            ("query_rows", (16, 32)),
            ("key_rows", (64, 32)),
            ("threads", (128, 256)),
        ),
        factory="attention_dense",
        name="akas.quantization.kv.sealkv.attention_dense",
    ),
    Implementation(
        "attention_partial",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        # Start with FP32 accumulation. Reduced-precision MMA must pass the
        # full-context oracle before it can replace this baseline.
        priority=70,
        accepts=lambda p: (
            p.get("kv_dtype") == NAME and p["h"] // p["kh"] in (1, 2, 4, 8)
        ),
        factory="attention_partial",
        name="akas.quantization.kv.sealkv.attention_partial",
    ),
    Implementation(
        "attention_partial",
        "akas.quantization.kv.sealkv.cuda",
        "reference",
        priority=60,
        defaults=(("key_rows", 64), ("stages", 2)),
        # Decode uses a serial tile loop. Keep the legacy stages axis readable
        # for archived profiles, but don't search identical stage variants.
        # The independent oracle uses fixed 32-key blocks for both tile sizes.
        space=(("key_rows", (64, 128)), ("stages", (2,))),
        accepts=lambda p: p.get("kv_dtype") == NAME,
        factory="attention_mma",
        name="akas.quantization.kv.sealkv.attention_mma",
    ),
)

OUTPUT_ARGUMENTS = {"*": {"rht": OutputABI((-1,), ("out",))}}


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
