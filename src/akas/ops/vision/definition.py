"""Provider-independent vision operation contracts."""

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.vision.validation import validation


_KINDS = (
    "vision_reindex",
    "vision_concat",
    "vision_unary",
    "vision_resize",
    "vision_depthwise",
    "vision_rotary",
    "vision_reduce",
    "vision_gather",
    "vision_topk",
    "vision_topk_reference",
    "vision_topstats",
    "vision_expectation",
    "vision_expectation_reference",
    "vision_deformable",
    "vision_deformable_scaled",
    "vision_deformable_reference",
    "vision_sample",
    "vision_pose_position",
    "vision_refine_boxes",
    "vision_broadcast_binary",
    "vision_scaled_residual",
)
OUTPUT_ARGUMENTS = {"reference": {kind: OutputABI((-1,), ("out",)) for kind in _KINDS}}
OUTPUT_ARGUMENTS["reference"]["vision_topk_reference"] = OutputABI(
    (-4, -3, -2, -1), ("out", "ids", "work", "stack")
)
OUTPUT_ARGUMENTS["bf16"] = {
    kind: OutputABI((-1,), ("out",)) for kind in ("vision_reindex", "vision_concat")
}
OUTPUT_ARGUMENTS["bf16"]["vision_attention"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["bf16"]["vision_rgb_patches"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["bf16"]["vision_qkv_rotary_bias"] = OutputABI(
    (-3, -2, -1), ("q", "k", "v")
)
OUTPUT_ARGUMENTS["bf16"]["vision_bias_gelu_bf16"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["block-fp8"] = {
    kind: OutputABI((-1,), ("out",)) for kind in ("vision_reindex", "vision_concat")
}
OUTPUT_ARGUMENTS["block-fp8"]["vision_attention"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["block-fp8"]["vision_qkv_rotary_bias"] = OutputABI(
    (-3, -2, -1), ("q", "k", "v")
)
OUTPUT_ARGUMENTS["block-fp8"]["vision_bias_gelu_bf16"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["block-fp8"]["vision_bias_add"] = OutputABI((-1,), ("out",))
VALIDATIONS = dict.fromkeys(_KINDS, validation)
VALIDATIONS["vision_rgb_patches"] = validation
VALIDATIONS["vision_attention"] = validation
VALIDATIONS["vision_qkv_rotary_bias"] = validation
VALIDATIONS["vision_bias_gelu_bf16"] = validation
VALIDATIONS["vision_bias_add"] = validation
OUTPUT_ARGUMENTS["block-fp8"]["vision_linear_residual"] = OutputABI((-1,), ("out",))
VALIDATIONS["vision_linear_residual"] = validation
IMPLEMENTATIONS = tuple(
    Implementation(
        kind,
        "akas.ops.vision.kernel",
        "reference",
        factory=kind.removeprefix("vision_"),
        provider=provider,
        space=(("threads", (64, 128, 256)),)
        if kind
        in (
            "vision_broadcast_binary",
            "vision_scaled_residual",
            "vision_deformable_scaled",
            "vision_deformable_reference",
        )
        else (),
    )
    for provider in ("cuda", "webgpu")
    for kind in _KINDS
)
OUTPUT_ARGUMENTS["reference"]["vision_qkv_rotary"] = OutputABI(
    (-3, -2, -1), ("q", "k", "v")
)
VALIDATIONS["vision_qkv_rotary"] = validation
IMPLEMENTATIONS += tuple(
    Implementation(
        "vision_qkv_rotary",
        "akas.ops.vision.kernel",
        "reference",
        factory="qkv_rotary",
        provider=provider,
        space=(("threads", (128, 256, 64)),),
    )
    for provider in ("cuda", "webgpu")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.vision.kernel",
        "bf16",
        provider="cuda",
        factory=kind.removeprefix("vision_"),
        name=f"vision.bf16.{kind}",
    )
    for kind in ("vision_reindex", "vision_concat")
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.vision.kernel",
        "block-fp8",
        provider="cuda",
        factory=kind.removeprefix("vision_"),
        name=f"vision.block_fp8.{kind}",
    )
    for kind in ("vision_reindex", "vision_concat")
)

IMPLEMENTATIONS += (
    Implementation(
        "vision_rgb_patches",
        "akas.ops.vision.cuda",
        "bf16",
        factory="rgb_patches",
        name="vision.cuda.rgb_patches",
        space=(("threads", (64, 128, 256)),),
    ),
    Implementation(
        "vision_linear_residual",
        "akas.ops.vision.cuda",
        "block-fp8",
        factory="projected_bias",
        name="vision.cuda.linear_residual",
        space=(
            (
                "tile",
                (
                    (128, 128, 32, 3),
                    (128, 64, 64, 2),
                    (64, 128, 64, 2),
                    (128, 128, 64, 2),
                    (128, 128, 32, 4),
                ),
            ),
        ),
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "vision_attention",
        "akas.ops.vision.cuda",
        "block-fp8",
        factory="aligned_attention",
        name="vision.cuda.aligned_attention",
        priority=0,
        accepts=lambda p: p["d"] == 64 and p["r"] % 128 == 0,
        space=(
            (
                "tile",
                ((128, 64, 2), (128, 64, 1), (64, 64, 2), (64, 128, 2), (128, 32, 2)),
            ),
        ),
    ),
    Implementation(
        "vision_attention",
        "akas.ops.vision.kernel",
        "bf16",
        provider="cuda",
        factory="attention",
        defaults=(("block_m", 128), ("block_k", 32), ("threads", 128)),
        semantic_keys=("r", "rows", "heads", "d", "padded_depth"),
        space=(
            ("block_m", (64, 128)),
            ("block_k", (32, 64)),
            ("threads", (128, 256)),
        ),
        name="vision.bf16.attention",
    ),
    Implementation(
        "vision_attention",
        "akas.ops.vision.kernel",
        "block-fp8",
        provider="cuda",
        factory="attention",
        defaults=(("block_m", 128), ("block_k", 32), ("threads", 128)),
        semantic_keys=("r", "rows", "heads", "d", "padded_depth"),
        space=(
            ("block_m", (64, 128)),
            ("block_k", (32, 64)),
            ("threads", (128, 256)),
        ),
        name="vision.block_fp8.attention",
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "vision_qkv_rotary_bias",
        "akas.ops.vision.kernel",
        "bf16",
        provider="cuda",
        factory="qkv_rotary_bias",
        name="vision.bf16.qkv_rotary_bias",
    ),
    Implementation(
        "vision_bias_gelu_bf16",
        "akas.ops.vision.kernel",
        "bf16",
        provider="cuda",
        factory="bias_gelu_bf16",
        name="vision.bf16.bias_gelu",
    ),
    Implementation(
        "vision_bias_add",
        "akas.ops.vision.kernel",
        "bf16",
        provider="cuda",
        factory="bias_add",
        name="vision.bf16.bias_add",
    ),
    Implementation(
        "vision_qkv_rotary_bias",
        "akas.ops.vision.kernel",
        "block-fp8",
        provider="cuda",
        factory="qkv_rotary_bias",
        name="vision.block_fp8.qkv_rotary_bias",
    ),
    Implementation(
        "vision_bias_gelu_bf16",
        "akas.ops.vision.kernel",
        "block-fp8",
        provider="cuda",
        factory="bias_gelu_bf16",
        name="vision.block_fp8.bias_gelu",
    ),
    Implementation(
        "vision_bias_add",
        "akas.ops.vision.kernel",
        "block-fp8",
        provider="cuda",
        factory="bias_add",
        name="vision.block_fp8.bias_add",
    ),
)


# HIP reuses the portable WebGPU implementation contracts. Registration keeps
# provider-specific routing and schedule identities while Tensor's shared SIMT
# lowering owns code generation.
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
        shared = SHARED_KERNELS.get(item.factory, item.factory)
        direct = HIP_DIRECT_KERNELS.get(item.factory)
        factory = f"_kernel_{shared}" if direct is None else direct
        defaults = item.defaults
        if item.factory == "unary":
            defaults = defaults + (("silu_reciprocal", True),)
        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
                defaults=defaults,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += _hip_implementations()
