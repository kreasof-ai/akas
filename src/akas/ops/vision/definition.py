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
VALIDATIONS = dict.fromkeys(_KINDS, validation)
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
