"""Contracts and implementation choices for diffusion primitives."""

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.diffusion.validation import VALIDATIONS as VALIDATIONS

_KINDS = {
    "conv2d": OutputABI((-1,), ("out",)),
    "group_norm": OutputABI((-1,), ("out",)),
    "diffusion_attention": OutputABI((-1,), ("out",)),
    "diffusion_rope": OutputABI((-1,), ("out",)),
    "modulate_indexed": OutputABI((-1,), ("out",)),
    "gated_add_indexed": OutputABI((-1,), ("out",)),
    "timestep_embedding": OutputABI((-1,), ("out",)),
    "gelu_tanh": OutputABI((-1,), ("out",)),
    "situ": OutputABI((-1,), ("out",)),
    "pixel_shuffle": OutputABI((-1,), ("out",)),
    "dup_up": OutputABI((-1,), ("out",)),
}
OUTPUT_ARGUMENTS = {"reference": _KINDS}
IMPLEMENTATIONS = tuple(
    Implementation(
        kind,
        "akas.ops.diffusion.kernel",
        "reference",
        provider="cuda",
        factory=kind,
        name=f"diffusion.cuda.{kind}",
    )
    for kind in _KINDS
)
