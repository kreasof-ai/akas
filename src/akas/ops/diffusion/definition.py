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
OUTPUT_ARGUMENTS["bf16"] = {
    kind: _KINDS[kind]
    for kind in ("diffusion_attention", "diffusion_rope", "gelu_tanh")
}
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
) + tuple(
    Implementation(
        kind,
        "akas.ops.diffusion.kernel",
        "bf16",
        provider="cuda",
        factory=kind,
        name=f"diffusion.cuda.bf16.{kind}",
    )
    for kind in ("diffusion_attention", "diffusion_rope", "gelu_tanh")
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
