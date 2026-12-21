"""Contracts for Mamba preparation, recurrence and bidirectional joins."""

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.mamba.validation import VALIDATIONS as VALIDATIONS


OUTPUT_ARGUMENTS = {
    "reference": {
        "selective_scan": OutputABI((-1,), ("out",)),
        "mamba_reverse": OutputABI((-1,), ("out",)),
        "mamba_join": OutputABI((-1,), ("out",)),
    }
}
IMPLEMENTATIONS = tuple(
    Implementation(
        kind,
        "akas.ops.mamba.kernel",
        "reference",
        provider="webgpu",
        factory=factory,
        name=f"mamba.webgpu.{factory}",
        space=space,
        semantic_keys=("sequences", "frames", "c", "s")
        if kind == "selective_scan"
        else None,
    )
    for kind, factory, space in (
        ("selective_scan", "selective_scan", (("rows_per_block", (1, 4, 8)),)),
        ("mamba_reverse", "reverse", ()),
        ("mamba_join", "bidirectional_join", ()),
    )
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
