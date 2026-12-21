"""Contracts and implementation choices for indexing."""

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.indexing.validation import validation, feature_validation

OUTPUT_ARGUMENTS = {}
VALIDATIONS = {"clear_rows": validation, "clear_rows_tiled": validation}
IMPLEMENTATIONS = (
    Implementation(
        "clear_rows",
        "akas.ops.indexing.kernel",
        "state",
        space=(("threads", (64, 128, 256)),),
        factory="clear_rows",
        name="indexing.rows",
    ),
    Implementation(
        "clear_rows",
        "akas.ops.indexing.kernel",
        "state",
        provider="webgpu",
        space=(("threads", (64, 128, 256)),),
        factory="clear_rows",
        name="indexing.rows",
    ),
    Implementation(
        "clear_rows_tiled",
        "akas.ops.indexing.kernel",
        "state",
        factory="clear_rows_tiled",
        name="indexing.rows_tiled",
    ),
    Implementation(
        "clear_rows_tiled",
        "akas.ops.indexing.kernel",
        "state",
        provider="webgpu",
        factory="clear_rows_tiled",
        name="indexing.rows_tiled",
    ),
)


OUTPUT_ARGUMENTS["reference"] = {
    kind: (-1,) for kind in ("select_token", "concatenate", "replace_token")
}
VALIDATIONS.update(
    {
        kind: feature_validation
        for kind in ("select_token", "concatenate", "replace_token")
    }
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.indexing.kernel",
        "reference",
        provider=provider,
        factory=kind,
        name="indexing." + kind,
        accepts=(lambda p: "output_dtype" not in p) if kind == "concatenate" else None,
    )
    for provider in ("cuda", "webgpu")
    for kind in ("select_token", "concatenate", "replace_token")
)
IMPLEMENTATIONS += (
    Implementation(
        "concatenate",
        "akas.ops.indexing.cuda",
        "reference",
        factory="concatenate_bf16",
        priority=9,
        accepts=lambda p: p.get("output_dtype") == "bfloat16",
        semantic_keys=("r", "left", "right", "output_dtype"),
    ),
)
from akas.ops.indexing.validation import interleave_validation

OUTPUT_ARGUMENTS.setdefault("reference", {})["interleave_rows"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["interleave_rows"] = interleave_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        "interleave_rows",
        "akas.ops.indexing.kernel",
        "reference",
        provider=provider,
        factory="interleave_rows",
    )
    for provider in ("cuda", "webgpu")
)

OUTPUT_ARGUMENTS["reference"]["slice_columns"] = OutputABI((-1,), ("out",))
VALIDATIONS["slice_columns"] = feature_validation
IMPLEMENTATIONS += (
    Implementation(
        "slice_columns",
        "akas.ops.indexing.kernel",
        "reference",
        factory="slice_columns",
    ),
)

OUTPUT_ARGUMENTS["reference"]["slice_rows"] = OutputABI((-1,), ("out",))
VALIDATIONS["slice_rows"] = feature_validation
IMPLEMENTATIONS += (
    Implementation(
        "slice_rows",
        "akas.ops.indexing.kernel",
        "reference",
        factory="slice_rows",
    ),
)

OUTPUT_ARGUMENTS["reference"]["zeros"] = OutputABI((-1,), ("out",))
VALIDATIONS["zeros"] = feature_validation
IMPLEMENTATIONS += (
    Implementation(
        "zeros",
        "akas.ops.indexing.kernel",
        "reference",
        factory="zeros",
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
