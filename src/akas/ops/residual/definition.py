"""Contracts and implementation choices for residual."""

from akas.kernels.spec import OutputABI
from akas.kernels.spec import Implementation
from akas.ops.residual.validation import validation
from akas.ops.residual.validation import bank_validation
from akas.ops.residual.validation import block_mix_rms_validation
from akas.ops.residual.validation import block_mix_validation
from akas.ops.residual.validation import scaled_residual_validation


OUTPUT_ARGUMENTS = {"reference": {"add": (-1,)}}
for _contract in ("reference", "packed", "packed-baseline", "bf16", "block-fp8"):
    OUTPUT_ARGUMENTS.setdefault(_contract, {}).update(
        {"add": OutputABI((-1,), ("out",))}
    )
VALIDATIONS = {"add": validation}
OUTPUT_ARGUMENTS["*"] = {"attention_residual": OutputABI((0, -1), ("bank", "out"))}
VALIDATIONS["attention_residual"] = bank_validation
OUTPUT_ARGUMENTS["*"]["scaled_residual"] = OutputABI((-1,), ("out",))
VALIDATIONS["scaled_residual"] = scaled_residual_validation
IMPLEMENTATIONS = (
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "packed-baseline",
        factory="add",
        name="residual.kernel",
    ),
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "packed",
        priority=0,
        factory="add",
        name="residual.kernel",
    ),
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        factory="add",
        name="residual.kernel",
    ),
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "reference",
        factory="add",
        name="residual.kernel",
    ),
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "reference",
        provider="webgpu",
        factory="add",
        name="residual.kernel",
    ),
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "bf16",
        provider="cuda",
        factory="add",
        name="residual.cuda.bf16",
    ),
    Implementation(
        "add",
        "akas.ops.residual.kernel",
        "block-fp8",
        provider="cuda",
        factory="add",
        name="residual.cuda.block_fp8",
    ),
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.residual.kernel",
        "*",
        provider=provider,
        factory=kind,
    )
    for provider in ("cuda", "webgpu")
    for kind in ("attention_residual", "scaled_residual")
)

for _kind in (
    "normalized_block_mix",
    "message_blend",
    "weighted_block_mix",
    "gated_state",
):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((-1,), ("out",))
    VALIDATIONS[_kind] = block_mix_validation
    IMPLEMENTATIONS += tuple(
        Implementation(
            _kind,
            "akas.ops.residual.kernel",
            "reference",
            provider=provider,
            factory=_kind,
        )
        for provider in ("cuda", "webgpu")
    )
IMPLEMENTATIONS += (
    Implementation(
        "normalized_block_mix",
        "akas.ops.residual.webgpu",
        "reference",
        provider="webgpu",
        priority=20,
        factory="normalized_block_mix",
    ),
)

# Fused concatenate -> normalized_block_mix -> rms decode kernel.
OUTPUT_ARGUMENTS["reference"]["block_mix_rms"] = OutputABI((-1,), ("out",))
VALIDATIONS["block_mix_rms"] = block_mix_rms_validation
IMPLEMENTATIONS += (
    Implementation(
        "block_mix_rms",
        "akas.ops.residual.kernel",
        "reference",
        factory="block_mix_rms",
    ),
)


def fuse_block_mix_rms(graph):
    """Merge normalized_block_mix -> rms into block_mix_rms.

    The fused kernel reads the residual bank and folds the outer rms, so the
    separate rms disappears. Only single-use, reference-contract windows where
    the mix output feeds exactly one rms are rewritten.
    """
    from dataclasses import replace

    calls = list(graph.calls)

    def owner(name):
        return graph.storage_owner(name)

    consumers = {}
    for i, call in enumerate(calls):
        for name in (*call.arguments, *call.bindings.values()):
            consumers.setdefault(owner(name), []).append(i)
    result, index = [], 0
    while index < len(calls):
        window = calls[index : index + 2]
        if (
            len(window) == 2
            and window[0].kind == "normalized_block_mix"
            and window[1].kind == "rms"
            and not any(call.bindings for call in window)
            and graph.contract == "reference"
        ):
            mix, rms = window
            mixed = owner(mix.arguments[-1])
            if (
                len(mix.arguments) == 3
                and len(rms.arguments) == 3
                and owner(rms.arguments[0]) == mixed
                and consumers.get(mixed, []) == [index, index + 1]
            ):
                parameters = dict(rms.parameters)
                parameters.update(
                    blocks=mix.parameters["blocks"],
                    queries=mix.parameters["queries"],
                    index=mix.parameters["index"],
                    eps=mix.parameters["eps"],
                    weight_dtype=graph.buffers[rms.arguments[1]].dtype,
                    output_dtype=graph.buffers[rms.arguments[-1]].dtype,
                )
                result.append(
                    replace(
                        rms,
                        kind="block_mix_rms",
                        parameters=parameters,
                        arguments=(
                            mix.arguments[0],
                            mix.arguments[1],
                            rms.arguments[1],
                            rms.arguments[-1],
                        ),
                    )
                )
                index += 2
                continue
        result.append(calls[index])
        index += 1
    graph.calls = result
    return graph


def lower(graph, commit, settings, *, provider, target):
    """Fold private mtp_cast staging into residual concatenate producers."""
    if set(settings) - {"fused_staging", "fused_mix_rms"}:
        raise ValueError("unknown residual policy")
    for key in ("fused_staging", "fused_mix_rms"):
        if type(settings.get(key, False)) is not bool:
            raise ValueError(f"residual {key} fusion must be a boolean")
    if provider != "cuda" or graph.contract != "reference":
        if settings.get("fused_staging") or settings.get("fused_mix_rms"):
            raise ValueError("residual fusion requires CUDA reference arithmetic")
    if settings.get("fused_staging"):
        from akas.compilation.storage import fuse_output_casts

        # concatenate emits output_dtype; head_gate and the linear/MoE producers do
        # not, so only concatenate->mtp_cast folds without touching hash-locked kernels.
        graph = fuse_output_casts(
            graph, {"concatenate": -1}, cast_kind="mtp_cast", dtype="bfloat16"
        )
    if settings.get("fused_mix_rms"):
        graph = fuse_block_mix_rms(graph)
    return graph, commit


def search_policies(graph, commit, *, provider, target):
    if provider != "cuda" or graph.contract != "reference":
        return []
    from akas.graph import Graph
    from akas.compilation.storage import fuse_output_casts

    policies = []
    staged = fuse_output_casts(
        Graph.from_metadata(graph.metadata()),
        {"concatenate": -1},
        cast_kind="mtp_cast",
        dtype="bfloat16",
    )
    if len(staged.calls) < len(graph.calls):
        policies.append({"fused_staging": True})
    mixed = fuse_block_mix_rms(Graph.from_metadata(graph.metadata()))
    if len(mixed.calls) < len(graph.calls):
        policies.append({"fused_mix_rms": True})
    return policies


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
SHARED_KERNELS = {"normalized_block_mix": "simt_normalized_block_mix"}
HIP_DIRECT_KERNELS = {}


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        if source not in ("kernel", "webgpu"):
            continue
        shared = (
            SHARED_KERNELS.get(item.factory, item.factory)
            if source == "webgpu"
            else item.factory
        )
        direct = HIP_DIRECT_KERNELS.get(item.factory) if source == "webgpu" else None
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
