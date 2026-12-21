"""Contracts and implementation choices for convolution."""

from akas.kernels.spec import Implementation
from akas.ops.convolution.validation import validation
from akas.ops.convolution.validation import SHORT_CONV_VALIDATIONS

OUTPUT_ARGUMENTS = {"reference": {"conv": (2, 3)}}
VALIDATIONS = {"conv": validation}


def lower(graph, commit, settings, *, provider, target):
    if (
        set(settings) - {"fused_staging"}
        or type(settings.get("fused_staging", False)) is not bool
    ):
        raise ValueError("unknown convolution staging policy")
    if settings.get("fused_staging"):
        if provider != "cuda" or graph.contract != "reference":
            raise ValueError(
                "convolution staging fusion currently requires CUDA reference arithmetic"
            )
        from akas.compilation.storage import fuse_output_casts

        graph = fuse_output_casts(
            graph, {"conv": 3}, cast_kind="linear_half_input", dtype="float16"
        )
    return graph, commit


def search_policies(graph, commit, *, provider, target):
    if (
        provider == "cuda"
        and graph.contract == "reference"
        and target == "sm_90a"
        and any(call.kind == "conv" for call in graph.calls)
    ):
        return [{"fused_staging": True}]
    return []


IMPLEMENTATIONS = (
    Implementation(
        "conv",
        "akas.ops.convolution.cuda",
        "reference",
        factory="parallel_prefill",
        name="convolution.cuda.parallel_prefill",
        priority=20,
        targets=("sm_89", "sm_90a"),
        accepts=lambda p: (
            p.get("chunk", 1) >= 32
            and p["c"] >= 128
            and (p.get("time_tile", p["chunk"]) + 3 * p.get("length", 3) - 2)
            * p.get("columns", 8 if p["chunk"] >= 128 else 16)
            * 4
            <= 90000
        ),
        space=(
            ("columns", (8, 16, 32, 64, 128)),
            ("threads", (256, 128)),
            ("time_tile", (32, 64, 128, 256, 512, 2048)),
        ),
    ),
    Implementation(
        "conv",
        "akas.ops.convolution.kernel",
        "packed-baseline",
        factory="convolution_flat",
        name="convolution.cuda.packed_baseline",
    ),
    Implementation(
        "conv",
        "akas.ops.convolution.kernel",
        "packed",
        priority=0,
        factory="convolution_flat",
        name="convolution.cuda.packed_baseline",
    ),
    Implementation(
        "conv",
        "akas.ops.convolution.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        factory="convolution_flat",
        name="convolution.cuda.packed_baseline",
    ),
    Implementation(
        "conv",
        "akas.ops.convolution.kernel",
        "reference",
        factory="convolution",
        name="convolution.reference",
    ),
    Implementation(
        "conv",
        "akas.ops.convolution.kernel",
        "reference",
        provider="webgpu",
        factory="convolution",
        name="convolution.reference",
    ),
)


from akas.kernels.spec import OutputABI
from akas.ops.convolution.validation import verification_validation

OUTPUT_ARGUMENTS["reference"].update(
    {
        "conv_verify": OutputABI((3, 4), ("journal", "out")),
        "conv_commit_prefix": OutputABI((0,), ("state",)),
    }
)
VALIDATIONS.update(
    {kind: verification_validation for kind in ("conv_verify", "conv_commit_prefix")}
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.convolution.kernel",
        "reference",
        provider=provider,
        factory=factory,
        name=f"convolution.{factory}",
    )
    for provider in ("cuda", "webgpu")
    for kind, factory in (("conv_verify", "verify"), ("conv_commit_prefix", "commit"))
)


def commit_histories(graph, commit):
    """Compose each convolution journal's accepted-prefix commit into a model phase."""
    for call in graph.calls:
        if call.kind != "conv_verify":
            continue
        fields = (
            dict(call.bindings)
            if call.bindings
            else dict(
                zip(("x", "w", "state", "journal", "out", "enabled"), call.arguments)
            )
        )
        commit(
            "conv_commit_prefix",
            call.parameters,
            state=commit.buffers[fields["state"]],
            journal=commit.buffers[fields["journal"]],
            accepted=commit.buffers[fields["enabled"]],
        )


from akas.ops.convolution.validation import (
    causal_depthwise_validation,
    image_patches_validation,
    image_projection_validation,
)

OUTPUT_ARGUMENTS.setdefault("reference", {})["image_patches"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["image_patches"] = image_patches_validation
OUTPUT_ARGUMENTS["reference"]["implicit_half_conv2d"] = OutputABI((-1,), ("out",))
VALIDATIONS["implicit_half_conv2d"] = image_projection_validation
IMPLEMENTATIONS += (
    Implementation(
        "implicit_half_conv2d",
        "akas.ops.convolution.webgpu",
        "reference",
        provider="webgpu",
        factory="implicit_half_conv2d",
        space=(("layout", (0, 1, 2)), ("half_k", (16, 32))),
    ),
)
for _image_kind in ("image_patches_half", "single_channel_conv2d"):
    OUTPUT_ARGUMENTS["reference"][_image_kind] = OutputABI((-1,), ("out",))
    VALIDATIONS[_image_kind] = image_projection_validation
    IMPLEMENTATIONS += (
        Implementation(
            _image_kind,
            "akas.ops.convolution.webgpu",
            "reference",
            provider="webgpu",
            factory=_image_kind,
            space=(("sites", (4, 2, 8, 1)),)
            if _image_kind == "single_channel_conv2d"
            else (),
        ),
    )
IMPLEMENTATIONS += tuple(
    Implementation(
        "image_patches",
        "akas.ops.convolution.kernel",
        "reference",
        provider=provider,
        factory="image_patches",
    )
    for provider in ("cuda", "webgpu")
)

OUTPUT_ARGUMENTS.setdefault("reference", {})["causal_depthwise"] = OutputABI(
    (-1,), ("out",)
)
OUTPUT_ARGUMENTS["reference"]["causal_depthwise_sequences"] = OutputABI((-1,), ("out",))
VALIDATIONS["causal_depthwise_sequences"] = causal_depthwise_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        "causal_depthwise_sequences",
        "akas.ops.convolution.kernel",
        "reference",
        provider=provider,
        factory="causal_depthwise_sequences",
    )
    for provider in ("cuda", "webgpu")
)
VALIDATIONS["causal_depthwise"] = causal_depthwise_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        "causal_depthwise",
        "akas.ops.convolution.kernel",
        "reference",
        provider=provider,
        factory="causal_depthwise",
    )
    for provider in ("cuda", "webgpu")
)

from akas.ops.convolution.validation import (
    causal_depthwise_state_validation,
    istft_stream_validation,
)

OUTPUT_ARGUMENTS["reference"].update(
    {
        "causal_depthwise_state": OutputABI((3, -1), ("state", "out")),
        "istft_polar": OutputABI((-2, -1), ("spec0", "spec1")),
        "istft_ola": OutputABI((-2, -1), ("cat0", "cat1")),
        "istft_mix_commit": OutputABI((3, -1), ("state", "mid")),
        "sinc_resample_limit": OutputABI((-1,), ("pcm",)),
        "sinc_resample_commit": OutputABI((1,), ("rs_state",)),
    }
)
VALIDATIONS["causal_depthwise_state"] = causal_depthwise_state_validation
for _istft_kind in (
    "istft_polar",
    "istft_ola",
    "istft_mix_commit",
    "sinc_resample_limit",
    "sinc_resample_commit",
):
    VALIDATIONS[_istft_kind] = istft_stream_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.convolution.kernel",
        "reference",
        provider=provider,
        factory=kind,
    )
    for provider in ("cuda", "webgpu")
    for kind in (
        "causal_depthwise_state",
        "istft_polar",
        "istft_ola",
        "istft_mix_commit",
        "sinc_resample_limit",
        "sinc_resample_commit",
    )
)

VALIDATIONS.update(SHORT_CONV_VALIDATIONS)
for _kind, _history in (("residual_short_conv", 2), ("dynamic_residual_short_conv", 3)):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((_history, -1), ("history", "out"))
    IMPLEMENTATIONS += (
        Implementation(
            _kind,
            "akas.ops.convolution.kernel",
            "reference",
            factory="residual_short_conv",
        ),
        Implementation(
            _kind,
            "akas.ops.convolution.webgpu",
            "reference",
            provider="webgpu",
            factory="residual_short_conv",
            priority=20,
        ),
    )

for _kind, _history in (
    ("residual_short_conv_verify", 2),
    ("dynamic_residual_short_conv_verify", 3),
):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI(
        (_history, -2, -1), ("history", "out", "journal")
    )
    IMPLEMENTATIONS += (
        Implementation(
            _kind,
            "akas.ops.convolution.kernel",
            "reference",
            factory="residual_short_conv_verify",
        ),
    )

OUTPUT_ARGUMENTS["reference"]["residual_short_conv_commit"] = OutputABI(
    (-1,), ("state",)
)
IMPLEMENTATIONS += (
    Implementation(
        "residual_short_conv_commit",
        "akas.ops.convolution.kernel",
        "reference",
        factory="residual_short_conv_commit",
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "residual_short_conv",
        "akas.ops.convolution.cuda",
        "reference",
        factory="tiled_residual_short_conv",
        priority=9,
        accepts=lambda p: not p["dynamic"] and p["chunk"] >= max(p["taps"] - 1, 8),
        space=(("time_tile", (8, 16)),),
    ),
)


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
SHARED_KERNELS = {"residual_short_conv": "simt_residual_short_conv"}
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
