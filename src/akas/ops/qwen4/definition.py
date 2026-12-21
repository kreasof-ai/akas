"""Contracts and CUDA bindings for Qwen4-specific hybrid operations."""

from collections import Counter

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.qwen4.validation import VALIDATIONS as VALIDATIONS


def lower(graph, commit, settings, *, provider, target):
    """Fuse adjacent hyper-connection stages while keeping observable buffers."""
    if (
        set(settings) - {"fuse_hyper"}
        or type(settings.get("fuse_hyper", False)) is not bool
    ):
        raise ValueError("invalid Qwen4 fusion policy")
    if not settings.get("fuse_hyper"):
        return graph, commit
    if provider != "cuda" or graph.contract != "block-fp8":
        raise ValueError(
            "Qwen4 hyper-connection fusion requires the CUDA block-FP8 contract"
        )

    calls = tuple(graph.calls)
    candidates = {}
    for index, (producer, consumer) in enumerate(zip(calls, calls[1:])):
        match = _hyper_pair(producer, consumer)
        if match is not None:
            candidates[index] = match
    uses = Counter(
        graph.storage_owner(name)
        for call in calls
        for name in (*call.arguments, *call.bindings.values())
    )
    paired = Counter(temp for _, _, _, temp in candidates.values() if temp is not None)
    exposed = {graph.storage_owner(name) for name in graph.exposed_buffers()}
    private = {
        name
        for name, count in paired.items()
        if name not in exposed and uses[name] == 2 * count
    }
    index = 0
    rewritten = []
    recorder = graph.record_pass()
    while index < len(calls):
        match = candidates.get(index)
        if match is None or (match[3] is not None and match[3] not in private):
            rewritten.append(calls[index])
            index += 1
            continue
        kind, params, arguments, _ = match
        rewritten.append(
            recorder(kind, params, *arguments, label=calls[index + 1].label)
        )
        index += 2
    graph.replace_calls(rewritten)
    return graph, commit


def _arguments(call, names):
    return (
        tuple(call.bindings[name] for name in names)
        if call.bindings
        else call.arguments
    )


def _hyper_pair(producer, consumer):
    p, q = producer.parameters, consumer.parameters
    if (
        producer.kind == "bf16_linear"
        and consumer.kind == "hyper_mix"
        and producer.label is None
        and q["r"] == p["r"]
        and p["k"] % 64 == 0
        and (q["r"] > 4 or p["k"] % 256 == 0)
        and q["width"] % 64 == 0
        and q["width"] * q["count"] == p["o"]
    ):
        x, w, product = _arguments(producer, ("x", "w", "out"))
        normed, up, out = _arguments(consumer, ("normed", "up", "out"))
        if up == product:
            return "hyper_project_mix", {**q, "k": p["k"]}, (normed, x, w, out), up
    if (
        producer.kind == "hyper_update"
        and consumer.kind == "group_rms"
        and producer.label is None
        and (p["r"], p["width"], p["count"]) == (q["r"], q["width"], q["groups"])
    ):
        hyper, block, injection, residual = _arguments(
            producer, ("hyper", "block", "injection", "out")
        )
        x, w, normed = _arguments(consumer, ("x", "w", "out"))
        if x == residual:
            return (
                "hyper_update_norm",
                {
                    "injection_width": p["count"],
                    "injection_offset": 0,
                    **p,
                    "eps": q["eps"],
                },
                (hyper, block, injection, w, residual, normed),
                None,
            )
    return None


OUTPUT_ARGUMENTS = {
    "block-fp8": {
        "group_rms": OutputABI((-1,), ("out",)),
        "hyper_mix": OutputABI((-1,), ("out",)),
        "hyper_update": OutputABI((-1,), ("out",)),
        "hyper_project_mix": OutputABI((-1,), ("out",)),
        "hyper_update_norm": OutputABI((-2, -1), ("out", "normed")),
        "ngram_context": OutputABI((-2, -1), ("state", "context")),
        "ple_embed": OutputABI((-1,), ("out",)),
        "ple_gate": OutputABI((-2, -1), ("gated", "conv_input")),
        "ple_conv": OutputABI((-2, -1), ("state", "out")),
        "qsa_qk": OutputABI((-2, -1), ("query", "key")),
        "qsa_compress": OutputABI((-1,), ("compressed",)),
        "qsa_tail": OutputABI((-1,), ("tail",)),
        "qsa_select": OutputABI((-1,), ("indices",)),
        "qsa_score": OutputABI((-1,), ("scores",)),
        "qsa_select_scores": OutputABI((-1,), ("indices",)),
        "qsa_attention": OutputABI((-1,), ("out",)),
        "qsa_partial": OutputABI((-2, -1), ("partial", "stats")),
        "qsa_merge": OutputABI((-1,), ("out",)),
        "gather_position": OutputABI((-1,), ("out",)),
        "silu_scale": OutputABI((-1,), ("out",)),
        "hyper_repeat": OutputABI((-1,), ("out",)),
        "qwen4_gdn_scan": OutputABI((-2, -1), ("state", "out")),
        "qwen4_gdn_scan_int8": OutputABI(
            (-3, -2, -1), ("state", "state_scales", "out")
        ),
        "qwen4_gdn_norm": OutputABI((-1,), ("out",)),
        "round_bf16": OutputABI((-1,), ("out",)),
    }
}


IMPLEMENTATIONS = tuple(
    Implementation(
        kind,
        "akas.ops.qwen4.kernel",
        "block-fp8",
        factory=kind,
        space=(("tile_tokens", (16, 32, 64)), ("threads", (128, 256)))
        if kind == "qsa_attention"
        else (),
        name="qwen4." + kind,
    )
    for kind in (
        "group_rms",
        "hyper_mix",
        "hyper_update",
        "ngram_context",
        "ple_embed",
        "ple_gate",
        "ple_conv",
        "qsa_qk",
        "qsa_compress",
        "qsa_tail",
        "qsa_select",
        "qsa_attention",
        "gather_position",
        "silu_scale",
        "hyper_repeat",
        "qwen4_gdn_scan",
        "qwen4_gdn_norm",
        "round_bf16",
    )
)

IMPLEMENTATIONS += (
    Implementation(
        "qsa_attention",
        "akas.ops.qwen4.kernel",
        "block-fp8",
        priority=20,
        accepts=lambda p: p.get("kv_dtype") == "nvfp4",
        factory="qsa_attention_nvfp4",
        space=(("tile_tokens", (16, 32, 64)), ("threads", (128, 256))),
        name="qwen4.qsa_attention:nvfp4",
    ),
    Implementation(
        "hyper_project_mix",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        factory="hyper_project_mix",
        accepts=lambda p: p["r"] > 4,
        space=(
            ("tile", ((32, 32, 64), (16, 32, 64), (32, 64, 64), (64, 32, 64))),
            ("stages", (2, 1, 3)),
        ),
        name="qwen4.hyper-project-mix",
    ),
    Implementation(
        "hyper_project_mix",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        factory="hyper_project_mix_gemv",
        accepts=lambda p: p["r"] <= 4 and p["k"] % 256 == 0,
        space=(("threads", (128, 64, 256)), ("vector", (4, 8))),
        name="qwen4.hyper-project-mix:gemv",
    ),
    Implementation(
        "hyper_update_norm",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        factory="hyper_update_norm",
        space=(("threads", (128, 256, 64)),),
        name="qwen4.hyper-update-norm",
    ),
    Implementation(
        "qsa_partial",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        phase="decode",
        priority=20,
        accepts=lambda p: p.get("kv_dtype") == "nvfp4",
        factory="qsa_partial_nvfp4",
        space=(("tokens", (32, 64, 16)),),
        name="qwen4.qsa_attention:split-nvfp4",
    ),
    Implementation(
        "qsa_partial",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        phase="decode",
        factory="qsa_partial",
        space=(("tokens", (32, 64, 16)),),
        name="qwen4.qsa_attention:split",
    ),
    Implementation(
        "qsa_merge",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        phase="decode",
        factory="qsa_merge",
        name="qwen4.qsa_attention:merge",
    ),
    Implementation(
        "qsa_score",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        factory="qsa_score",
        space=(("groups_per_block", (32, 16, 64)), ("threads", (128, 64))),
        name="qwen4.qsa_score",
    ),
    Implementation(
        "qsa_select_scores",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        factory="qsa_select_scores",
        space=(("threads", (128, 256, 64)),),
        name="qwen4.qsa_select_scores",
    ),
    Implementation(
        "ple_gate",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        priority=5,
        factory="parallel_ple_gate",
        space=(("threads", (128, 256, 64)),),
        name="qwen4.ple_gate:parallel",
    ),
    Implementation(
        "qwen4_gdn_scan",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        phase="prefill",
        priority=5,
        accepts=lambda p: p["key"] % 32 == 0 and p["value"] % 16 == 0,
        factory="warp_gdn_scan",
        space=(("rows_per_warp", (2, 1, 4)),),
        name="qwen4.qwen4_gdn_scan:warp",
    ),
    Implementation(
        "qwen4_gdn_scan_int8",
        "akas.ops.qwen4.cuda",
        "block-fp8",
        phase="prefill",
        priority=5,
        accepts=lambda p: p["key"] % 32 == 0 and p["value"] % 16 == 0,
        factory="warp_gdn_scan_int8",
        space=(("rows_per_warp", (2, 1, 4)),),
        name="qwen4.qwen4_gdn_scan:warp-int8",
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
