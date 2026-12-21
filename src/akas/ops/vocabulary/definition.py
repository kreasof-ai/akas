"""Contracts and implementation choices for vocabulary."""

from akas.kernels.spec import OutputABI
from akas.kernels.spec import Implementation
from akas.ops.vocabulary.validation import VALIDATIONS as VALIDATIONS
from akas.ops.vocabulary.validation import dspark_block_embedding_validation


def embed(graph, tokens, weight, out, *, rows, width, vocab):
    """Select encoded lookup or native lookup without decoding the vocabulary."""
    from akas.quantization.weights import Weight

    if isinstance(weight, Weight):
        if len(weight.parts) != 1:
            raise ValueError("embedding requires a single encoded matrix")
        graph(
            "quantized_embedding",
            dict(
                r=rows,
                c=width,
                vocab=vocab,
                output_dtype=out.dtype,
                weight_parts=weight.parts,
            ),
            tokens,
            *weight.buffers,
            out,
        )
    else:
        graph("embedding", dict(r=rows, c=width, vocab=vocab), tokens, weight, out)


OUTPUT_ARGUMENTS = {
    "*": {"quantized_embedding": OutputABI((-1,), ("out",))},
    "reference": {"embedding": (-1,), "argmax": (1,)},
}
OUTPUT_ARGUMENTS["reference"].update(
    {"embedding": OutputABI((-1,), ("out",)), "argmax": OutputABI((1,), ("out",))}
)
OUTPUT_ARGUMENTS["reference"]["concat_parts"] = OutputABI((5,), ("out",))
OUTPUT_ARGUMENTS["reference"]["embedding_offset"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS.setdefault("bf16", {})["embedding_f32"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS.setdefault("block-fp8", {})["embedding_f32"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["embedding_f32"] = VALIDATIONS["embedding"]
OUTPUT_ARGUMENTS["reference"]["dspark_block_embedding"] = OutputABI((-1,), ("out",))
VALIDATIONS["dspark_block_embedding"] = dspark_block_embedding_validation
IMPLEMENTATIONS = (
    Implementation(
        "dspark_block_embedding",
        "akas.ops.vocabulary.kernel",
        "reference",
        factory="dspark_block_embedding",
    ),
)
IMPLEMENTATIONS += (
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "packed",
        priority=20,
        factory="argmax_packed",
        name="vocabulary.cuda.packed",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "packed-baseline",
        factory="embedding_packed",
        name="vocabulary.cuda.packed_baseline",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "packed",
        priority=0,
        factory="embedding_packed",
        name="vocabulary.cuda.packed_baseline",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        factory="embedding_packed",
        name="vocabulary.cuda.packed_baseline",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "packed",
        provider="webgpu",
        priority=20,
        factory="packed_word_embedding",
        name="vocabulary.webgpu.packed",
    ),
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "packed",
        provider="webgpu",
        priority=20,
        factory="packed_word_argmax",
        name="vocabulary.webgpu.packed",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "block-fp8",
        factory="native_embedding",
        name="vocabulary.cuda.decode",
    ),
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "block-fp8",
        factory="native_argmax",
        name="vocabulary.cuda.decode",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "bf16",
        factory="native_embedding",
        name="vocabulary.cuda.decode",
    ),
    Implementation(
        "embedding_f32",
        "akas.ops.vocabulary.kernel",
        "bf16",
        factory="embedding",
        name="vocabulary.bf16.embedding_f32",
    ),
    Implementation(
        "embedding_f32",
        "akas.ops.vocabulary.kernel",
        "block-fp8",
        factory="embedding",
        name="vocabulary.block_fp8.embedding_f32",
    ),
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "bf16",
        factory="native_argmax",
        name="vocabulary.cuda.decode",
    ),
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "bf16",
        provider="webgpu",
        factory="native_argmax",
        name="vocabulary.cuda.decode",
    ),
    Implementation(
        "head_linear",
        "akas.ops.vocabulary.cuda",
        "bf16",
        factory="head_linear",
        name="vocabulary.cuda.fused_head",
    ),
    Implementation(
        "head_argmax",
        "akas.ops.vocabulary.cuda",
        "bf16",
        factory="head_argmax",
        name="vocabulary.cuda.fused_head",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "reference",
        accepts=lambda p: not p.get("ggml", False),
        factory="embedding",
        name="vocabulary.reference",
    ),
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "reference",
        accepts=lambda p: not p.get("ggml", False),
        factory="argmax",
        name="vocabulary.reference",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "reference",
        provider="webgpu",
        accepts=lambda p: not p.get("ggml", False),
        factory="embedding",
        name="vocabulary.reference",
    ),
    Implementation(
        "argmax",
        "akas.ops.vocabulary.kernel",
        "reference",
        provider="webgpu",
        accepts=lambda p: not p.get("ggml", False),
        factory="argmax",
        name="vocabulary.reference",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "reference",
        priority=40,
        accepts=lambda p: p.get("ggml", False),
        factory="embedding_packed",
        name="vocabulary.cuda.packed_baseline",
    ),
    Implementation(
        "embedding",
        "akas.ops.vocabulary.kernel",
        "reference",
        provider="webgpu",
        priority=40,
        accepts=lambda p: p.get("ggml", False),
        factory="packed_word_embedding",
        name="vocabulary.webgpu.packed",
    ),
)


IMPLEMENTATIONS += tuple(
    Implementation(
        "concat_parts",
        "akas.ops.vocabulary.kernel",
        "reference",
        provider=provider,
        factory="concat_parts",
    )
    for provider in ("cuda", "webgpu")
)
IMPLEMENTATIONS += tuple(
    Implementation(
        "embedding_offset",
        "akas.ops.vocabulary.kernel",
        "reference",
        provider=provider,
        factory="embedding_offset",
    )
    for provider in ("cuda", "webgpu")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        "quantized_embedding",
        f"akas.ops.vocabulary.{provider}",
        "*",
        factory="quantized_embedding",
        provider=provider,
        accepts=lambda p, provider=provider: (
            p.get("output_dtype", "bfloat16") != "bfloat16" or provider == "cuda"
        ),
    )
    for provider in ("cuda", "webgpu")
)
from .validation import quantized_embedding_validation

VALIDATIONS["quantized_embedding"] = quantized_embedding_validation


def _parallel_argmax_calls(graph):
    """Only the plain F32 argmax has this masking and output contract."""
    if graph.contract != "reference":
        return []
    return [
        call
        for call in graph.calls
        if call.kind == "argmax"
        and not call.parameters.get("ggml", False)
        and "c" in call.parameters
        and graph.buffers[
            call.arguments[0] if call.arguments else call.bindings["x"]
        ].dtype
        == "float32"
    ]


def search_policies(graph, commit, *, provider, target):
    return (
        [{"parallel_argmax": True, "block": 1024}]
        if target != "sm_90a"
        and any(call.parameters["c"] >= 4096 for call in _parallel_argmax_calls(graph))
        else []
    )


def lower(graph, commit, settings, *, provider, target):
    """Split token selection without changing feedback, ties or inactive rows."""
    from akas.graph import Call

    if settings.keys() - {"parallel_argmax", "block"}:
        raise ValueError("unknown vocabulary policy")
    enabled = settings.get("parallel_argmax", False)
    block = settings.get("block", 1024)
    if type(enabled) is not bool:
        raise ValueError("parallel argmax must be a boolean")
    if type(block) is not int or block < 1:
        raise ValueError("argmax block must be a positive integer")
    if not enabled:
        return graph, commit
    if graph.contract != "reference":
        raise ValueError("parallel argmax requires the plain reference contract")
    eligible = {id(call) for call in _parallel_argmax_calls(graph)}
    calls = []
    for index, call in enumerate(graph.calls):
        if id(call) not in eligible:
            calls.append(call)
            continue
        p = call.parameters
        names = (
            dict(zip(("x", "out", "enabled"), call.arguments))
            if call.arguments
            else call.bindings
        )
        parts = (p["c"] + block - 1) // block
        values = graph.buffer(
            f"pipeline.argmax.{index}.values", (p["r"], parts), "float32"
        )
        indices = graph.buffer(
            f"pipeline.argmax.{index}.indices", (p["r"], parts), "int32"
        )
        parameters = dict(r=p["r"], c=p["c"], block=block)
        calls.extend(
            (
                Call(
                    "argmax_partial",
                    parameters,
                    bindings=dict(
                        x=names["x"], values=values.name, indices=indices.name
                    ),
                ),
                Call(
                    "argmax_merge",
                    parameters,
                    bindings=dict(
                        values=values.name,
                        indices=indices.name,
                        enabled=names["enabled"],
                        out=names["out"],
                    ),
                    label=call.label,
                ),
            )
        )
    graph.calls = calls
    return graph, commit


OUTPUT_ARGUMENTS["reference"].update(
    {
        "argmax_partial": OutputABI((-2, -1), ("values", "indices")),
        "argmax_biased_partial": OutputABI((-2, -1), ("values", "indices")),
        "argmax_merge": OutputABI((-1,), ("out",)),
    }
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.vocabulary.kernel",
        "reference",
        provider=provider,
        factory=kind,
        name=f"akas.ops.vocabulary.{provider}:{kind}",
    )
    for provider in ("cuda", "webgpu")
    for kind in ("argmax_partial", "argmax_biased_partial", "argmax_merge")
)
from .validation import parallel_argmax_validation

VALIDATIONS.update(
    {
        kind: parallel_argmax_validation
        for kind in ("argmax_partial", "argmax_biased_partial", "argmax_merge")
    }
)


from dataclasses import replace as _with_argmax_threads

IMPLEMENTATIONS = tuple(
    _with_argmax_threads(
        item, space=(*item.space, ("threads", (64, 128, 256, 512, 1024)))
    )
    if item.provider == "cuda" and item.factory == "argmax"
    else item
    for item in IMPLEMENTATIONS
)
from akas.ops.vocabulary.validation import codebook_residual_validation

OUTPUT_ARGUMENTS["reference"]["codebook_residual"] = OutputABI((-1,), ("out",))
VALIDATIONS["codebook_residual"] = codebook_residual_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        "codebook_residual",
        "akas.ops.vocabulary.kernel",
        "reference",
        provider=provider,
        factory="codebook_residual",
    )
    for provider in ("cuda", "webgpu")
)

from akas.ops.vocabulary.validation import (
    codebook_residual_masked_validation,
    codebook_sample_validation,
    zonos3_frame_embed_validation,
)

OUTPUT_ARGUMENTS["reference"].update(
    {
        "codebook_residual_masked": OutputABI((-1,), ("out",)),
        "zonos3_frame_embed": OutputABI((-1,), ("out",)),
        "codebook_sample": OutputABI((1, -1), ("history", "out")),
    }
)
VALIDATIONS["codebook_residual_masked"] = codebook_residual_masked_validation
VALIDATIONS["zonos3_frame_embed"] = zonos3_frame_embed_validation
VALIDATIONS["codebook_sample"] = codebook_sample_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.vocabulary.kernel",
        "reference",
        provider=provider,
        factory=kind,
    )
    for provider in ("cuda", "webgpu")
    for kind in (
        "codebook_residual_masked",
        "zonos3_frame_embed",
        "codebook_sample",
    )
)


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
SHARED_KERNELS = {"quantized_embedding": "simt_quantized_embedding"}
HIP_DIRECT_KERNELS = {"quantized_embedding": "quantized_embedding"}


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
