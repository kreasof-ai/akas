"""Single-pass classification over a Qwen3.5-4B decision backbone."""

from akas.models.definition import Definition
from akas.models.elephant1.model import compose as compose_decision
from akas.models.sensenova_decision.weights import SenseNovaCheckpoint


def compose(checkpoint, *, rows, chunk, max_requests, max_context, **options):
    if not isinstance(checkpoint, SenseNovaCheckpoint) or chunk < 2:
        raise ValueError(
            "SenseNova needs a full decision prompt and its own checkpoint"
        )
    return compose_decision(
        checkpoint,
        rows=rows,
        chunk=chunk,
        max_requests=max_requests,
        max_context=max_context,
        **options,
    )


class SenseNovaDecision(Definition):
    checkpoint_type = SenseNovaCheckpoint
    checkpoint_architectures = ("SenseNovaDecisionModel", "sensenova_decision")
    optimization_space = ()
    model_defaults = dict(
        multimodal=False,
        image_size=1024,
        kv_dtype="bfloat16",
        fp8=False,
        fused_prefill=False,
        compact_residual=False,
    )
