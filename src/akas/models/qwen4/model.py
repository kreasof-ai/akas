"""Qwen4 hybrid MoE text model declaration."""

from akas.models.definition import Composition, Definition
from akas.models.qwen4.weights import Qwen4Checkpoint


def compose(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="cuda",
    phase=None,
    **model_options,
):
    from akas.models.qwen4._composition import compose_program

    graph = compose_program(
        checkpoint,
        rows=rows,
        chunk=chunk,
        max_requests=max_requests,
        max_context=max_context,
        provider=provider,
        phase=phase,
        **model_options,
    )
    return Composition(graph)


class Qwen4MoE(Definition):
    """Qwen4-35B-A3B hybrid GDN/QSA text model."""

    checkpoint_type = Qwen4Checkpoint
    checkpoint_architectures = ("qwen4_moe_text",)
    optimization_chunks = (32, 256, 2048, 1)
    optimization_space = ()
    model_defaults = {"kv_dtype": "bfloat16"}


Qwen4 = Qwen4MoE

__all__ = ["Qwen4", "Qwen4MoE"]
