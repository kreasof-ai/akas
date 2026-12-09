"""Experimental native Majorana 1 fixed-pass text model declaration."""

from akas.models.definition import Definition
from akas.models.majorana1.weights import (
    Majorana1ExactCheckpoint,
    Majorana1NativeCheckpoint,
)


def compose(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="webgpu",
    phase=None,
    **model_options,
):
    """Compose the shared fixed-pass graph for the native packed checkpoint."""
    from akas.models.inkling2.model import compose as fixed_pass_compose

    if provider != "webgpu":
        raise ValueError("experimental native Majorana 1 requires WebGPU")
    return fixed_pass_compose(
        checkpoint,
        rows=rows,
        chunk=chunk,
        max_requests=max_requests,
        max_context=max_context,
        provider=provider,
        phase=phase,
        **model_options,
    )


class Majorana1(Definition):
    """Experimental native reference; not qualified for serving or benchmarks."""

    checkpoint_type = Majorana1ExactCheckpoint
    checkpoint_architectures = ("majorana1",)
    model_defaults = {"kv_dtype": "float16"}
    optimization_chunks = (2048, 128, 256, 64, 32, 1)
    optimization_space = ()


class Majorana1Native(Majorana1):
    """Compatibility name for the native packed-checkpoint declaration."""

    checkpoint_type = Majorana1NativeCheckpoint
