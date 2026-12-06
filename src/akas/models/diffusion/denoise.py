"""Shared graph helpers for image denoising transformers."""

from __future__ import annotations

import numpy as np


def _input(graph, name, shape, dtype="float32"):
    return graph.buffer(name, shape, dtype, role="input")


def _time_mlp(builder, weights, prefix, timestep, *, dim, hidden, scale, label):
    graph = builder.graph
    w1 = weights.constant(graph, prefix + ".linear_1.weight")
    b1 = builder.constant("derived.qwen.time.bias1", np.zeros(hidden, dtype=np.float32))
    w2 = weights.constant(graph, prefix + ".linear_2.weight")
    b2 = builder.constant("derived.qwen.time.bias2", np.zeros(hidden, dtype=np.float32))
    out = graph.buffer(prefix + ".time." + label, (hidden,), "float32")
    graph(
        "timestep_embedding",
        dict(dim=dim, hidden=hidden, scale=scale),
        timestep,
        w1,
        b1,
        w2,
        b2,
        out,
    )
    return out.view((1, hidden))


def _split_parts(builder, x, count, width, prefix):
    return [
        builder.split_columns(x, i * width, width, name=f"{prefix}.{i}")
        for i in range(count)
    ]


def _mod_pair(builder, vector, name, *, count=3):
    parts = _split_parts(builder, vector, count, vector.shape[-1] // count, name)
    return parts


def _join_rows(builder, left, right, *, name):
    return builder.concat(left, right, name=name)


def api():
    from types import SimpleNamespace

    return SimpleNamespace(
        input=_input,
        time_mlp=_time_mlp,
        split_parts=_split_parts,
        mod_pair=_mod_pair,
        join_rows=_join_rows,
    )
