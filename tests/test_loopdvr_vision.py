"""Independent vision operation qualification and long/small-head attention ABI."""

import os

import pytest

from akas.graph import Graph


CASES = (
    ("vision_reindex", dict(size=24, shape=(2, 3), strides=(3, 1), offset=2)),
    ("vision_concat", dict(r=2, a=3, b=4)),
    ("vision_unary", dict(n=8, operation="logit")),
    ("vision_unary", dict(n=8, operation="silu")),
    ("vision_resize", dict(h=4, w=4, c=3, oh=8, ow=8, nearest=False)),
    ("vision_resize", dict(h=8, w=8, c=3, oh=4, ow=4, nearest=True)),
    ("vision_depthwise", dict(h=4, w=4, c=3, stride=2)),
    ("vision_rotary", dict(r=4, h=2, d=8)),
    ("vision_qkv_rotary", dict(r=4, h=2, d=8)),
    ("vision_reduce", dict(r=4, c=8, mean=False)),
    ("vision_reduce", dict(r=4, c=8, mean=True)),
    ("vision_gather", dict(r=4, c=8, k=2)),
    ("vision_topk", dict(n=180, k=12)),
    ("vision_topstats", dict(r=4, c=8, softmax=True)),
    ("vision_topstats", dict(r=4, c=8, softmax=False)),
    ("vision_expectation", dict(r=4, c=8)),
    ("vision_expectation_reference", dict(r=4, c=8)),
    (
        "vision_deformable",
        dict(r=4, h=2, d=8, n=6, refs=4, sizes=(8, 4, 2), points=(2, 2, 2)),
    ),
    (
        "vision_deformable_scaled",
        dict(r=4, h=2, d=8, n=12, refs=4, sizes=(8, 4, 2), points=(3, 6, 3)),
    ),
    (
        "vision_deformable_reference",
        dict(r=4, h=2, d=8, n=12, refs=4, sizes=(8, 4, 2), points=(3, 6, 3)),
    ),
    (
        "vision_deformable",
        dict(r=4, h=2, d=8, n=6, refs=2, sizes=(8, 4, 2), points=(2, 2, 2)),
    ),
    ("vision_sample", dict(r=4, h=8, w=8, c=8)),
    ("vision_pose_position", dict(r=5, d=16)),
    ("vision_refine_boxes", dict(r=4, scale=4.0)),
    (
        "vision_broadcast_binary",
        dict(shape=(3, 4), nx=12, ny=4, xs=(4, 1), ys=(0, 1), operation="add"),
    ),
    ("vision_scaled_residual", dict(n=12, a=1, b=4)),
    ("full_attention", dict(r=36, h=2, d=24, chunk=18)),
    ("full_attention", dict(r=18, h=2, d=32, chunk=18)),
    ("full_attention", dict(r=1601, h=1, d=64, chunk=1601)),
    ("full_attention_matrix", dict(r=74, h=2, d=64, chunk=37, product="qk")),
    ("full_attention_matrix", dict(r=74, h=2, d=64, chunk=37, product="pv")),
    ("full_attention_softmax", dict(r=74, h=2, d=64, chunk=37)),
    ("full_attention_flash_partial", dict(r=37, h=2, d=64, chunk=37, splits=2)),
    ("full_attention_flash_merge", dict(r=37, h=2, d=64, chunk=37, splits=2)),
    ("linear_bias_activation", dict(r=33, k=64, o=64, activation="silu")),
    (
        "linear_bias_activation",
        dict(r=33, k=64, o=64, activation="relu", weight_dtype="float16"),
    ),
)


def qualification_graph():
    from akas.kernels.definition import define
    from akas.kernels.spec import KernelSpec, Capabilities

    graph = Graph(contract="reference")
    for i, (kind, params) in enumerate(CASES):
        prim = define(
            KernelSpec(kind, params),
            capabilities=Capabilities("webgpu", "webgpu-portable-v1"),
        )
        buffers = []
        for j, parameter in enumerate(prim.params):
            buffer = prim.buffer_map[parameter]
            outputs = (
                3
                if kind == "vision_qkv_rotary"
                else 2
                if kind == "full_attention_flash_partial"
                else 1
            )
            role = "output" if j >= len(prim.params) - outputs else "input"
            buffers.append(
                graph.buffer(
                    f"op{i}.{j}",
                    tuple(map(int, buffer.shape)),
                    str(buffer.dtype),
                    role=role,
                )
            )
        graph(kind, params, *buffers)
    return graph


def test_vision_contracts_lower():
    pytest.importorskip("tilelang")
    graph = qualification_graph()
    assert len(graph.requirements()) == len(CASES)


@pytest.mark.skipif(
    os.environ.get("AKAS_FORWARD_VULKAN") != "1", reason="real Vulkan qualification"
)
def test_vision_operations_qualify_on_vulkan(tmp_path):
    from akas.compilation.compile import produce
    from akas.compilation.tuning import SearchSettings
    from akas.tensor.device import vulkan_device

    graph = qualification_graph()
    with vulkan_device() as device:
        manifest = produce(
            graph,
            tmp_path,
            provider="webgpu",
            device=device,
            search_settings=SearchSettings(budget=2, samples=1, repeats=1),
        )
    assert manifest["kernels"].keys() == graph.requirements().keys()
