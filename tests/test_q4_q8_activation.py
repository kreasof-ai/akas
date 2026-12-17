# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Q4 x Q8 activation lowering and WebGPU kernel checks."""

import os

import numpy as np
import pytest


# DSPARK-EXPERIMENTAL
def test_q8_activation_lowering_reuses_quantized_source():
    from akas.compilation.quantization import q8_activations
    from akas.graph import Graph

    graph = Graph(contract="reference")
    x = graph.buffer("x", (4 * 256,), "float32", role="input")
    w = graph.buffer("w", (16 * 256 // 32 * 18 // 4,), "uint32", role="weight")
    w2 = graph.buffer("w2", (16 * 256 // 32 * 18 // 4,), "uint32", role="weight")
    for name in ("a", "b"):
        out = graph.buffer(name, (4 * 16,), "float32", role="output")
        graph("linear", dict(r=4, k=256, o=16, type=2, ggml=True), x, w, out)
    out = graph.buffer("ffn", (4 * 16,), "float32", role="output")
    graph("ffn", dict(r=4, k=256, o=16, type=2, ggml=True), x, w, w2, out)
    q8_activations(graph)
    assert [call.kind for call in graph.calls] == [
        "quantize_q8",
        "linear",
        "linear",
        "ffn",
    ]
    assert all(call.parameters.get("q8_input") for call in graph.calls[1:])
    assert graph.calls[1].arguments[:3] == graph.calls[2].arguments[:3]
    assert graph.calls[1].arguments[:3] == graph.calls[3].arguments[:3]


# DSPARK-EXPERIMENTAL
@pytest.mark.skipif(
    os.environ.get("AKAS_FORWARD_WEBGPU") != "1", reason="native WebGPU"
)
@pytest.mark.parametrize(
    ("kind", "encoding", "rows"),
    (
        ("linear", 2, 10),
        ("linear_add", 2, 10),
        ("ffn", 2, 10),
        ("linear", 12, 10),
        ("ffn", 12, 10),
        ("linear", 2, 32),
        ("ffn", 12, 32),
    ),
)
def test_q4_q8_webgpu_matches_independent_reference(tmp_path, kind, encoding, rows):
    from akas.compilation.selection import source
    from akas.compilation.emit import build_artifact
    from akas.ops.linear.validation import q4_q8_activation_validation
    from tensor.artifacts.format import read_artifact
    from tools.context_sweep import vulkan_device

    p = dict(r=rows, k=256, o=64, type=encoding, ggml=True, q8_input=True)
    entry = tmp_path / f"{kind}-{encoding}.py"
    artifact = entry.with_suffix(".tbin")
    entry.write_text(
        source(
            kind,
            p,
            contract="reference",
            provider="webgpu",
            target="webgpu-portable-v1",
        ).render()
    )
    build_artifact(entry, artifact, provider="webgpu", target="webgpu-portable-v1")
    manifest, _ = read_artifact(artifact)
    case = q4_q8_activation_validation(kind, p, manifest["arguments"])
    with vulkan_device() as device:
        buffers = {
            name: device.from_numpy(value) for name, value in case.arguments.items()
        }
        kernel = device.load(artifact)
        try:
            kernel.launch(*[buffers[arg["name"]] for arg in manifest["arguments"]])
            actual = buffers["out"].to_numpy().copy()
        finally:
            for buffer in buffers.values():
                buffer.release()
            kernel.release()
    np.testing.assert_allclose(actual, case.expected["out"], rtol=0.002, atol=0.002)
