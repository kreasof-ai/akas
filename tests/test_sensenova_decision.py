import json
from pathlib import Path

import numpy as np
import pytest

from akas.models.sensenova_decision import (
    SenseNovaCheckpoint,
    SenseNovaDecision,
    decision_chunk,
    probabilities,
)


def test_active_codes_and_single_forward():
    logits = np.full(255, 1000.0)
    logits[:2] = [1, 1]
    np.testing.assert_array_equal(probabilities(logits, 2), [0.5, 0.5])
    with pytest.raises(ValueError):
        probabilities(logits, 256)

    class Executor:
        def prefill_geometry(self, requested):
            return 512 if requested <= 512 else 2048

    assert decision_chunk(Executor(), 300) == 512
    assert decision_chunk(Executor(), 513) == 2048
    with pytest.raises(ValueError):
        decision_chunk(Executor(), 2049)


@pytest.fixture(scope="module")
def checkpoint():
    model = json.loads(Path("benchmarks/models/sensenova-decision-4b.json").read_text())
    path = Path(model["weights"]["bf16"]["path"])
    if not (path / "model.safetensors").exists():
        pytest.skip("local checkpoint required")
    return SenseNovaCheckpoint(path)


@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("side,text", [(0, 512), (0, 2048), (512, 256), (1024, 128)])
def test_sensenova_graph(checkpoint, side, text, fp8):
    chunk = text + (side // 32) ** 2
    graph = SenseNovaDecision.compose(
        checkpoint,
        rows=4,
        chunk=chunk,
        max_requests=4,
        max_context=2048,
        multimodal=bool(side),
        image_size=side or 1024,
        fp8=fp8,
    ).graph
    assert graph.buffers[graph.request["prediction"]].shape == (4, 255)
    assert "derived.decision.slot_ids" not in graph.buffers
    assert graph.buffers["lm_head.weight"].dtype == "bfloat16"
    assert any(c.kind == "fp8_linear" for c in graph.calls) == fp8
    qkv = [c for c in graph.calls if c.kind == "attention_qkv"]
    assert len(qkv) == 8
    assert all(c.parameters.get("image_grid", 0) == side // 32 for c in qkv)
    if side:
        assert graph.buffers["pixels"].shape == (4 * (side // 16) ** 2, 1536)


@pytest.mark.parametrize(
    "side,chunk,compact",
    [
        (0, 2048, True),
        (1024, 1152, False),
        (512, 384, False),
        (0, 144, True),
        (0, 129, True),
    ],
)
def test_fused_prefill_and_tail_fallback(checkpoint, side, chunk, compact):
    graph = SenseNovaDecision.compose(
        checkpoint,
        rows=1,
        chunk=chunk,
        max_requests=4,
        max_context=2048,
        multimodal=bool(side),
        image_size=side or 1024,
        fp8=True,
        fused_prefill=True,
        compact_residual=compact,
    ).graph
    kinds = [call.kind for call in graph.calls]
    assert kinds.count("gdn_conv_prepare") == (24 if chunk % 16 == 0 else 0)
    assert kinds.count("fp8_swiglu") == (32 if chunk % 128 == 0 else 0)
    assert kinds.count("vision_linear_residual") == (48 if side else 0)
    expected = "bfloat16" if compact and chunk % 128 == 0 else "float32"
    for call in graph.calls:
        if call.kind == "add_rms":
            assert graph.buffers[call.bindings["x"]].dtype == expected
            assert call.parameters.get("input_dtype", "float32") == expected
        if call.kind == "attention_block":
            assert call.parameters.get("uniform_limit", False) == (chunk % 16 == 0)
        if call.kind == "affine_layer_norm":
            assert call.parameters["bf16_output"]
