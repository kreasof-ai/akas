"""Graph contracts for each official LoopDVR task and size."""

import json
from pathlib import Path

import numpy as np
import pytest

from akas.compilation.compile import plan
from akas.models.loopdvr import LoopDVR
from akas.models.loopdvr.config import LoopDVRConfig
from akas.models.loopdvr.model import compose
from akas.models.loopdvr.weights import LoopDVRCheckpoint
from akas.models.loopdvr.interface import postprocess


@pytest.mark.parametrize("order", ["flat", "thnn", "onednn"])
@pytest.mark.parametrize("channels", [3, 16])
def test_patch_reference_matches_checkpoint_projection(order, channels):
    from akas.models.loopdvr.weights import _projection_order
    from akas.ops.convolution.validation import image_patches_validation

    case = image_patches_validation(
        "image_patches",
        dict(kernel=3, padding=1, stride=2, order=order),
        [
            dict(name="image", shape=(5, 7, channels), dtype="float32"),
            dict(name="out", shape=(12, 9 * channels), dtype="float32"),
        ],
    )
    image = np.pad(case.arguments["image"], ((1, 1), (1, 1), (0, 0)))
    for row, (i, j) in enumerate(np.ndindex(3, 4)):
        patch = image[2 * i : 2 * i + 3, 2 * j : 2 * j + 3].transpose(2, 0, 1)[None]
        expected = _projection_order(patch, patch.shape, order)
        np.testing.assert_array_equal(case.expected["out"][row], expected[0])
    assert case.rtol == case.atol == 0


class GeometryCheckpoint(LoopDVRCheckpoint):
    """Deterministic parameter-shaped fixtures; not a released checkpoint."""

    def __init__(self, model_id):
        self.config = LoopDVRConfig.from_id(model_id)
        self._weights = {}
        self.identity = "geometry-fixture"

    def array(self, name, shape):
        if name == "decoder.up":
            return np.full(shape, 0.5, dtype="float32")
        if name == "decoder.reg_scale":
            return np.full(shape, 4.0, dtype="float32")
        if name.endswith(("running_var", "periods", "dim_t")):
            return np.ones(shape, dtype="float32")
        return np.zeros(shape, dtype="float32")


MODEL_IDS = [
    f"{task}-{size}" for task in ("LoopDet", "LoopSeg", "LoopPose") for size in "SMLX"
]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_official_lineup_composes_complete_device_graph(model_id):
    checkpoint = GeometryCheckpoint(model_id)
    graph = compose(checkpoint)
    c = checkpoint.config
    assert graph.buffer_at("images").shape == (640, 640, 3)
    assert {
        b.name: b.shape
        for b in graph.buffers.values()
        if b.role == "output" and b.alias_of is None
    } == c.output_shapes()
    kinds = [call.kind for call in graph.calls]
    assert kinds.count("full_attention") == (21 if c.task == "pose" else 17)
    assert (
        kinds.count(
            "vision_deformable" if c.task == "pose" else "vision_deformable_scaled"
        )
        == 4
    )
    assert kinds.count("qkv_split") == 12
    assert kinds.count("vision_scaled_residual") == 40
    assert (
        len(
            [
                b
                for b in graph.buffers.values()
                if b.role == "weight"
                and b.alias_of is None
                and b.name.endswith(".attn.qkv.weight")
            ]
        )
        == 6
    )
    bundle = plan(graph, provider="webgpu")
    assert bundle.provider == "webgpu"
    meta, phases = LoopDVR.forward_phases(checkpoint, provider="webgpu")
    assert meta["model_id"] == model_id
    assert next(iter(phases))[:2] == ("predict", 1)
    declaration = json.loads(
        (Path("benchmarks/models") / (model_id.lower() + ".json")).read_text()
    )
    assert declaration["id"] == model_id.lower()
    assert declaration["weights"]["f32"]["source"]["url"].endswith(
        model_id.lower() + ".pth"
    )


def test_unknown_models_and_providers_rejected():
    with pytest.raises(ValueError, match="unknown"):
        LoopDVRConfig.from_id("LoopDet-T")
    with pytest.raises(ValueError, match="WebGPU"):
        compose(GeometryCheckpoint("LoopDet-S"), provider="cuda")


def test_reference_order_is_separate_model_candidate():
    pytest.importorskip("torch")
    checkpoint = GeometryCheckpoint("LoopSeg-S")
    native = compose(checkpoint)
    corrected = compose(GeometryCheckpoint("LoopSeg-S"), decoder_arithmetic="reference")
    assert sum(c.kind == "vision_deformable_scaled" for c in native.calls) == 4
    assert sum(c.kind == "vision_deformable_reference" for c in corrected.calls) == 4
    assert sum(c.kind == "vision_expectation_reference" for c in corrected.calls) == 4
    assert len(native.calls) == len(corrected.calls)


def test_matrix_attention_is_optional_and_uses_complete_sequence():
    graph = compose(GeometryCheckpoint("LoopDet-S"), attention_algorithm="matrix")
    calls = [c for c in graph.calls if c.kind.startswith("full_attention_")]
    assert len(calls) == 36
    assert all(c.parameters["chunk"] == 1601 for c in calls)
    assert sum(c.kind == "full_attention" for c in graph.calls) == 5
    assert plan(graph, provider="webgpu").provider == "webgpu"


def test_flash_attention_preserves_complete_sequence_with_split_statistics():
    graph = compose(GeometryCheckpoint("LoopDet-S"), attention_algorithm="flash")
    partial = [c for c in graph.calls if c.kind == "full_attention_flash_partial"]
    merge = [c for c in graph.calls if c.kind == "full_attention_flash_merge"]
    assert len(partial) == len(merge) == 12
    assert all(
        c.parameters["chunk"] == 1601 and c.parameters["splits"] == 4
        for c in partial + merge
    )
    assert plan(graph, provider="webgpu").provider == "webgpu"


def test_mixed_projection_mode_is_explicit_and_fuses_activation():
    meta, phases = LoopDVR.forward_phases(
        GeometryCheckpoint("LoopDet-S"),
        attention_algorithm="matrix",
        projection_mode="w16a16",
    )
    graph = next(iter(phases))[2]
    assert meta["precision"] == "mixed-w16a16-f32"
    assert any(
        b.dtype == "float16" and b.role == "weight" for b in graph.buffers.values()
    )
    assert any(
        c.kind == "linear_bias_activation" and c.parameters["activation"] == "silu"
        for c in graph.calls
    )
    assert plan(graph, provider="webgpu").provider == "webgpu"


def test_fast_f32_graph_fuses_joint_qkv_and_rotary():
    graph = compose(
        GeometryCheckpoint("LoopDet-S"),
        attention_algorithm="matrix",
        projection_mode="f32-fused",
    )
    kinds = [c.kind for c in graph.calls]
    assert kinds.count("vision_qkv_rotary") == 12
    assert "vision_rotary" not in kinds and "qkv_split" not in kinds
    assert plan(graph, provider="webgpu").provider == "webgpu"


@pytest.mark.parametrize("model_id", ("LoopDet-S", "LoopSeg-X", "LoopPose-M"))
def test_representative_graphs_match_actual_kernel_signatures(model_id):
    pytest.importorskip("tilelang")
    from akas.compilation.validate import kernel_bindings
    from akas.kernels.definition import define
    from akas.kernels.spec import KernelSpec, Capabilities

    graph = compose(GeometryCheckpoint(model_id))
    for key, (kind, parameters) in graph.requirements().items():
        prim = define(
            KernelSpec(kind, parameters),
            capabilities=Capabilities("webgpu", "webgpu-portable-v1"),
        )
        signature = [
            dict(
                name=str(prim.buffer_map[p].name),
                shape=tuple(map(int, prim.buffer_map[p].shape)),
                dtype=str(prim.buffer_map[p].dtype),
            )
            for p in prim.params
        ]
        kernel_bindings(graph, key, signature)


def test_postprocess_boxes_and_pose_preserve_query_index():
    logits = np.array([[0.0, 1.0], [3.0, -2.0]], dtype="float32")
    raw = {
        "pred_logits": logits,
        "pred_boxes": np.array(
            [[0.5, 0.5, 0.2, 0.4], [0.4, 0.6, 0.1, 0.2]], dtype="float32"
        ),
    }
    out = postprocess(raw, (100, 200), "det")
    np.testing.assert_array_equal(out["labels"], [0, 1])
    np.testing.assert_allclose(
        out["boxes"], [[35, 100, 45, 140], [40, 60, 60, 140]], atol=1e-5
    )
    raw = {
        "pred_logits": logits,
        "pred_keypoints": np.array(
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.5, 0.6, 0.7]], dtype="float32"
        ),
    }
    out = postprocess(raw, (100, 200), "pose")
    np.testing.assert_allclose(out["keypoints"][0], [40, 100, 1, 60, 140, 1], atol=1e-5)


def test_folded_conv_combines_batch_norm_and_vgg_branches():
    values = {}
    for name, size in (("conv1", 3), ("conv2", 1)):
        prefix = "example." + name
        values[prefix + ".conv.weight"] = (
            np.arange(4 * size * size, dtype="float32").reshape(2, 2, size, size) + 1
        )
        for suffix, value in (
            ("weight", 2),
            ("bias", 3),
            ("running_mean", 1),
            ("running_var", 4),
        ):
            values[prefix + ".norm." + suffix] = np.full((2,), value, dtype="float32")
    from akas.graph import Graph

    # Use the real checked reader with a manually prepared tensor inventory.
    actual = LoopDVRCheckpoint.__new__(LoopDVRCheckpoint)
    actual._state = values
    actual._weights = {}
    graph = Graph(contract="reference")
    w, b = actual.convolution(graph, "example", (2, 2, 3, 3), reparameterize=True)
    expected = values["example.conv1.conv.weight"].copy()
    expected[:, :, 1:2, 1:2] += values["example.conv2.conv.weight"]
    expected *= 2 / np.sqrt(4 + 1e-5)
    np.testing.assert_allclose(
        actual._weights[w.name],
        expected.transpose(0, 1, 3, 2).reshape(2, 18),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        actual._weights[b.name], 2 * (3 - 2 / np.sqrt(4 + 1e-5)), rtol=1e-6
    )
