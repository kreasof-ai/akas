"""Independent native Majorana codec and WebGPU qualification checks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_native_bank_descriptors_use_byte_strides(monkeypatch):
    import akas.models.majorana1.weights as weights

    tensors = {}
    for field in ("trellis", "wave_gamma", "wscale", "su_bits", "sv_bits"):
        tensors[f"gate.v1_100.{field}"] = weights.Tensor(
            Path("unused"), "U8", (16,), 0, 16
        )
    tensors["gate.v1_100.e_ids"] = weights.Tensor(Path("eids"), "I64", (2,), 0, 16)
    monkeypatch.setattr(
        weights,
        "_tensor",
        lambda info: (
            np.asarray([3, 7], dtype=np.int64) if info.shard == Path("eids") else None
        ),
    )
    checkpoint = SimpleNamespace(
        config=SimpleNamespace(expert_width=32, width=64),
        lut_codes={"v1_100": 0},
    )
    bank = weights.Majorana1NativeCheckpoint._bank(
        checkpoint,
        tensors,
        [{"proj": "gate", "code": "v1_100"}],
        {"gate": (16, 16)},
        ("gate",),
        rows=32,
        depth=64,
        fp4=(),
    )
    words = 128
    assert bank.descriptions[0, 7, 4] - bank.descriptions[0, 3, 4] == words * 2


def test_fp4_exception_decode_matches_known_values(monkeypatch):
    import akas.models.majorana1.weights as weights

    codes = np.zeros((1, 16), dtype=np.uint8)
    codes[0, :2] = (0x10, 0x32)
    tensors = {
        "fp4.down.0.codes": codes,
        "fp4.down.0.scales": np.full((1, 2), 0x38, dtype=np.uint8),
        "fp4.down.0.amax": np.asarray([2688.0], dtype=np.float32),
    }
    monkeypatch.setattr(weights, "_tensor", lambda info: tensors[info])
    decoded = weights._decode_fp4({name: name for name in tensors}, "fp4.down.0")
    expected = np.zeros((1, 32), dtype=np.float16)
    expected[0, :4] = (0.0, 0.5, 1.0, 1.5)
    np.testing.assert_array_equal(decoded, expected)


def test_hadamard12_reference_is_orthogonal():
    from akas.quantization.weights.majorana.validation import hadamard12

    transform = hadamard12()
    np.testing.assert_allclose(transform @ transform.T / 12, np.eye(12), atol=1e-6)


def test_native_layout_rejects_transcoded_storage():
    from akas.quantization.weights.majorana.definition import layout

    storage = layout(
        (2, 32, 32),
        native_bytes=100,
        description_count=1536,
        fp4_shape=(1, 32, 32),
    )
    assert storage.values.shape == (25,)
    assert storage.metadata_names == ("descriptions", "fp4")
    with pytest.raises(ValueError, match="only its native"):
        layout((2, 32, 32), encoding="vq", native_bytes=100, description_count=1536)


def test_native_decode_matches_independent_reference(tmp_path):
    import os

    if os.environ.get("AKAS_MAJORANA_WEBGPU") != "1":
        pytest.skip("enable native Majorana WebGPU qualification")
    import tensor
    from tensor.artifacts.format import read_artifact

    from akas.compilation.emit import build_artifact
    from akas.compilation.selection import source
    from akas.kernels.registry import select
    from akas.ops.planning import validation

    experts, width, depth = 2, 64, 64
    parameters = dict(
        part="gate",
        subpart=0,
        subparts=1,
        experts=experts,
        columns=width,
        depth=depth,
        m=width,
        n=depth,
        workers=1,
        block_in=64,
        block_out=64,
        native_bytes=4096,
        native_words=1024,
        description_count=1536,
        lut_rows=3,
        tiles=16,
        fp4_shape=(1, width, depth),
    )
    selected = select(
        "majorana_decode_experts",
        parameters,
        contract="reference",
        provider="webgpu",
        target="webgpu-portable-v1",
    )
    assert selected.factory == "majorana_decode_experts"
    entry = tmp_path / "majorana-native.py"
    artifact = entry.with_suffix(".tbin")
    entry.write_text(
        source(
            "majorana_decode_experts",
            parameters,
            contract="reference",
            provider="webgpu",
            target="webgpu-portable-v1",
        ).render()
    )
    build_artifact(entry, artifact, provider="webgpu", target="webgpu-portable-v1")
    signature, _ = read_artifact(artifact)
    case = validation("majorana_decode_experts", parameters, signature["arguments"])
    with tensor.Device(0, provider="webgpu") as device:
        buffers = {
            name: device.from_numpy(value) for name, value in case.arguments.items()
        }
        try:
            with device.load(artifact) as module:
                module.launch(
                    *(buffers[item["name"]] for item in module.manifest["arguments"])
                )
            np.testing.assert_allclose(
                buffers["out"].to_numpy(),
                case.expected["out"],
                rtol=case.rtol,
                atol=case.atol,
            )
        finally:
            for buffer in buffers.values():
                buffer.release()
