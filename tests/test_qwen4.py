"""Qwen4 graph and reference contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from akas.models.qwen4.config import Qwen4Config
from akas.models.qwen4.model import compose
from akas.ops.qwen4 import validation


def test_silu_scale_reference_uses_the_requested_slice(monkeypatch):
    values = {
        "x": np.array([[-4.0, 0.0, 6.0], [3.0, 0.0, -8.0]], dtype="float32"),
        "out": np.empty((2, 1), dtype="float32"),
    }
    monkeypatch.setattr(validation, "sample_arguments", lambda _: values)
    parameters = dict(r=2, width=1, input_width=3, input_offset=1, scale=0.25)

    case = validation.VALIDATIONS["silu_scale"]("silu_scale", parameters, ())

    np.testing.assert_array_equal(case.expected["out"], np.zeros((2, 1)))


@pytest.mark.parametrize("offset", [0, 2])
def test_hyper_update_reference_uses_only_injection_columns(monkeypatch, offset):
    injection = np.full((1, 4), -32, dtype="float32")
    injection[:, offset : offset + 2] = 0
    values = {
        "hyper": np.array([[1, 2, 3, 4]], dtype="float32"),
        "block": np.array([[2, 4]], dtype="float32"),
        "injection": injection,
    }
    monkeypatch.setattr(validation, "sample_arguments", lambda _: values)
    parameters = dict(r=1, width=2, count=2, injection_width=4, injection_offset=offset)

    case = validation.VALIDATIONS["hyper_update"]("hyper_update", parameters, ())

    np.testing.assert_array_equal(case.expected["out"], [[3, 6, 5, 8]])


def test_ple_reference_decodes_only_gathered_rows(monkeypatch):
    from akas.quantization import host

    decode_storage = host.decode_storage

    def decode_gather(bits):
        assert bits.shape == (1, 2, 4)
        return decode_storage(bits)

    monkeypatch.setattr(host, "decode_storage", decode_gather)
    signature = [
        {"name": "context", "shape": [1, 3], "dtype": "int32"},
        {"name": "multipliers", "shape": [3], "dtype": "int64"},
        {"name": "sizes", "shape": [2], "dtype": "int64"},
        {"name": "offsets", "shape": [2], "dtype": "int64"},
        {"name": "table", "shape": [256, 4], "dtype": "uint8"},
        {"name": "scale", "shape": [1], "dtype": "bfloat16"},
        {"name": "out", "shape": [1, 8], "dtype": "bfloat16"},
    ]
    parameters = dict(r=1, heads=2, width=4, table_rows=256, heads_per_ngram=1)

    case = validation.VALIDATIONS["ple_embed"]("ple_embed", parameters, signature)

    codes = np.array([[20, 21, 22, 23, 36, 37, 38, 39]], dtype="uint8")
    np.testing.assert_array_equal(case.expected["out"], decode_storage(codes) / 32)


def test_ple_gate_reference_handles_a_partial_row_tile(monkeypatch):
    rows, groups, width = 257, 2, 2
    values = {
        "key": np.zeros((rows, groups * width), dtype="float32"),
        "hyper": np.zeros((rows, groups * width), dtype="float32"),
        "value": np.full((rows, width), 2, dtype="float32"),
        "gated": np.empty((rows, groups * width), dtype="float32"),
        "conv_input": np.empty((rows, groups * width), dtype="float32"),
        **{
            name + "_weight": np.zeros(groups * width, dtype="float32")
            for name in ("key", "query", "conv")
        },
    }
    values["value"][-1] = -2
    monkeypatch.setattr(validation, "sample_arguments", lambda _: values)
    parameters = dict(r=rows, groups=groups, width=width, eps=1e-6)

    case = validation.VALIDATIONS["ple_gate"]("ple_gate", parameters, ())

    expected = np.ones((rows, groups * width), dtype="float32")
    expected[-1] = -1
    np.testing.assert_array_equal(case.expected["gated"], expected)
    np.testing.assert_array_equal(case.expected["conv_input"], expected)


def test_qsa_tail_reference_retains_only_the_partial_group():
    slots, pool = 5, 6
    parameters = dict(slots=slots, chunk=1, pool=pool, ratio=4, dim=1)
    signature = [
        dict(name="key", dtype="bfloat16", shape=[slots, 1]),
        dict(name="positions", dtype="int32", shape=[pool]),
        dict(name="mapping", dtype="int32", shape=[slots]),
        dict(name="lengths", dtype="int32", shape=[slots]),
        dict(name="tail", dtype="bfloat16", shape=[pool, 3, 1]),
    ]

    case = validation.VALIDATIONS["qsa_tail"]("qsa_tail", parameters, signature)

    initial = case.arguments["tail"][:, :, 0]
    key = case.arguments["key"][:, 0]
    expected = initial.copy()
    expected[0] = [key[0], 0, 0]
    expected[1] = [initial[1, 0], key[1], 0]
    expected[2] = [initial[2, 0], initial[2, 1], key[2]]
    np.testing.assert_array_equal(case.expected["tail"][:, :, 0], expected)


def test_attention_query_reference_rounds_fp32_normalization_before_rope(monkeypatch):
    import akas.validation as host
    from akas.ops.attention.validation import split_validation

    projection = np.zeros((1, 8192), dtype="float32")
    projection[0, :119] = 1 / 1024
    projection[0, 119:256] = -47 / 512
    weights = np.zeros(256, dtype="float32")
    weights[0] = -193 / 256
    values = {
        "projection": projection,
        "w": weights,
        "positions": np.empty(1, dtype="int32"),
        "active": np.empty(1, dtype="int32"),
        "q": np.empty((1, 16, 256), dtype="float32"),
    }
    monkeypatch.setattr(host, "sample_arguments", lambda _: values)
    parameters = dict(r=1, capacity=2176, eps=1e-6, theta=1e7)

    case = split_validation("attention_q", parameters, ())

    assert case.expected["q"][0, 0, 0] == 0.003570556640625


def test_attention_prefill_reference_writes_distinct_cache_positions():
    from akas.ops.attention.validation import split_validation

    signature = [
        dict(name="projection", dtype="float32", shape=[8, 512]),
        dict(name="values", dtype="float32", shape=[8, 512]),
        dict(name="w", dtype="bfloat16", shape=[256]),
        dict(name="positions", dtype="int32", shape=[8]),
        dict(name="active", dtype="int32", shape=[8]),
        dict(name="kc", dtype="bfloat16", shape=[2, 2, 6, 256]),
        dict(name="vc", dtype="bfloat16", shape=[2, 2, 6, 256]),
    ]
    parameters = dict(slots=2, chunk=4, capacity=6, eps=1e-6, theta=1e7)

    case = split_validation("attention_kv", parameters, signature)

    np.testing.assert_array_equal(case.arguments["positions"], [0, 1, 2, 3, 2, 3, 4, 5])
    np.testing.assert_array_equal(
        case.expected["kc"][1, :, 5], case.arguments["kc"][1, :, 5]
    )


@pytest.mark.parametrize("fused,packed", ((False, False), (True, False), (True, True)))
def test_each_qwen4_moe_quantizes_the_current_layer(fused, packed):
    config = Qwen4Config(
        layers=("linear_attention", "linear_attention"),
        context_limit=2176,
        epsilon=1e-6,
        rope_theta=10_000_000,
        ple_layer_ids=(),
    )
    storage = {}
    for name, shape in config.expected_tensors().items():
        if ".mlp.experts." in name:
            prefix, expert_weight = name.split(".mlp.experts.")
            _, projection = expert_weight.split(".", 1)
            dtype = "bfloat16" if name.endswith(".weight_scale_inv") else "uint8"
            storage[f"{prefix}.mlp.experts.{projection}"] = (
                (config.experts, *shape),
                dtype,
            )
        elif name.endswith(("_hyper_connection.input_mix_weight_down.weight",)):
            fused_name = name.replace(
                "input_mix_weight_down.weight",
                "input_mix_weight_down_block_inject.weight",
            )
            storage[fused_name] = ((288, shape[1]), "bfloat16")
        else:
            storage[name] = (shape, "bfloat16")
    checkpoint = SimpleNamespace(config=config, storage_specs=lambda **_: storage)
    graph = compose(
        checkpoint,
        rows=2,
        chunk=32,
        max_requests=4,
        max_context=2176,
        fused_experts=fused,
        packed_experts=packed,
    ).graph
    quantizers = [call.bindings["x"] for call in graph.calls if call.kind == "quantize"]

    expected = ["normal"] if fused else ["normal", "expert_activation"]
    assert quantizers == expected * len(config.layers)
    if packed:
        for index, op in enumerate(graph.calls):
            if op.kind != "fp8_expert_swiglu":
                continue
            pack, down = graph.calls[index - 1], graph.calls[index + 1]
            assert pack.kind == "expert_pack" and down.kind == "expert_partial"
            assert pack.bindings["packed"] == op.bindings["x"]
            assert op.bindings["out"] == down.bindings["x"]
            assert all(
                call.bindings["expert_offsets"] == pack.bindings["expert_offsets"]
                for call in (op, down)
            )


def test_nvfp4_payload_comparator_checks_each_packed_nibble():
    from akas.ops.attention.validation import _check_nvfp4_payload

    actual = np.array([0xF0, 0x0E], dtype=np.uint8)
    reference = np.array([0xE0, 0x0D], dtype=np.uint8)
    _check_nvfp4_payload(actual, reference)

    with pytest.raises(AssertionError):
        _check_nvfp4_payload(
            np.array([0xC0], dtype=np.uint8), np.array([0xE0], dtype=np.uint8)
        )
    with pytest.raises(AssertionError):
        _check_nvfp4_payload(
            np.array([0x08], dtype=np.uint8), np.array([0x00], dtype=np.uint8)
        )
