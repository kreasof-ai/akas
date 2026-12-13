"""SealKV K4V4 storage, rotation and host codec coverage."""

import numpy as np
import pytest

from akas.quantization.kv import get, pair_layout
from akas.quantization.kv.sealkv.definition import (
    BLOCK,
    SINK,
    geometry,
)
from akas.quantization.kv.sealkv.validation import (
    canonical_validation,
    decode_value,
    decode_plane,
    hadamard,
    seal_block,
)


def test_dense_reference_checks_causal_boundary_and_last_active_query():
    chunk = 96
    p = dict(r=chunk, h=4, kh=2, d=64, chunk=chunk, capacity=4096, dense_prefill=True)
    args = [
        dict(name=name, shape=shape, dtype=dtype)
        for name, shape, dtype in (
            ("q", (chunk, 256), "float32"),
            ("keys", (chunk, 128), "float32"),
            ("values", (chunk, 128), "float32"),
            ("enabled", (chunk,), "int32"),
            ("positions", (chunk,), "int32"),
            ("out", (chunk * 256,), "float32"),
        )
    ]
    case = canonical_validation("attention", p, args)
    x = case.arguments
    q = x["q"].reshape(chunk, 4, 64).transpose(1, 0, 2)
    k, v = (
        a.reshape(chunk, 2, 64).transpose(1, 0, 2).repeat(2, axis=0)
        for a in (x["keys"], x["values"])
    )
    scores = (q @ k.transpose(0, 2, 1)) / 8
    scores[:, *np.triu_indices(chunk, 1)] = -np.inf
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    out = ((weights / weights.sum(axis=-1, keepdims=True)) @ v).transpose(1, 0, 2)
    out[-1] = 0
    check = case.comparators["out"]
    check(out.ravel(), case.expected["out"])
    for row in (64, chunk - 2, chunk - 1):
        corrupted = out.copy()
        corrupted[row, 3, 0] += 1
        with pytest.raises(AssertionError):
            check(corrupted.ravel(), case.expected["out"])


def test_sealkv_storage_and_balanced_hadamard_roundtrip():
    shape = (2, 8, 2176, 64)
    storage = get("sealkv").storage(shape, provider="cuda")
    assert storage.values.shape == (2, 8, 1792, 32)
    assert storage.values.dtype == "uint8"
    assert storage.metadata[0].shape == (2, 8, 60928)
    assert storage.metadata[0].dtype == "uint8"
    assert [spec.shape for spec in pair_layout("sealkv", shape, provider="cuda")] == [
        storage.values.shape,
        storage.values.shape,
        storage.metadata[0].shape,
        storage.metadata[0].shape,
    ]
    rng = np.random.default_rng(0)
    values = rng.normal(size=(4, 64)).astype(np.float32)
    restored = hadamard(hadamard(values), inverse=True)
    np.testing.assert_allclose(restored, values, rtol=1e-6, atol=1e-6)


def test_sealkv_long_context_storage_is_not_limited_to_small_strides():
    shape = (1, 8, 131072, 64)
    storage = get("sealkv").storage(shape, provider="cuda")
    assert storage.values.shape == (1, 8, 130688, 32)
    assert storage.metadata[0].shape == (1, 8, 906808)


def test_decode_search_uses_fp32_baseline_and_accepts_archived_mma_stages():
    from akas.kernels.definition import definition

    spec = dict(
        kind="attention_partial",
        contract="reference",
        phase="decode",
        parameters=dict(r=4, h=32, kh=8, kv_dtype="sealkv", d=64, capacity=40960),
    )
    assert definition(spec)[0].factory == "attention_partial"
    mma, schedule = definition(
        spec, dict(implementation="akas.quantization.kv.sealkv.attention_mma", stages=1)
    )
    assert schedule == {"stages": 1}
    assert dict(mma.space)["stages"] == (2,)


def test_split_oracle_matches_dense_attention_at_sealed_and_ring_boundaries():
    from akas.quantization.kv.sealkv.validation import decode_cache

    capacity, splits = 533, 7
    p = dict(r=2, kh=2, h=4, d=64, capacity=capacity, splits=splits)
    storage = get("sealkv").storage((2, 2, capacity, 64), provider="cuda")
    signature = [
        dict(name=name, shape=shape, dtype=dtype)
        for name, shape, dtype in [
            ("q", (2, 256), "float32"),
            ("kc", storage.values.shape, "uint8"),
            ("vc", storage.values.shape, "uint8"),
            ("ks", storage.metadata[0].shape, "uint8"),
            ("vs", storage.metadata[0].shape, "uint8"),
            ("out", (2 * 4 * splits * 66,), "float32"),
            ("positions", (2,), "int32"),
            ("enabled", (2,), "int32"),
        ]
    ]
    case = canonical_validation("attention_partial", p, signature)
    x = case.arguments
    parts = case.expected["out"].reshape(2, 4, splits, 66)
    assert np.isneginf(parts[1, :, :, 64]).all()
    np.testing.assert_array_equal(parts[1, :, :, :64], 0)
    np.testing.assert_array_equal(parts[1, :, :, 65], 0)
    keys, values = [
        decode_cache(x[name + "c"], x[name + "s"], capacity)[0].repeat(2, axis=0)
        for name in ("k", "v")
    ]
    scores = np.einsum("hd,htd->ht", x["q"][0].reshape(4, 64).astype(float), keys) / 8
    stride = (capacity + splits - 1) // splits
    for i in range(splits):
        tile = slice(i * stride, (i + 1) * stride)
        peak = scores[:, tile].max(axis=1)
        weights = np.exp(scores[:, tile] - peak[:, None])
        expected = np.einsum("ht,htd->hd", weights, values[:, tile])
        np.testing.assert_allclose(parts[0, :, i, :64], expected, atol=1e-6)
        np.testing.assert_allclose(parts[0, :, i, 64], peak, atol=1e-6)
        np.testing.assert_allclose(parts[0, :, i, 65], weights.sum(axis=1), atol=1e-5)
    assert storage.metadata[0].dtype == "uint8"


def test_sealkv_host_block_seal_roundtrips_storage():
    capacity, depth = 512, 64
    fields = geometry(capacity, depth)
    rng = np.random.default_rng(7)
    block = hadamard(rng.normal(size=(BLOCK, depth)).astype(np.float32))
    sealed = seal_block(block)
    values = np.zeros((1, 1, max(1, fields["sealed"]), depth // 2), dtype=np.uint8)
    metadata = np.zeros((1, 1, fields["stride"]), dtype=np.uint8)
    values[0, 0, :BLOCK] = sealed["payload"]
    for token in range(BLOCK):
        offset = fields["scales"] + token * 2
        metadata[0, 0, offset] = sealed["scales"][token] & 255
        metadata[0, 0, offset + 1] = (sealed["scales"][token] >> 8) & 255
    metadata[0, 0, fields["means"] : fields["means"] + 64] = sealed["mean"]
    metadata[0, 0, fields["means"] + 64] = sealed["mean_scale"] & 255
    metadata[0, 0, fields["means"] + 65] = (sealed["mean_scale"] >> 8) & 255
    metadata[0, 0, fields["flags"]] = 1
    metadata[0, 0, 0:4] = np.array([SINK + BLOCK, 0, 0, 0], dtype=np.uint8)
    decoded = np.zeros_like(block)
    for token in range(BLOCK):
        for channel in range(depth):
            decoded[token, channel] = decode_value(
                values,
                metadata,
                0,
                0,
                SINK + token,
                channel,
                capacity,
                depth,
            )
    error = np.sqrt(np.mean((decoded - block) ** 2))
    np.testing.assert_array_equal(
        decode_plane(values, metadata, 0, 0, capacity)[SINK : SINK + BLOCK], decoded
    )
    assert np.isfinite(error)
    assert np.any(sealed["payload"])
    assert np.all(metadata[0, 0, fields["flags"]] == 1)


def test_crossing_block_matches_dense_seal():
    from akas.quantization.kv.sealkv.validation import bf16_bits, simulate_seal

    capacity, chunk, split = 1024, 512, 7
    layout = geometry(capacity)
    rng = np.random.default_rng(31)
    dense = rng.normal(size=(chunk, 64)).astype("float32")
    p = dict(capacity=capacity, r=chunk, chunk=chunk, kh=1, d=64, prerotated=True)

    def seal_at(first):
        plane = np.zeros((1, 1, layout["stride"]), dtype=np.uint8)
        prior = dense[SINK:first]
        begin = layout["window"]
        plane[0, 0, begin : begin + prior.size * 2] = (
            bf16_bits(prior).view("uint8").ravel()
        )
        payload = np.zeros((1, 1, layout["sealed"], 32), dtype=np.uint8)
        rows = np.arange(chunk, dtype=np.int32) + first
        inputs = np.roll(dense, -first, axis=0)
        return simulate_seal(
            p,
            dict(
                keys=inputs,
                values=inputs,
                positions=rows,
                enabled=rows <= 384,
                kc=payload,
                vc=payload,
                ks=plane,
                vs=plane,
            ),
        )

    full = seal_at(0)
    crossing = seal_at(SINK + split)
    for key in ("kc", "vc"):
        assert np.any(full[key])
        np.testing.assert_array_equal(crossing[key], full[key])
    for key in ("ks", "vs"):
        np.testing.assert_array_equal(
            crossing[key][:, :, layout["scales"] :], full[key][:, :, layout["scales"] :]
        )
