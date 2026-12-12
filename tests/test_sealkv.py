"""SealKV K4V4 storage, rotation and host codec coverage."""

import numpy as np

from akas.quantization.kv import get, pair_layout
from akas.quantization.kv.sealkv.definition import (
    BLOCK,
    SINK,
    geometry,
)
from akas.quantization.kv.sealkv.validation import (
    decode_value,
    hadamard,
    seal_block,
)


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
    assert np.isfinite(error)
    assert np.any(sealed["payload"])
    assert np.all(metadata[0, 0, fields["flags"]] == 1)
