"""Independent host reconstruction and pair-conversion references for NVFP4."""

import numpy as np

from akas.quantization.host import decode_storage, encode_storage

LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def decode(payload, scales):
    """Decode packed E2M1 payloads and E4M3 block-16 scales."""
    payload = np.asarray(payload, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    codes = np.stack((payload & 15, payload >> 4), axis=-1).reshape(
        *payload.shape[:-1], payload.shape[-1] * 2
    )
    magnitudes = LEVELS[codes & 7]
    values = np.where(codes < 8, magnitudes, -magnitudes).astype(np.float32)
    factors = np.repeat(decode_storage(scales), 16, axis=-1)
    return values * factors


def encode(values):
    """Encode BF16-rounded values as packed E2M1 and E4M3 block-16 scales."""
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

    values = decode_bfloat16(encode_bfloat16(np.asarray(values, dtype=np.float32)))
    depth = values.shape[-1]
    blocks = values.reshape(*values.shape[:-1], depth // 16, 16)
    maximum = np.max(np.abs(blocks), axis=-1)
    raw_scales = np.clip(maximum / np.float32(6.0), 2.0**-9, 448.0)
    scale_bits = encode_storage(raw_scales)
    scales = decode_storage(scale_bits)
    scaled = np.abs(blocks) / scales[..., None]
    codes = (
        (scaled > 0.25).astype(np.uint8)
        + (scaled >= 0.75).astype(np.uint8)
        + (scaled > 1.25).astype(np.uint8)
        + (scaled >= 1.75).astype(np.uint8)
        + (scaled > 2.5).astype(np.uint8)
        + (scaled >= 3.5).astype(np.uint8)
        + (scaled > 5.0).astype(np.uint8)
    )
    signs = (blocks.view(np.uint32) >> 31).astype(np.uint8) << 3
    codes = (codes | signs).reshape(*values.shape[:-1], depth // 2, 2)
    payload = codes[..., 0] | (codes[..., 1] << 4)
    return payload, scale_bits


def validation(kind, parameters, signature):
    from akas.validation import ValidationCase, sample_arguments

    p = parameters
    slots, heads, depth, capacity = (
        p[name] for name in ("slots", "kv_heads", "d", "capacity")
    )
    chunk = p.get("chunk", 1)
    rows = slots * chunk
    values = sample_arguments(signature)
    expected = {name: value.copy() for name, value in values.items()}
    if kind == "kv_decode":
        for name in ("ks", "vs"):
            values[name][:] = np.asarray(values[name]) & 0x7E
            expected[name][:] = values[name]
        for payload, scales, output in (
            ("kc", "ks", "keys"),
            ("vc", "vs", "values"),
        ):
            expected[output][:] = decode(values[payload], values[scales]).reshape(
                slots, heads, capacity, depth
            )
        return ValidationCase(values, expected, rtol=0, atol=0)

    values["positions"][:] = np.arange(rows, dtype=np.int32) % capacity
    values["active"][:] = np.arange(rows) % 3 != 1
    values["keys"][:] = values["keys"].reshape(rows, heads, depth)
    values["values"][:] = values["values"].reshape(rows, heads, depth)
    for row in range(rows):
        if not values["active"][row]:
            continue
        slot, position = row // chunk, int(values["positions"][row])
        for source, payload, scales in (
            ("keys", "kc", "ks"),
            ("values", "vc", "vs"),
        ):
            encoded, factors = encode(values[source][row])
            expected[payload][slot, :, position] = encoded
            expected[scales][slot, :, position] = factors
    expected["keys"] = values["keys"].reshape(rows, heads * depth)
    expected["values"] = values["values"].reshape(rows, heads * depth)
    return ValidationCase(values, expected, rtol=0, atol=0)
