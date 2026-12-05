"""Independent NumPy implementation of the NF12 format."""

import numpy as np


def _bits(values):
    from tensor.runtime.dtypes import encode_bfloat16

    values = np.asarray(values)
    if values.dtype == np.uint16:
        return values
    if values.dtype == np.int16:
        return values.view(np.uint16)
    return encode_bfloat16(values.astype(np.float32))


def _to_groups(bits):
    rows, depth = bits.shape
    nb, kb = rows // 16, depth // 64
    groups = np.empty((nb, kb, 4, 32, 8), dtype=np.uint16)
    for atom in range(4):
        for lane in range(32):
            g, t = lane // 4, lane % 4
            r = np.arange(nb) * 16 + g
            c = np.arange(kb) * 64 + atom * 16 + 2 * t
            groups[:, :, atom, lane, 0] = bits[r[:, None], c[None, :]]
            groups[:, :, atom, lane, 1] = bits[r[:, None], c[None, :] + 1]
            groups[:, :, atom, lane, 2] = bits[r[:, None] + 8, c[None, :]]
            groups[:, :, atom, lane, 3] = bits[r[:, None] + 8, c[None, :] + 1]
            groups[:, :, atom, lane, 4] = bits[r[:, None], c[None, :] + 8]
            groups[:, :, atom, lane, 5] = bits[r[:, None], c[None, :] + 9]
            groups[:, :, atom, lane, 6] = bits[r[:, None] + 8, c[None, :] + 8]
            groups[:, :, atom, lane, 7] = bits[r[:, None] + 8, c[None, :] + 9]
    return groups.reshape(-1, 8)


def _from_groups(groups, rows, depth):
    nb, kb = rows // 16, depth // 64
    groups = groups.reshape(nb, kb, 4, 32, 8)
    bits = np.empty((rows, depth), dtype=np.uint16)
    for atom in range(4):
        for lane in range(32):
            g, t = lane // 4, lane % 4
            r = np.arange(nb) * 16 + g
            c = np.arange(kb) * 64 + atom * 16 + 2 * t
            bits[r[:, None], c[None, :]] = groups[:, :, atom, lane, 0]
            bits[r[:, None], c[None, :] + 1] = groups[:, :, atom, lane, 1]
            bits[r[:, None] + 8, c[None, :]] = groups[:, :, atom, lane, 2]
            bits[r[:, None] + 8, c[None, :] + 1] = groups[:, :, atom, lane, 3]
            bits[r[:, None], c[None, :] + 8] = groups[:, :, atom, lane, 4]
            bits[r[:, None], c[None, :] + 9] = groups[:, :, atom, lane, 5]
            bits[r[:, None] + 8, c[None, :] + 8] = groups[:, :, atom, lane, 6]
            bits[r[:, None] + 8, c[None, :] + 9] = groups[:, :, atom, lane, 7]
    return bits


def choose_exp_base(bits):
    groups = _to_groups(bits).astype(np.uint32)
    exponents = (groups >> 7) & 255
    emin = exponents.min(axis=1)
    emax = exponents.max(axis=1)
    positive = (groups < 0x8000).all(axis=1)
    lo = np.maximum((emax.astype(np.int32) - 14) // 2, 0)
    hi = np.minimum(emin // 2, 120)
    fits = lo <= hi
    sentinel = positive & ((emin >> 1) == (emax >> 1)) & ((emin >> 1) <= 120)
    width = 122
    ok = (
        np.bincount(lo[fits], minlength=width)
        - np.bincount(hi[fits] + 1, minlength=width)
    ).cumsum()[:121]
    ok = ok - np.bincount(emin[sentinel] >> 1, minlength=121)
    return int(np.argmax(ok))


def encode(values):
    """Encode a BF16 matrix into canonical NF12 packed bytes and escapes."""
    bits = _bits(values)
    rows, depth = bits.shape
    if rows % 16 or depth % 64:
        raise ValueError("NF12 requires N%16 and K%64")
    groups = _to_groups(bits)
    exp_base = choose_exp_base(bits)
    raw = groups.astype(np.uint32)
    exponents = (raw >> 7) & 255
    offsets = exponents.astype(np.int32) - 2 * exp_base
    inside = ((offsets >= 0) & (offsets <= 15)).all(axis=1)
    o1 = (offsets >> 1) & 7
    signs = raw >> 15
    meta = (
        (signs[:, 0::2] << 7) | (signs[:, 1::2] << 6) | (o1[:, 1::2] << 3) | o1[:, 0::2]
    )
    escaped = ~inside | (meta == 0).all(axis=1)
    encoded = np.concatenate((meta, raw & 255), axis=1).astype(np.uint8)
    escape_ids = np.flatnonzero(escaped)
    escape_rows = np.zeros((escape_ids.size, 12), dtype=np.uint8)
    indices = np.arange(escape_ids.size, dtype=np.uint32)
    escape_rows[:, 4:8] = (
        indices[:, None] >> np.array([0, 8, 16, 24], dtype=np.uint32)
    ).astype(np.uint8)
    encoded[escape_ids] = escape_rows
    escapes = groups[escape_ids].view(np.int16).reshape(-1, 8)
    atoms = encoded.reshape(-1, 4, 32, 12)
    plane0 = atoms[..., :4].transpose(0, 2, 1, 3).reshape(-1, 1, 512)
    planes12 = (
        atoms[..., 4:]
        .reshape(-1, 2, 2, 32, 8)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, 2, 512)
    )
    packed = np.concatenate((plane0, planes12), axis=1).reshape(rows, depth * 3 // 2)
    return packed, escapes, exp_base


def decode(packed, escapes, exp_base, rows=None, depth=None):
    """Decode canonical NF12 storage back to BF16 bit patterns."""
    packed = np.asarray(packed, dtype=np.uint8)
    rows = packed.shape[0] if rows is None else rows
    depth = packed.shape[1] * 2 // 3 if depth is None else depth
    atoms = packed.reshape(-1, 3, 512).astype(np.uint32)
    meta = atoms[:, 0].reshape(-1, 32, 4, 4).transpose(0, 2, 1, 3).reshape(-1, 4)
    low = atoms[:, 1:].reshape(-1, 2, 32, 2, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 8)
    high = np.empty_like(low)
    high[:, 0::2] = (meta & 0x87) + exp_base
    high[:, 1::2] = (((meta << 1) & 0x80) | ((meta >> 3) & 0x07)) + exp_base
    values = ((high << 8) | low).astype(np.uint16)
    escaped = (meta == 0).all(axis=1)
    if np.any(escaped):
        indices = (
            low[escaped, 0]
            | (low[escaped, 1] << 8)
            | (low[escaped, 2] << 16)
            | (low[escaped, 3] << 24)
        )
        values[escaped] = np.asarray(escapes, dtype=np.int16)[indices].view(np.uint16)
    return _from_groups(values, rows, depth)


def validation(kind, parameters, signature):
    raise ValueError("NF12 is qualified through its codec round-trip tests")
