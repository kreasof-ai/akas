"""Independent native Majorana decode references used by operation qualification."""

import numpy as np


def hadamard12():
    chi = (0, 1, -1, -1, 1)
    q = np.asarray(
        [[chi[(i - j) % 5] for j in range(5)] for i in range(5)], dtype=np.float64
    )
    c = np.zeros((6, 6), dtype=np.float64)
    c[0, 1:] = 1.0
    c[1:, 0] = 1.0
    c[1:, 1:] = q
    a = np.asarray(((1.0, 1.0), (1.0, -1.0)))
    b = np.asarray(((1.0, -1.0), (-1.0, -1.0)))
    return np.kron(c, a) + np.kron(np.eye(6, dtype=np.float64), b)


def _walsh(size):
    order = np.arange(size)
    parity = np.zeros((size, size), dtype=np.int64)
    for bit in range(size.bit_length() - 1):
        parity ^= ((order[:, None] >> bit) & 1) & ((order[None, :] >> bit) & 1)
    return np.where(parity, -1.0, 1.0) / np.sqrt(size)


def _transform_last(values, block, hadamard):
    """The released radix-12 Hadamard transform on the final axis."""
    *prefix, length = values.shape
    if block == 0 or block == length:
        if length & (length - 1):
            radix = 12 if length % 12 == 0 else 20
            if radix != 12:
                raise ValueError("unsupported validation radix")
            width = length // radix
            work = values.reshape(*prefix, radix, width)
            work = work @ _walsh(width)
            work = np.einsum("ij,...jk->...ik", hadamard, work) / np.sqrt(radix)
            return work.reshape(*prefix, length)
        return values @ _walsh(length)
    width = block // 12
    work = values.reshape(*prefix, length // block, 12, width)
    work = work @ _walsh(width)
    work = np.einsum("ij,...jk->...ik", hadamard, work) / np.sqrt(12)
    return work.reshape(*prefix, length)


def _byte(raw, offset):
    return int(raw[offset])


def _u16(raw, offset):
    return _byte(raw, offset) | _byte(raw, offset + 1) << 8


def _f16(raw, offset):
    return float(np.array([_u16(raw, offset)], dtype=np.uint16).view(np.float16)[0])


def _f32(raw, offset):
    return float(np.frombuffer(raw[offset : offset + 4].tobytes(), dtype="<f4")[0])


def _sign(raw, offset, index):
    bit = (_byte(raw, offset + index // 8) >> (7 - index % 8)) & 1
    return 1.0 if bit else -1.0


def _decode_expert(values, p, subpart, expert):
    descriptions = values["descriptions"].reshape(-1, 128, 12)
    row = descriptions[p.get("subpart", 0), expert]
    kind = int(row[0])
    if kind == 2:
        return np.asarray(values["fp4"][int(row[10])], dtype=np.float16)
    if kind < 0:
        return None
    lut_code, tbits, vector = int(row[1]), int(row[2]), int(row[3])
    trellis, gamma_base = int(row[4]), int(row[5])
    scale = _f32(values["native"].view(np.uint8), int(row[6]))
    su_base, sv_base, words = int(row[7]), int(row[8]), int(row[9])
    m, n = p["m"], p["n"]
    tiles_n = n // 16
    steps = 256 // vector
    raw = values["native"].view(np.uint8)
    lut = values["lut"]
    wave = values["wave"]
    blocks = np.empty((p["tiles"], 16, 16), dtype=np.float32)
    for tile in range(p["tiles"]):
        start = trellis + tile * words * 2
        packed = raw[start : start + words * 2].reshape(words, 2)[:, ::-1]
        bits = np.unpackbits(packed, axis=None)
        stream_bits = steps * tbits
        tail = 16 - tbits
        bits = np.concatenate((bits[:stream_bits], bits[:tail]))
        indexes = np.arange(steps)[:, None] * tbits + np.arange(16)[None, :]
        states = (bits[indexes].astype(np.int64) << np.arange(15, -1, -1)).sum(axis=1)
        decoded = lut[lut_code, states].astype(np.float32)
        if vector == 1:
            block = decoded[:, 0].reshape(16, 16)
        else:
            block = decoded.reshape(16, 16)
        gamma = _f16(raw, gamma_base + int(wave[tile]) * 2)
        blocks[tile] = block * gamma * scale
    rb, cb = m // 16, n // 16
    matrix = blocks.reshape(rb, cb, 16, 16).transpose(0, 2, 1, 3).reshape(m, n)
    matrix = _transform_last(
        matrix, p["block_in"], values["lut"][p["lut_rows"] - 1, :144, 0].reshape(12, 12)
    )
    matrix = matrix * np.asarray(
        [_sign(raw, su_base, column) for column in range(n)], dtype=np.float32
    )
    matrix = _transform_last(
        matrix.T.copy(),
        p["block_out"],
        values["lut"][p["lut_rows"] - 1, :144, 0].reshape(12, 12),
    ).T
    matrix = (
        matrix
        * np.asarray([_sign(raw, sv_base, row) for row in range(m)], dtype=np.float32)[
            :, None
        ]
    )
    return matrix.astype(np.float16)


def _layout_synthetic(values, p, subpart):
    """Populate one deterministic native expert at the start of the buffers."""
    raw = values["native"].view(np.uint8)
    descriptions = values["descriptions"].reshape(-1, 128, 12)
    m, n = p["m"], p["n"]
    if p["part"] == "gate":
        words = 20
    elif p["part"] == "up":
        words = 48
    elif p["part"] == "w13":
        words = 20 if subpart == 0 else 48
    else:
        words = 64
    tiles = p["tiles"]
    trellis = 0
    gamma_base = tiles * words * 2
    scale_base = gamma_base + 2
    su_base = scale_base + 4
    sv_base = su_base + n // 8
    end = sv_base + m // 8
    if end > raw.size:
        raise ValueError("synthetic native fixture exceeds its payload")
    rng = np.random.default_rng(17 + subpart)
    raw[trellis:gamma_base] = rng.integers(0, 256, gamma_base - trellis, dtype=np.uint8)
    raw[gamma_base : gamma_base + 2] = np.asarray([0x00, 0x3C], dtype=np.uint8)
    raw[scale_base : scale_base + 4] = np.asarray([1.0], dtype="<f4").view(np.uint8)
    raw[su_base:sv_base] = 0xFF
    raw[sv_base:end] = 0xFF
    values["wave"][:] = 0
    values["lut"][:] = (
        np.arange(values["lut"].size, dtype=np.float32).reshape(values["lut"].shape)
        % 17
        - 8
    ) / 16
    values["lut"][values["lut"].shape[0] - 1, :144, 0] = hadamard12().reshape(-1)
    if p["part"] == "gate":
        lut_code, tbits, vector = 0, 5, 4
    elif p["part"] == "up":
        lut_code, tbits, vector = 1, 3, 1
    elif p["part"] == "w13":
        lut_code, tbits, vector = (1, 3, 1) if subpart else (0, 5, 4)
    else:
        lut_code, tbits, vector = 2, 4, 1
    subpart = p.get("subpart", subpart)
    descriptions[subpart, 0] = (
        0 if vector == 1 else 1,
        lut_code,
        tbits,
        vector,
        trellis,
        gamma_base,
        scale_base,
        su_base,
        sv_base,
        words,
        -1,
        0,
    )
    return end


def validation_case(parameters, signature):
    """Build a small deterministic native bank inside the operation's ABI."""
    from akas.validation import ValidationCase

    values = {}
    for spec in signature:
        shape = tuple(spec["shape"])
        dtype = spec["dtype"]
        values[spec["name"]] = np.zeros(shape, dtype=dtype)
    p = dict(parameters)
    p.setdefault("subparts", 1)
    p.setdefault("subpart", 0)
    values["counts"][0] = 1
    for subpart in range(p["subparts"]):
        _layout_synthetic(values, p, subpart)
    # Exercise the FP4 exception path when the compiled bank has one.
    fp4 = values["fp4"]
    if fp4.shape[1:] == (p["m"], p["n"]):
        descriptions = values["descriptions"].reshape(p["subparts"], -1, 12)
        descriptions[0, 1, :11] = (2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
        values["counts"][1] = 1
        rng = np.random.default_rng(23)
        fp4[:] = rng.normal(0, 0.02, fp4.shape).astype(np.float16)
    expected = dict(values)
    out = np.zeros_like(values["out"])
    for subpart in range(p["subparts"]):
        for expert in np.flatnonzero(values["counts"]):
            decoded = _decode_expert(values, p, subpart, int(expert))
            if decoded is None:
                continue
            if p["part"] == "w13":
                out.reshape(p["experts"], p["columns"], p["depth"])[
                    expert, subpart::2, :
                ] = decoded
            else:
                out.reshape(p["experts"], p["columns"], p["depth"])[expert] = decoded
    expected["out"] = out
    return ValidationCase(values, expected, rtol=2e-3, atol=2e-3)


VALIDATIONS = {}
