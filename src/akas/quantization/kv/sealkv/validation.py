"""Independent host reference for the SealKV K4V4 storage and attention."""

import numpy as np


def codebook():
    from akas.quantization.kv.sealkv.kernel import CODEBOOK_BF16

    bits = np.frombuffer(CODEBOOK_BF16, dtype="<u2").astype(np.uint32)
    return (bits << 16).view(np.float32)


def bf16(values):
    """Round float32 to BF16 (round-to-nearest-even) and back to float32."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) & np.uint32(
        0xFFFF0000
    )
    return rounded.view(np.float32)


def bf16_bits(values):
    return (np.asarray(bf16(values), dtype=np.float32).view(np.uint32) >> 16).astype(
        np.uint16
    )


def signs():
    from akas.quantization.kv.sealkv.definition import DEPTH
    from akas.quantization.kv.sealkv.kernel import SIGNS_HI, SIGNS_LO

    result = np.ones(DEPTH, dtype=np.float32)
    for index in range(DEPTH):
        mask = SIGNS_LO if index < 32 else SIGNS_HI
        shift = index if index < 32 else index - 32
        if (mask >> shift) & 1:
            result[index] = -1.0
    return result


def hadamard(values, *, inverse=False):
    """Normalized 64-point Walsh-Hadamard with SealKV's balanced signs."""
    from akas.quantization.kv.sealkv.definition import DEPTH

    x = np.array(values, dtype=np.float32, copy=True)
    if inverse:
        x = x * signs()
    width = 1
    while width < DEPTH:
        for start in range(0, DEPTH, width * 2):
            left = x[..., start : start + width].copy()
            right = x[..., start + width : start + 2 * width].copy()
            x[..., start : start + width] = left + right
            x[..., start + width : start + 2 * width] = left - right
        width *= 2
    x = x * np.float32(0.125)
    if not inverse:
        x = x * signs()
    return x


def _header(metadata, slot, head):
    raw = metadata[slot, head, :4]
    return int(raw[0]) | int(raw[1]) << 8 | int(raw[2]) << 16 | int(raw[3]) << 24


def _bf16_at(buffer, slot, head, offset):
    bits = int(buffer[slot, head, offset]) | int(buffer[slot, head, offset + 1]) << 8
    return np.array(bits << 16, dtype=np.uint32).view(np.float32)


def decode_value(values, metadata, slot, head, position, channel, capacity, depth=64):
    from akas.quantization.kv.sealkv.definition import (
        BLOCK,
        MEAN_RECORD,
        SINK,
        WINDOW,
        geometry,
    )

    fields = geometry(capacity, depth)
    if position < SINK:
        offset = fields["sink"] + (position * depth + channel) * 2
        return _bf16_at(metadata, slot, head, offset)
    row = position - SINK
    block = row // BLOCK
    sealed_flag = (
        metadata[slot, head, fields["flags"] + block]
        if 0 <= block < max(1, fields["sealed"] // BLOCK)
        else 0
    )
    if position >= SINK and position < SINK + fields["sealed"] and sealed_flag:
        byte = int(values[slot, head, row, channel // 2])
        first = (byte >> ((channel & 1) * 4)) & 15
        next_channel = (channel + 1) % depth
        next_byte = int(values[slot, head, row, next_channel // 2])
        second = (next_byte >> ((next_channel & 1) * 4)) & 15
        third_channel = (channel + 2) % depth
        third_byte = int(values[slot, head, row, third_channel // 2])
        third = (third_byte >> ((third_channel & 1) * 4)) & 15
        state = first | (second << 4) | ((third & 3) << 8)
        scale = _bf16_at(metadata, slot, head, fields["scales"] + row * 2)
        mean_offset = fields["means"] + block * MEAN_RECORD
        mean_byte = int(metadata[slot, head, mean_offset + channel // 2])
        mean_code = (mean_byte >> ((channel & 1) * 4)) & 15
        mean_scale = _bf16_at(metadata, slot, head, mean_offset + 64)
        return codebook()[state] * scale + mean_scale * np.float32(mean_code - 8)
    ring = (position - SINK) % WINDOW
    offset = fields["window"] + (ring * depth + channel) * 2
    return _bf16_at(metadata, slot, head, offset)


def _bf16_values(low, high):
    bits = (low.astype(np.uint32) | (high.astype(np.uint32) << 8)) << 16
    return bits.view(np.float32)


def decode_plane(values, metadata, slot, head, capacity, depth=64, end=None):
    """Vectorized host decode of one (slot, head) cache plane."""
    from akas.quantization.kv.sealkv.definition import (
        BLOCK,
        MEAN_RECORD,
        SINK,
        WINDOW,
        geometry,
    )

    fields = geometry(capacity, depth)
    end = capacity if end is None else min(end, capacity)
    plane = metadata[slot, head]
    dense = plane[fields["sink"] : fields["scales"]].reshape(-1, depth, 2)
    raw = _bf16_values(dense[..., 0], dense[..., 1])
    result = np.empty((end, depth), dtype=np.float32)
    result[:SINK] = raw[: min(SINK, end)]
    if end <= SINK:
        return result
    rows = np.arange(end - SINK)
    result[SINK:] = raw[SINK + rows % WINDOW]
    rows = rows[: fields["sealed"]]
    rows = rows[plane[fields["flags"] + rows // BLOCK] != 0]
    table = codebook()

    def nibbles(data):
        return np.stack((data & 15, data >> 4), axis=-1).reshape(-1, depth)

    # Bound temporary storage even when validating several 131K slots.
    for begin in range(0, len(rows), 4096):
        row = rows[begin : begin + 4096]
        code = nibbles(values[slot, head, row]).astype(np.uint16)
        state = (
            code
            | (np.roll(code, -1, axis=1) << 4)
            | ((np.roll(code, -2, axis=1) & 3) << 8)
        )
        offset = fields["scales"] + row * 2
        scale = _bf16_values(plane[offset], plane[offset + 1])
        base = fields["means"] + row // BLOCK * MEAN_RECORD
        means = nibbles(plane[base[:, None] + np.arange(depth // 2)])
        mean_scale = _bf16_values(plane[base + 64], plane[base + 65])
        result[SINK + row] = table[state] * scale[:, None] + mean_scale[:, None] * (
            means.astype(np.float32) - 8.0
        )
    return result


def decode_slot(values, metadata, slot, capacity, depth=64, end=None):
    return np.stack(
        [
            decode_plane(values, metadata, slot, head, capacity, depth, end)
            for head in range(values.shape[1])
        ]
    )


def decode_cache(values, metadata, capacity, depth=64, end=None):
    slots, heads = values.shape[:2]
    end = capacity if end is None else min(end, capacity)
    result = np.zeros((slots, heads, end, depth), dtype=np.float32)
    for slot in range(slots):
        for head in range(heads):
            for position in range(end):
                for channel in range(depth):
                    result[slot, head, position, channel] = decode_value(
                        values, metadata, slot, head, position, channel, capacity, depth
                    )
    return result


def viterbi(values, table=None):
    """Two-pass circular CPTC-4 search, mirroring the device encoder."""
    table = codebook() if table is None else table
    w = np.asarray(values, dtype=np.float32)
    costs = np.zeros(64, dtype=np.float32)
    back = np.zeros((64, 64), dtype=np.uint8)
    states = np.arange(64)[:, None]
    contexts = (np.arange(16) << 2) | (states >> 4)
    centers = table[(states & 15) | (contexts << 4)]

    def advance(column, step):
        # Evaluate all predecessors at once. The CUDA encoder contracts
        # cost + delta * delta; round only once to FP32 before argmin.
        delta = (w[column] - centers).astype(np.float64)
        candidates = (costs[contexts] + delta * delta).astype(np.float32)
        back[step] = candidates.argmin(axis=1)
        return candidates.min(axis=1)

    for step in range(64):
        column = 31 - step if step < 32 else 95 - step
        costs = advance(column, step)
    terminal = 0
    best = costs[0]
    for state in range(64):
        if costs[state] < best:
            best = costs[state]
            terminal = state
    state = terminal
    for step in range(32):
        index = 63 - step
        k = int(back[index, state])
        state = (state >> 4) | (k << 2)
    middle = state
    costs = np.full(64, np.float32(3.4e38), dtype=np.float32)
    costs[middle] = 0.0
    for step in range(64):
        costs = advance(63 - step, step)
    symbols = np.zeros(64, dtype=np.uint8)
    state = middle
    for step in range(64):
        index = 63 - step
        symbols[index] = state & 15
        k = int(back[index, state])
        state = (state >> 4) | (k << 2)
    return symbols


def seal_block(block, table=None):
    """Seal one role's [16, 64] rotated block into storage records."""
    from akas.quantization.kv.sealkv.definition import BLOCK, DEPTH

    table = codebook() if table is None else table
    block = bf16(block)
    mean = np.zeros(DEPTH, dtype=np.float32)
    for channel in range(DEPTH):
        total = np.float32(0.0)
        for token in range(BLOCK):
            total = np.float32(total + block[token, channel])
        mean[channel] = np.float32(total * np.float32(1.0 / BLOCK))
    peak = np.float32(0.0)
    for channel in range(DEPTH):
        peak = max(peak, abs(mean[channel]))
    mean_scale = bf16(np.float32(peak / np.float32(7.0)))
    mean_scale_value = float(mean_scale)
    codes = np.zeros(DEPTH, dtype=np.uint8)
    for channel in range(DEPTH):
        if mean_scale_value == 0:
            code = 8
        else:
            code = int(np.round(mean[channel] / mean_scale_value)) + 8
        code = max(0, min(15, code))
        codes[channel] = code
        mean[channel] = np.float32(mean_scale_value * (code - 8))
    scales = np.zeros(BLOCK, dtype=np.uint16)
    payload = np.zeros((BLOCK, DEPTH // 2), dtype=np.uint8)
    for token in range(BLOCK):
        residual = block[token] - mean
        squares = residual * residual
        lanes = squares[::2] + squares[1::2]
        while lanes.size > 1:
            lower, upper = np.split(lanes, 2)
            lanes = lower + upper
        total = lanes[0]
        std = max(float(np.sqrt(np.float32(total * np.float32(1.0 / 64.0)))), 1e-12)
        scales[token] = bf16_bits(np.float32(std * 0.5))
        normalized = residual * np.float32(2.0 / std)
        symbols = viterbi(normalized, table)
        for byte in range(DEPTH // 2):
            payload[token, byte] = symbols[byte * 2] | (symbols[byte * 2 + 1] << 4)
    mean_bytes = np.zeros(64, dtype=np.uint8)
    for channel in range(0, DEPTH, 2):
        mean_bytes[channel // 2] = codes[channel] | (codes[channel + 1] << 4)
    return dict(
        payload=payload,
        scales=scales,
        mean=mean_bytes,
        mean_scale=bf16_bits(mean_scale),
    )


def simulate_cache_write(parameters, arguments):
    """Apply the device write/seal schedule to host buffers."""
    from akas.quantization.kv.sealkv.definition import (
        BLOCK,
        MEAN_RECORD,
        SINK,
        WINDOW,
        geometry,
    )

    p = parameters
    chunk = p.get("chunk", 1)
    slots = p.get("slots", p["r"] // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    fields = geometry(capacity, depth)
    sealed = fields["sealed"]
    expected = {name: np.array(value, copy=True) for name, value in arguments.items()}
    keys = arguments["keys"].reshape(slots, chunk, heads, depth)
    values = arguments["values"].reshape(slots, chunk, heads, depth)
    positions = arguments["positions"].reshape(slots, chunk)
    enabled = arguments["enabled"].reshape(slots, chunk)
    for slot in range(slots):
        first = int(positions[slot, 0])
        for head in range(heads):
            for item in range(chunk):
                if not enabled[slot, item]:
                    continue
                position = int(positions[slot, item])
                if (
                    chunk <= WINDOW
                    and position >= SINK + WINDOW
                    and position % BLOCK == 0
                    and sealed
                ):
                    end = position - (WINDOW - BLOCK)
                    if SINK + BLOCK <= end <= SINK + sealed:
                        start = end - BLOCK
                        if start >= first:
                            continue
                        block_index = (start - SINK) // BLOCK
                        mean_base = fields["means"] + block_index * MEAN_RECORD
                        for role, (source, target, codes) in enumerate(
                            (
                                (expected["ks"], expected["ks"], expected["kc"]),
                                (expected["vs"], expected["vs"], expected["vc"]),
                            )
                        ):
                            block = np.zeros((BLOCK, depth), dtype=np.float32)
                            for token in range(BLOCK):
                                ring = (start + token - SINK) % WINDOW
                                offset = fields["window"] + ring * depth * 2
                                for channel in range(depth):
                                    block[token, channel] = _bf16_at(
                                        source, slot, head, offset + channel * 2
                                    )
                            sealed_role = seal_block(block)
                            for token in range(BLOCK):
                                row = start - SINK + token
                                scale_offset = fields["scales"] + row * 2
                                target[slot, head, scale_offset] = (
                                    sealed_role["scales"][token] & 255
                                )
                                target[slot, head, scale_offset + 1] = (
                                    sealed_role["scales"][token] >> 8
                                ) & 255
                                codes[slot, head, row] = sealed_role["payload"][token]
                            target[slot, head, mean_base : mean_base + 64] = (
                                sealed_role["mean"]
                            )
                            target[slot, head, mean_base + 64] = (
                                sealed_role["mean_scale"] & 255
                            )
                            target[slot, head, mean_base + 65] = (
                                sealed_role["mean_scale"] >> 8
                            ) & 255
                            target[slot, head, mean_base + 66 : mean_base + 72] = 0
                            target[slot, head, fields["flags"] + block_index] = 1
                            target[slot, head, 0:4] = np.array(
                                [
                                    end & 255,
                                    (end >> 8) & 255,
                                    (end >> 16) & 255,
                                    (end >> 24) & 255,
                                ],
                                dtype=np.uint8,
                            )
                rotated = [
                    (
                        keys[slot, item, head]
                        if p.get("prerotated", False)
                        else hadamard(keys[slot, item, head])
                    ),
                    (
                        values[slot, item, head]
                        if p.get("prerotated", False)
                        else hadamard(values[slot, item, head])
                    ),
                ]
                for role, target in enumerate((expected["ks"], expected["vs"])):
                    if position < SINK:
                        offset = fields["sink"] + (position * depth) * 2
                    else:
                        ring = (position - SINK) % WINDOW
                        offset = fields["window"] + (ring * depth) * 2
                    bits = bf16_bits(rotated[role])
                    for channel in range(depth):
                        target[slot, head, offset + channel * 2] = bits[channel] & 255
                        target[slot, head, offset + channel * 2 + 1] = (
                            bits[channel] >> 8
                        ) & 255
    return expected


def _attention_reference(parameters, arguments, expected_cache=None):
    from akas.validation import ValidationCase

    p = parameters
    r, h, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    chunk = p.get("chunk", 1)
    slots = r // chunk
    group = h // kh
    values = arguments
    kc = values["kc"] if expected_cache is None else expected_cache["kc"]
    vc = values["vc"] if expected_cache is None else expected_cache["vc"]
    ks = values["ks"] if expected_cache is None else expected_cache["ks"]
    vs = values["vs"] if expected_cache is None else expected_cache["vs"]
    keys = decode_cache(kc, ks, capacity, depth)
    vals = decode_cache(vc, vs, capacity, depth)
    queries = values["q"].reshape(r, h, depth).astype(np.float64)
    positions = values["positions"]
    enabled = values["enabled"]
    out = np.zeros((r, h, depth), dtype=np.float32)
    for row in range(r):
        if not enabled[row]:
            continue
        slot = row // chunk
        position = min(int(positions[row]), capacity - 1)
        for head in range(h):
            kv_head = head // group
            scores = np.zeros(position + 1, dtype=np.float64)
            for index in range(position + 1):
                scores[index] = (
                    np.dot(
                        queries[row, head],
                        keys[slot, kv_head, index].astype(np.float64),
                    )
                    * depth**-0.5
                )
            scores -= scores.max()
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum()
            total = np.zeros(depth, dtype=np.float64)
            for index in range(position + 1):
                total += probabilities[index] * vals[slot, kv_head, index]
            out[row, head] = total.astype(np.float32)
    return ValidationCase(values, {**values, "out": out.reshape(-1)}, 0.02, 0.02)


def _partial_reference(parameters, arguments):
    """Host mirror of the split decode partials and their 32-key online softmax."""
    from akas.validation import ValidationCase

    p = parameters
    r, h, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    splits = p.get("splits", 16)
    group = h // kh
    kc, vc = arguments["kc"], arguments["vc"]
    ks, vs = arguments["ks"], arguments["vs"]
    keys = decode_cache(kc, ks, capacity, depth)
    vals = decode_cache(vc, vs, capacity, depth)
    queries = arguments["q"].reshape(r, h, depth).astype(np.float64)
    positions = arguments["positions"]
    enabled = arguments["enabled"]
    out = np.zeros(r * h * splits * 66, dtype=np.float32)
    for slot in range(r):
        length = min(int(positions[slot]) + 1, capacity) if enabled[slot] else 0
        span = (length + splits - 1) // splits
        for kv_head in range(kh):
            for head in range(group):
                query = queries[slot, kv_head * group + head]
                for split in range(splits):
                    begin = split * span
                    end = min((split + 1) * span, length)
                    maximum = -np.inf
                    normalizer = 0.0
                    acc = np.zeros(depth, dtype=np.float64)
                    for base in range(begin, end, 32):
                        scores = np.full(32, -np.inf, dtype=np.float64)
                        for lane in range(32):
                            index = base + lane
                            if index < end:
                                scores[lane] = (
                                    np.dot(
                                        query,
                                        keys[slot, kv_head, index].astype(np.float64),
                                    )
                                    * 0.125
                                )
                        peak = scores.max()
                        next_max = max(maximum, peak)
                        correction = np.exp(maximum - next_max)
                        probabilities = np.zeros(32, dtype=np.float64)
                        for lane in range(32):
                            if base + lane < end:
                                probabilities[lane] = np.exp(scores[lane] - next_max)
                        normalizer = normalizer * correction + probabilities.sum()
                        maximum = next_max
                        acc = acc * correction
                        for lane in range(32):
                            if base + lane < end:
                                acc += (
                                    probabilities[lane]
                                    * vals[slot, kv_head, base + lane]
                                )
                    offset = ((slot * h + kv_head * group + head) * splits + split) * 66
                    out[offset : offset + depth] = acc.astype(np.float32)
                    out[offset + 64] = maximum
                    out[offset + 65] = normalizer
    return ValidationCase(arguments, {**arguments, "out": out}, 0.02, 0.02)


def _large_cache_write(parameters, values):
    """Sampled write qualification for full-size serving geometries."""
    from akas.validation import ValidationCase
    from akas.quantization.kv.sealkv.definition import (
        BLOCK,
        SINK,
        WINDOW,
        geometry,
    )

    p = parameters
    r = p["r"]
    chunk = p.get("chunk", 1)
    slots = p.get("slots", r // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    fields = geometry(capacity, depth)
    values["positions"][:] = np.arange(r, dtype=np.int32) % chunk
    values["positions"][:] += np.repeat(np.arange(slots, dtype=np.int32) * chunk, chunk)
    values["enabled"][:] = 1
    if r > 1:
        values["enabled"][-1] = 0
    for name in ("kc", "vc", "ks", "vs"):
        values[name][:] = 0
    inputs = {name: values[name] for name in ("keys", "values", "positions", "enabled")}
    expected = dict(values)
    names = ("kc", "vc", "ks", "vs")
    for name in names:
        # Mapped qualification rewrites the selected slots of a full local
        # reference.  Keep the sampled placeholder shape-compatible without
        # allocating another full-size cache; comparators own the actual check.
        expected[name] = np.broadcast_to(
            np.array(1, dtype=values[name].dtype), values[name].shape
        )
    collected = {}

    def compare(name, actual, reference):
        collected[name] = actual
        if not all(item in collected for item in names):
            return
        slot = 0
        if slot >= actual.shape[0]:
            return
        keys = inputs["keys"].reshape(slots, chunk, heads, depth)
        vals = inputs["values"].reshape(slots, chunk, heads, depth)
        positions = inputs["positions"].reshape(slots, chunk)
        enabled = inputs["enabled"].reshape(slots, chunk)
        sealed_end = 0
        first = int(positions[slot, 0])
        for item in range(chunk if chunk <= WINDOW else 0):
            if not enabled[slot, item]:
                continue
            position = int(positions[slot, item])
            if position >= SINK + WINDOW and position % BLOCK == 0:
                end = position - (WINDOW - BLOCK)
                if SINK + BLOCK <= end <= SINK + fields["sealed"]:
                    if end - BLOCK < first:
                        sealed_end = end
        for head in range(heads):
            for metadata_name in ("ks", "vs"):
                metadata = collected[metadata_name]
                assert _header(metadata, slot, head) == sealed_end
                flags = metadata[
                    slot,
                    head,
                    fields["flags"] : fields["flags"]
                    + max(1, fields["sealed"] // BLOCK),
                ]
                expected_flags = (
                    np.arange(max(1, fields["sealed"] // BLOCK))
                    < (sealed_end - SINK) // BLOCK
                ).astype(np.uint8)
                np.testing.assert_array_equal(
                    flags, np.broadcast_to(expected_flags, flags.shape)
                )
            for role, (source, metadata_name) in enumerate(
                ((keys, "ks"), (vals, "vs"))
            ):
                metadata = collected[metadata_name]
                positions_to_check = list(range(min(SINK, chunk))) + list(
                    range(
                        max(SINK, SINK + fields["sealed"]),
                        min(chunk, capacity),
                    )
                )
                for position in positions_to_check:
                    if not enabled[slot, position]:
                        continue
                    expected_values = (
                        source[slot, position, head]
                        if p.get("prerotated", False)
                        else hadamard(source[slot, position, head])
                    )
                    bits = bf16_bits(expected_values)
                    if position < SINK:
                        offset = fields["sink"] + position * depth * 2
                    else:
                        ring = (position - SINK) % WINDOW
                        offset = fields["window"] + ring * depth * 2
                    actual_bytes = metadata[slot, head, offset : offset + depth * 2]
                    expected_bytes = np.empty(depth * 2, dtype=np.uint8)
                    expected_bytes[0::2] = (bits & 255).astype(np.uint8)
                    expected_bytes[1::2] = (bits >> 8).astype(np.uint8)
                    np.testing.assert_array_equal(actual_bytes, expected_bytes)

    return ValidationCase(
        values,
        expected,
        rtol=0.03,
        atol=0.03,
        comparators={name: (lambda a, r, n=name: compare(n, a, r)) for name in names},
    )


def _dense_attention(parameters, values):
    """Sampled qualification for dense raw-K/V prefill attention."""
    from akas.validation import ValidationCase

    p = parameters
    r, h, kh, depth = p["r"], p["h"], p["kh"], p["d"]
    chunk = p.get("chunk", 1)
    group = h // kh
    values["positions"][:] = np.arange(r, dtype=np.int32) % chunk
    values["enabled"][:] = 1
    if r > 1:
        values["enabled"][-1] = 0
    expected = dict(values)
    # In a single-slot launch the last row is disabled. Probe both sides
    # of tile boundaries and the last *active* row as well as the mask.
    probes = {0, 1, 15, 16, 31, 32, 63, 64, chunk // 2, chunk - 2, chunk - 1}
    rows = [i for i in sorted(probes) if 0 <= i < chunk]
    slots = r // chunk
    queries = values["q"].reshape(slots, chunk, kh, group, depth)
    keys = values["keys"].reshape(slots, chunk, kh, depth).transpose(0, 2, 1, 3)
    vals = values["values"].reshape(slots, chunk, kh, depth).transpose(0, 2, 1, 3)
    enabled = values["enabled"].reshape(slots, chunk)
    positions = values["positions"].reshape(slots, chunk)
    expected["out"] = np.zeros_like(values["out"])
    ref = expected["out"].reshape(queries.shape)
    _causal_rows(queries, keys, vals, positions, enabled, rows, ref)

    def compare(actual, reference):
        out = actual.reshape(queries.shape)
        np.testing.assert_array_equal(out[enabled == 0], 0)
        np.testing.assert_allclose(out[:, rows], ref[:, rows], rtol=0.03, atol=0.03)

    return ValidationCase(
        values,
        expected,
        rtol=0.03,
        atol=0.03,
        comparators={"out": compare},
    )


def _causal_rows(queries, keys, values, positions, enabled, rows, reference):
    """FP64 grouped attention for selected query rows, one KV head at a time."""
    slots, kh, capacity, depth = keys.shape
    for slot in range(slots):
        valid = np.arange(capacity) <= positions[slot, rows, None, None]
        for head in range(kh):
            q = queries[slot, rows, head].astype(np.float64)
            k = keys[slot, head].astype(np.float64)
            v = values[slot, head].astype(np.float64)
            scores = np.where(valid, (q @ k.T) * depth**-0.5, -np.inf)
            probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
            result = (probs / probs.sum(axis=-1, keepdims=True)) @ v
            reference[slot, rows, head] = np.where(
                enabled[slot, rows, None, None], result, 0
            )


def _large_attention(parameters, values, kind):
    """Sampled attention qualification for full-size serving geometries."""
    from akas.validation import ValidationCase

    from akas.quantization.kv.sealkv.definition import geometry

    p = parameters
    r, h, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    chunk = p.get("chunk", 1)
    group = h // kh
    fields = geometry(capacity, depth)
    values["ks"][:] = 0
    values["vs"][:] = 0
    if fields["sealed"]:
        scale_bits = int(bf16_bits(np.float32(1.0)))
        for name in ("ks", "vs"):
            values[name][
                :, :, fields["scales"] : fields["scales"] + 2 * fields["sealed"] : 2
            ] = scale_bits & 255
            values[name][
                :, :, fields["scales"] + 1 : fields["scales"] + 2 * fields["sealed"] : 2
            ] = (scale_bits >> 8) & 255
            for block in range(min(4, fields["sealed"] // 16)):
                values[name][:, :, fields["flags"] + block] = 1
    inputs = {
        name: values[name]
        for name in ("q", "kc", "vc", "ks", "vs", "positions", "enabled")
    }
    expected = dict(values)
    # See the cache-write note above: mapped qualification needs a full-shaped
    # local reference even though only a few rows are independently checked.
    expected["out"] = np.broadcast_to(
        np.array(1, dtype=values["out"].dtype), values["out"].shape
    )
    if kind == "attention":
        rows = sorted({0, min(chunk - 1, r - 1)})
    else:
        splits = p.get("splits", 16)
        rows = [0]
    collected = {}

    def compare(actual, reference):
        if kind == "attention":
            positions = inputs["positions"]
            enabled = inputs["enabled"]
            queries = inputs["q"].reshape(r, h, depth)
            for row in rows:
                if not enabled[row]:
                    continue
                slot = row // chunk
                position = min(int(positions[row]), capacity - 1)
                end = position + 1
                keys = decode_slot(
                    inputs["kc"], inputs["ks"], slot, capacity, depth, end
                )
                vals = decode_slot(
                    inputs["vc"], inputs["vs"], slot, capacity, depth, end
                )
                for head in range(h):
                    kv_head = head // group
                    scores = np.zeros(end, dtype=np.float64)
                    for index in range(end):
                        scores[index] = (
                            np.dot(
                                queries[row, head].astype(np.float64),
                                keys[kv_head, index].astype(np.float64),
                            )
                            * depth**-0.5
                        )
                    scores -= scores.max()
                    probabilities = np.exp(scores)
                    probabilities /= probabilities.sum()
                    result = np.zeros(depth, dtype=np.float64)
                    for index in range(end):
                        result += probabilities[index] * vals[kv_head, index]
                    start = (row * h + head) * depth
                    np.testing.assert_allclose(
                        actual[start : start + depth],
                        result.astype(np.float32),
                        rtol=0.03,
                        atol=0.03,
                    )
        else:
            splits = p.get("splits", 16)
            positions = inputs["positions"]
            enabled = inputs["enabled"]
            queries = inputs["q"].reshape(r, h, depth)
            slot = 0
            if slot >= r:
                return
            length = min(int(positions[slot]) + 1, capacity) if enabled[slot] else 0
            span = (length + splits - 1) // splits
            keys = decode_slot(
                inputs["kc"], inputs["ks"], slot, capacity, depth, length
            )
            vals = decode_slot(
                inputs["vc"], inputs["vs"], slot, capacity, depth, length
            )
            for kv_head in range(kh):
                for head in range(group):
                    query = queries[slot, kv_head * group + head].astype(np.float64)
                    for split in (0, splits - 1):
                        begin = split * span
                        end = min((split + 1) * span, length)
                        maximum = -np.inf
                        normalizer = 0.0
                        acc = np.zeros(depth, dtype=np.float64)
                        for base in range(begin, end, 32):
                            scores = np.full(32, -np.inf, dtype=np.float64)
                            for lane in range(32):
                                index = base + lane
                                if index < end:
                                    scores[lane] = (
                                        np.dot(
                                            query,
                                            keys[kv_head, index].astype(np.float64),
                                        )
                                        * 0.125
                                    )
                            peak = scores.max()
                            next_max = max(maximum, peak)
                            correction = np.exp(maximum - next_max)
                            probabilities = np.zeros(32, dtype=np.float64)
                            for lane in range(32):
                                if base + lane < end:
                                    probabilities[lane] = np.exp(
                                        scores[lane] - next_max
                                    )
                            normalizer = normalizer * correction + probabilities.sum()
                            maximum = next_max
                            acc = acc * correction
                            for lane in range(32):
                                if base + lane < end:
                                    acc += (
                                        probabilities[lane] * vals[kv_head, base + lane]
                                    )
                        offset = (
                            (slot * h + kv_head * group + head) * splits + split
                        ) * 66
                        expected_part = np.zeros(66, dtype=np.float32)
                        expected_part[:depth] = acc.astype(np.float32)
                        expected_part[64] = maximum
                        expected_part[65] = normalizer
                        np.testing.assert_allclose(
                            actual[offset : offset + 66],
                            expected_part,
                            rtol=0.03,
                            atol=0.03,
                        )

    return ValidationCase(
        values,
        expected,
        rtol=0.03,
        atol=0.03,
        comparators={"out": lambda a, r: compare(a, r)},
    )


def _seal_input(p, source, metadata, slot, head, start, first):
    """Assemble a rotated block spanning the previous ring and current chunk."""
    from akas.quantization.kv.sealkv.definition import BLOCK, SINK, WINDOW, geometry

    depth = p["d"]
    split = min(BLOCK, max(0, first - start))
    block = np.empty((BLOCK, depth), dtype=np.float32)
    if split:
        base = geometry(p["capacity"], depth)["window"]
        ring = (start + np.arange(split) - SINK) % WINDOW
        offsets = base + (ring[:, None] * depth + np.arange(depth)) * 2
        plane = metadata[slot, head]
        block[:split] = _bf16_values(plane[offsets], plane[offsets + 1])
    if split < BLOCK:
        dense = source[slot, start + split - first : start + BLOCK - first, head]
        block[split:] = dense if p.get("prerotated") else hadamard(dense)
    return block


def simulate_seal(parameters, arguments):
    """Host mirror of the parallel whole-chunk seal for one slot's blocks."""
    from akas.quantization.kv.sealkv.definition import (
        BLOCK,
        MEAN_RECORD,
        SINK,
        WINDOW,
        geometry,
    )

    p = parameters
    chunk = p.get("chunk", 1)
    slots = p.get("slots", p["r"] // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    fields = geometry(capacity, depth)
    expected = {name: np.array(value, copy=True) for name, value in arguments.items()}
    keys = arguments["keys"].reshape(slots, chunk, heads, depth)
    values = arguments["values"].reshape(slots, chunk, heads, depth)
    positions = arguments["positions"].reshape(slots, chunk)
    enabled = arguments["enabled"].reshape(slots, chunk)
    for slot in range(slots):
        first = int(positions[slot, 0])
        first_trigger = first + (BLOCK - first % BLOCK) % BLOCK
        for trigger in range(max(1, (chunk + BLOCK - 1) // BLOCK)):
            position = first_trigger + trigger * BLOCK
            item = position - first
            if item >= chunk or position < SINK + WINDOW:
                continue
            if not enabled[slot, item]:
                continue
            end = position - (WINDOW - BLOCK)
            if not SINK + BLOCK <= end <= SINK + fields["sealed"]:
                continue
            start = end - BLOCK
            block_index = (start - SINK) // BLOCK
            mean_base = fields["means"] + block_index * MEAN_RECORD
            for source, target_name, metadata_name in (
                (keys, "kc", "ks"),
                (values, "vc", "vs"),
            ):
                for head in range(heads):
                    block = _seal_input(
                        p, source, arguments[metadata_name], slot, head, start, first
                    )
                    sealed_role = seal_block(block)
                    target = expected[target_name]
                    metadata = expected[metadata_name]
                    for token in range(BLOCK):
                        row = start - SINK + token
                        target[slot, head, row] = sealed_role["payload"][token]
                        offset = fields["scales"] + row * 2
                        metadata[slot, head, offset] = (
                            sealed_role["scales"][token] & 255
                        )
                        metadata[slot, head, offset + 1] = (
                            sealed_role["scales"][token] >> 8
                        ) & 255
                    metadata[slot, head, mean_base : mean_base + 64] = sealed_role[
                        "mean"
                    ]
                    metadata[slot, head, mean_base + 64] = (
                        sealed_role["mean_scale"] & 255
                    )
                    metadata[slot, head, mean_base + 65] = (
                        sealed_role["mean_scale"] >> 8
                    ) & 255
                    metadata[slot, head, mean_base + 66 : mean_base + 72] = 0
                    metadata[slot, head, fields["flags"] + block_index] = 1
                    metadata[slot, head, 0:4] = np.array(
                        [
                            end & 255,
                            (end >> 8) & 255,
                            (end >> 16) & 255,
                            (end >> 24) & 255,
                        ],
                        dtype=np.uint8,
                    )
    return expected


def _large_seal(parameters, values):
    """Sampled whole-chunk seal qualification for serving geometries."""
    from akas.validation import ValidationCase

    from akas.quantization.kv.sealkv.definition import (
        BLOCK,
        MEAN_RECORD,
        SINK,
        WINDOW,
        geometry,
    )

    p = parameters
    r = p["r"]
    chunk = p.get("chunk", 1)
    slots = p.get("slots", r // chunk)
    heads = p.get("kv_heads", p["kh"])
    depth, capacity = p["d"], p["capacity"]
    fields = geometry(capacity, depth)
    values["positions"][:] = np.arange(r, dtype=np.int32) % chunk
    values["positions"][:] += np.repeat(np.arange(slots, dtype=np.int32) * chunk, chunk)
    values["enabled"][:] = 1
    if r > 1:
        values["enabled"][-1] = 0
    for name in ("kc", "vc", "ks", "vs"):
        values[name][:] = 0
    inputs = {
        name: values[name]
        for name in ("keys", "values", "positions", "enabled", "ks", "vs")
    }
    expected = dict(values)
    names = ("kc", "vc", "ks", "vs")
    for name in names:
        expected[name] = np.broadcast_to(
            np.array(1, dtype=values[name].dtype), values[name].shape
        )
    collected = {}

    def compare(name, actual, reference):
        collected[name] = actual
        if not all(item in collected for item in names):
            return
        slot = 0
        positions = inputs["positions"].reshape(slots, chunk)
        enabled = inputs["enabled"].reshape(slots, chunk)
        first = int(positions[slot, 0])
        first_trigger = first + (BLOCK - first % BLOCK) % BLOCK
        triggers = []
        for trigger in range(max(1, (chunk + BLOCK - 1) // BLOCK)):
            position = first_trigger + trigger * BLOCK
            item = position - first
            if item >= chunk or position < SINK + WINDOW:
                continue
            if not enabled[slot, item]:
                continue
            end = position - (WINDOW - BLOCK)
            if not SINK + BLOCK <= end <= SINK + fields["sealed"]:
                continue
            start = end - BLOCK
            triggers.append((position, start, end))
        if not triggers:
            return
        last_end = triggers[-1][2]
        for metadata_name in ("ks", "vs"):
            metadata = collected[metadata_name]
            assert _header(metadata, slot, 0) == last_end
            flags = metadata[
                slot,
                :,
                fields["flags"] : fields["flags"] + max(1, fields["sealed"] // BLOCK),
            ]
            expected_flags = np.zeros(max(1, fields["sealed"] // BLOCK), dtype=np.uint8)
            for _, start, _ in triggers:
                expected_flags[(start - SINK) // BLOCK] = 1
            np.testing.assert_array_equal(
                flags, np.broadcast_to(expected_flags, flags.shape)
            )
        # Fully check the first and last sealed block from each role/head.
        samples = [triggers[0], triggers[-1]]
        for position, start, end in samples:
            block_index = (start - SINK) // BLOCK
            mean_base = fields["means"] + block_index * MEAN_RECORD
            for role, (source_name, payload_name, metadata_name) in enumerate(
                (("keys", "kc", "ks"), ("values", "vc", "vs"))
            ):
                source = inputs[source_name].reshape(slots, chunk, heads, depth)
                payload = collected[payload_name]
                metadata = collected[metadata_name]
                for head in range(heads):
                    block = _seal_input(
                        p, source, inputs[metadata_name], slot, head, start, first
                    )
                    sealed_role = seal_block(block)
                    for token in range(BLOCK):
                        row = start - SINK + token
                        np.testing.assert_array_equal(
                            payload[slot, head, row],
                            sealed_role["payload"][token],
                        )
                        offset = fields["scales"] + row * 2
                        scale_bits = sealed_role["scales"][token]
                        np.testing.assert_array_equal(
                            metadata[slot, head, offset : offset + 2],
                            np.array(
                                [scale_bits & 255, (scale_bits >> 8) & 255],
                                dtype=np.uint8,
                            ),
                        )
                    np.testing.assert_array_equal(
                        metadata[slot, head, mean_base : mean_base + 64],
                        sealed_role["mean"],
                    )
                    mean_scale = sealed_role["mean_scale"]
                    np.testing.assert_array_equal(
                        metadata[slot, head, mean_base + 64 : mean_base + 66],
                        np.array(
                            [mean_scale & 255, (mean_scale >> 8) & 255],
                            dtype=np.uint8,
                        ),
                    )

    return ValidationCase(
        values,
        expected,
        rtol=0.03,
        atol=0.03,
        comparators={
            name: (lambda a, ref, n=name: compare(n, a, ref)) for name in names
        },
    )


def _staged_prefill(kind, p, values):
    """Exercise unaligned chunk boundaries, distinct slots and inactive tails."""
    from akas.validation import ValidationCase
    from akas.quantization.kv.sealkv.definition import geometry, SINK, BLOCK, WINDOW

    r, chunk, h, kh, cap, d = (p[n] for n in ("r", "chunk", "h", "kh", "capacity", "d"))
    slots = r // chunk
    # Use a long live history rather than a fixed 1K prefix at every capacity.
    starts = [max(0, cap - chunk - 17 - 131 * slot) for slot in range(slots)]
    positions = values["positions"].reshape(slots, chunk)
    positions[:] = np.asarray(starts)[:, None] + np.arange(chunk)
    enabled = values["enabled"].reshape(slots, chunk)
    enabled[:] = 1
    enabled[-1, -3:] = 0
    expected = dict(values)
    expected["out"] = values["out"].copy()
    if kind == "sealkv_stage":
        fields = geometry(cap, d)
        meta = values["scales"]
        meta.fill(0)
        rng = np.random.default_rng(29)
        for slot, start in enumerate(starts):
            # Nonzero sink, ring, packed means and residuals, all exactly
            # representable. Leave the suffix after the last tile untouched.
            meta[slot, :, fields["sink"] + 1 : fields["scales"] : 2] = 62
            meta[slot, :, fields["scales"] + 1 : fields["means"] : 2] = 61
            means = meta[slot, :, fields["means"] : fields["flags"]].reshape(kh, -1, 72)
            means[:, :, :32] = rng.integers(
                0, 256, means[:, :, :32].shape, dtype="uint8"
            )
            means[:, :, 65] = 60
            blocks = max(0, (start - SINK - WINDOW + BLOCK - 1) // BLOCK)
            meta[slot, :, fields["flags"] : fields["flags"] + blocks] = 1
            dest = expected["out"][slot]
            for head in range(kh):
                dest[head, :start] = decode_plane(
                    values["cache"], meta, slot, head, cap, d, start
                )
            end = start + chunk
            dense = values["dense"].reshape(slots, chunk, kh, d)[slot]
            dest[:, start:end] = np.where(
                enabled[slot, :, None, None], dense, 0
            ).transpose(1, 0, 2)
            dest[:, end : (end + 511) // 512 * 512] = 0
        return ValidationCase(values, expected, rtol=0, atol=0)

    # Independent FP64 reference; sample every tile boundary class without
    # constructing the multi-billion-element score matrix.
    # Near 131K the mean of small zero-centered random values can be within
    # tolerance of zero. Give each probe a strong causal boundary signal.
    queries = values["q"].reshape(slots, chunk, kh, h // kh, d)
    actual_rows = sorted({0, 1, 63, 64, 127, 128, chunk // 2, chunk - 4, chunk - 1})
    rows = [i for i in actual_rows if 0 <= i < chunk]
    reference = expected["out"].reshape(slots, chunk, kh, h // kh, d)
    for slot in range(slots):
        for channel, i in enumerate(rows):
            if enabled[slot, i]:
                pos = int(positions[slot, i])
                queries[slot, i, :, :, channel] = 12
                values["keys"][slot, :, pos, channel] = 12
                if pos + 1 < cap:
                    values["keys"][slot, :, pos + 1, channel] = 15
    _causal_rows(
        queries, values["keys"], values["values"], positions, enabled, rows, reference
    )

    def check(actual, expected):
        out = actual.reshape(reference.shape)
        np.testing.assert_array_equal(out[enabled == 0], 0)
        np.testing.assert_allclose(
            out[:, rows], reference[:, rows], rtol=0.02, atol=0.002
        )

    return ValidationCase(values, expected, comparators={"out": check})


def canonical_validation(kind, parameters, signature):
    """Validate cache writes and consuming attention for SealKV storage."""
    from akas.validation import ValidationCase, sample_arguments

    from akas.quantization.kv.sealkv.definition import SINK, geometry

    p = parameters
    values = sample_arguments(signature)
    if kind == "sealkv_stage" or p.get("staged_mixed"):
        return _staged_prefill(kind, p, values)
    if kind == "seal":
        large = (
            p["r"] * p.get("chunk", 1) > 4096
            or p["r"] * p.get("h", 1) * p["capacity"] > 2_000_000
        )
        if large:
            return _large_seal(p, values)
        expected = simulate_seal(p, values)
        return ValidationCase(values, expected, rtol=0.03, atol=0.03)
    large = (
        p["r"] * p.get("chunk", 1) > 4096
        or p["r"] * p.get("h", 1) * p["capacity"] > 2_000_000
    )
    if kind == "cache_write":
        r = p["r"]
        chunk = p.get("chunk", 1)
        slots = p.get("slots", r // chunk)
        if large:
            return _large_cache_write(p, values)
        values["positions"][:] = np.arange(r, dtype=np.int32) % chunk
        values["positions"][:] += np.repeat(
            np.arange(slots, dtype=np.int32) * chunk, chunk
        )
        values["enabled"][:] = 1
        if r > 1:
            values["enabled"][-1] = 0
        for name in ("kc", "vc", "ks", "vs"):
            values[name][:] = 0
        expected = simulate_cache_write(p, values)
        expected_snapshot = {
            name: np.array(value, copy=True) for name, value in expected.items()
        }
        collected = {}
        names = ("kc", "vc", "ks", "vs")

        def compare(name, actual, reference):
            collected[name] = np.array(actual, copy=True)
            if not all(item in collected for item in names):
                return
            capacity, depth = p["capacity"], p["d"]
            actual_cache = {
                "kc": collected["kc"],
                "vc": collected["vc"],
                "ks": collected["ks"],
                "vs": collected["vs"],
            }
            expected_cache = {name: expected_snapshot[name] for name in names}
            for role, (payload, metadata) in enumerate((("kc", "ks"), ("vc", "vs"))):
                for slot in range(actual_cache[payload].shape[0]):
                    for head in range(actual_cache[payload].shape[1]):
                        assert _header(actual_cache[metadata], slot, head) == _header(
                            expected_cache[metadata], slot, head
                        )
                        for position in range(capacity):
                            for channel in range(depth):
                                actual_value = decode_value(
                                    actual_cache[payload],
                                    actual_cache[metadata],
                                    slot,
                                    head,
                                    position,
                                    channel,
                                    capacity,
                                    depth,
                                )
                                expected_value = decode_value(
                                    expected_cache[payload],
                                    expected_cache[metadata],
                                    slot,
                                    head,
                                    position,
                                    channel,
                                    capacity,
                                    depth,
                                )
                                np.testing.assert_allclose(
                                    actual_value,
                                    expected_value,
                                    rtol=0.03,
                                    atol=0.03,
                                )

        return ValidationCase(
            values,
            expected,
            rtol=0.03,
            atol=0.03,
            comparators={
                name: (lambda a, r, n=name: compare(n, a, r)) for name in names
            },
        )
    if kind == "attention_partial":
        capacity = p["capacity"]
        r = p["r"]
        chunk = p.get("chunk", 1)
        if large:
            return _large_attention(p, values, kind)
        values["positions"][:] = np.minimum(
            capacity - 1, np.arange(r) % chunk + max(0, capacity - chunk)
        )
        values["enabled"][:] = 1
        if r > 1:
            values["enabled"][-1] = 0
        values["kc"][:] = np.random.default_rng(3).integers(
            0, 256, values["kc"].shape, dtype=np.uint8
        )
        values["vc"][:] = np.random.default_rng(4).integers(
            0, 256, values["vc"].shape, dtype=np.uint8
        )
        values["ks"][:] = 0
        values["vs"][:] = 0
        fields = geometry(capacity, p["d"])
        if fields["sealed"]:
            scale_bits = int(bf16_bits(np.float32(1.0)))
            for name in ("ks", "vs"):
                for row in range(fields["sealed"]):
                    offset = fields["scales"] + row * 2
                    values[name][:, :, offset] = scale_bits & 255
                    values[name][:, :, offset + 1] = (scale_bits >> 8) & 255
                for block in range(min(4, fields["sealed"] // 16)):
                    values[name][:, :, fields["flags"] + block] = 1
        return _partial_reference(p, values)
    if kind == "attention":
        capacity = p["capacity"]
        r = p["r"]
        chunk = p.get("chunk", 1)
        if p.get("mixed_prefill", False):
            return _mixed_attention(p, values, large)
        if p.get("dense_prefill", False):
            return _dense_attention(p, values)
        if large:
            return _large_attention(p, values, kind)
        values["positions"][:] = np.minimum(
            capacity - 1, np.arange(r) % chunk + max(0, capacity - chunk)
        )
        values["enabled"][:] = 1
        if r > 1:
            values["enabled"][-1] = 0
        values["kc"][:] = np.random.default_rng(3).integers(
            0, 256, values["kc"].shape, dtype=np.uint8
        )
        values["vc"][:] = np.random.default_rng(4).integers(
            0, 256, values["vc"].shape, dtype=np.uint8
        )
        values["ks"][:] = 0
        values["vs"][:] = 0
        fields = geometry(capacity, p["d"])
        if fields["sealed"]:
            end = SINK + min(fields["sealed"], 64)
            for name in ("ks", "vs"):
                values[name][:, :, 0:4] = np.array(
                    [end & 255, (end >> 8) & 255, (end >> 16) & 255, (end >> 24) & 255],
                    dtype=np.uint8,
                )
                values[name][:, :, fields["scales"] :] = 0
                # Unit BF16 scale for every sealed token and sealed flags.
                scale_bits = int(bf16_bits(np.float32(1.0)))
                for row in range(fields["sealed"]):
                    offset = fields["scales"] + row * 2
                    values[name][:, :, offset] = scale_bits & 255
                    values[name][:, :, offset + 1] = (scale_bits >> 8) & 255
                for block in range(min(4, fields["sealed"] // 16)):
                    values[name][:, :, fields["flags"] + block] = 1
        return _attention_reference(p, values)
    raise ValueError(f"SealKV validation does not support {kind}")


def _mixed_attention(parameters, values, large):
    """Reference for compressed-prefix plus dense-current-chunk prefill."""
    from akas.validation import ValidationCase

    from akas.quantization.kv.sealkv.definition import geometry

    p = parameters
    r, h, kh, depth, capacity = (
        p["r"],
        p["h"],
        p["kh"],
        p["d"],
        p["capacity"],
    )
    chunk = p.get("chunk", 1)
    slots = max(1, r // chunk)
    group = h // kh
    fields = geometry(capacity, depth)
    start = min(max(0, 1000), max(0, capacity - chunk))
    values["positions"][:] = np.arange(r, dtype=np.int32) % chunk + start
    values["enabled"][:] = 1
    if r > 1:
        values["enabled"][-1] = 0
    values["ks"][:] = 0
    values["vs"][:] = 0
    if fields["sealed"]:
        scale_bits = int(bf16_bits(np.float32(1.0)))
        for name in ("ks", "vs"):
            values[name][
                :, :, fields["scales"] : fields["scales"] + 2 * fields["sealed"] : 2
            ] = scale_bits & 255
            values[name][
                :, :, fields["scales"] + 1 : fields["scales"] + 2 * fields["sealed"] : 2
            ] = (scale_bits >> 8) & 255
            for block in range(min(4, fields["sealed"] // 16)):
                values[name][:, :, fields["flags"] + block] = 1
    dense_keys = values["keys"].reshape(r, kh, depth)
    dense_values = values["values"].reshape(r, kh, depth)
    queries = values["q"].reshape(r, h, depth)
    positions = values["positions"]
    enabled = values["enabled"]
    rows = (
        sorted(
            {
                row
                for slot in range(slots)
                for row in (slot * chunk, min(slot * chunk + chunk - 1, r - 1))
            }
        )
        if large
        else list(range(r))
    )
    expected = dict(values)
    expected["out"] = np.zeros_like(values["out"])

    def compare(actual, reference):
        for row in rows:
            slot = row // chunk
            if not enabled[row]:
                start_offset = row * h * depth
                np.testing.assert_array_equal(
                    actual[start_offset : start_offset + h * depth],
                    np.zeros(h * depth, dtype=actual.dtype),
                )
                continue
            position = min(int(positions[row]), capacity - 1)
            end = position + 1
            chunk_start = int(positions[slot * chunk])
            if chunk_start:
                keys = decode_slot(
                    values["kc"],
                    values["ks"],
                    slot,
                    capacity,
                    depth,
                    min(end, chunk_start),
                )
                vals = decode_slot(
                    values["vc"],
                    values["vs"],
                    slot,
                    capacity,
                    depth,
                    min(end, chunk_start),
                )
            for head in range(h):
                kv_head = head // group
                scores = np.zeros(end, dtype=np.float64)
                for index in range(end):
                    if index < chunk_start:
                        key = keys[kv_head, index]
                    else:
                        key = dense_keys[slot * chunk + index - chunk_start, kv_head]
                    scores[index] = (
                        np.dot(
                            queries[row, head].astype(np.float64),
                            key.astype(np.float64),
                        )
                        * depth**-0.5
                    )
                scores -= scores.max()
                probabilities = np.exp(scores)
                probabilities /= probabilities.sum()
                result = np.zeros(depth, dtype=np.float64)
                for index in range(end):
                    if index < chunk_start:
                        value = vals[kv_head, index]
                    else:
                        value = dense_values[
                            slot * chunk + index - chunk_start, kv_head
                        ]
                    result += probabilities[index] * value
                offset = (row * h + head) * depth
                np.testing.assert_allclose(
                    actual[offset : offset + depth],
                    result.astype(np.float32),
                    rtol=0.03,
                    atol=0.03,
                )

    return ValidationCase(
        values,
        expected,
        rtol=0.03,
        atol=0.03,
        comparators={"out": compare},
    )


def validation(kind, parameters, signature):
    if kind != "rht":
        return canonical_validation(kind, parameters, signature)
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    p = parameters
    rows, heads, depth = p["r"], p["h"], p["d"]
    shape = (rows, heads, depth)
    x = values["x"].reshape(shape)
    rotated = hadamard(x, inverse=bool(p.get("inverse", False)))
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"][:] = rotated.reshape(values["out"].shape)
    return ValidationCase(values, expected, rtol=1e-5, atol=1e-6)
