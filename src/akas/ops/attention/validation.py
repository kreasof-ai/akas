"""Independent numerical and state qualification for attention."""


def pad_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    lengths = np.resize(
        np.array([257, 0, 1, 255, 256, p["capacity"]], dtype="int32"), p["slots"]
    )
    values["lengths"][:] = np.minimum(lengths, p["capacity"])
    expected = {name: value.copy() for name, value in values.items()}
    for name in ("kc", "vc"):
        for slot, live in enumerate(values["lengths"]):
            expected[name][
                slot, :, live : min((int(live) + 255) // 256 * 256, p["capacity"])
            ] = 0
    return ValidationCase(values, expected, rtol=0, atol=0)


def extent_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    slots, chunk, capacity = (p[name] for name in ("slots", "chunk", "capacity"))
    positions = values["positions"].reshape(slots, chunk)
    active = values["enabled"].reshape(slots, chunk)
    positions[:] = np.arange(chunk) + max(0, capacity - chunk)
    active[:] = 1
    active[:, -1] = 0
    if slots > 1:
        active[-1] = 0
    expected = dict(values)
    expected["lengths"] = (
        np.maximum(np.where(active != 0, positions + 1, 0).max(axis=1), 0)
        .clip(max=capacity)
        .astype("int32")
    )
    return ValidationCase(values, expected, rtol=0, atol=0)


def pipeline_validation(kind, p, signature):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.host import decode_storage, encode_storage

    def rounded(x):
        return decode_bfloat16(encode_bfloat16(x))

    values = sample_arguments(signature)
    slots, chunk, capacity = (p["slots"], p["chunk"], p["capacity"])
    rows = slots * chunk
    if "lengths" in values:
        values["lengths"][:] = chunk
        if slots > 1:
            values["lengths"][-1] = max(0, chunk - 1)
    if "positions" in values:
        values["positions"][:] = np.minimum(np.arange(slots) * 3 + 1, capacity - chunk)
    if "active" in values:
        values["active"][:] = 1
        if rows > 1:
            values["active"][-1] = 0
    rng = np.random.default_rng(47)
    for name in ("kc", "vc"):
        if name in values and values[name].dtype == np.uint8:
            values[name][:] = encode_storage(rng.normal(0, 1, values[name].shape))
    for name in ("ks", "vs"):
        if name in values:
            values[name][:] = 0.125
    if "stats" in values:
        values["stats"][..., 1] = np.abs(values["stats"][..., 1]) + 1
    expected = {name: value.copy() for name, value in values.items()}
    if kind == "attention_chunk_active":
        expected["out"][:] = (
            np.arange(rows) % chunk < np.repeat(values["lengths"], chunk)
        ).astype("int32")
        return ValidationCase(values, expected, 0, 0)
    if kind == "attention_decode_workspace":
        for slot in range(slots):
            count = values["positions"][slot] + values["lengths"][slot]
            if not values["lengths"][slot]:
                continue
            written = min(capacity, (count + 127) // 128 * 128)
            for source, scales, out in (
                ("kc", "ks", "decoded_k"),
                ("vc", "vs", "decoded_v"),
            ):
                decoded = rounded(
                    decode_storage(values[source][slot, :, :count])
                    * np.repeat(values[scales][slot, :, :count], 128, axis=-1)
                )
                expected[out][slot, :, :count] = decoded
                expected[out][slot, :, count:written] = 0
        return ValidationCase(values, expected, 0, 0)
    if kind == "attention_chunk_hopper":
        from akas.ops.attention.validation import validation as attention_validation

        return attention_validation("attention", p, signature)
    if kind == "attention_chunk_merge":
        splits = p["splits"]
        for row in range(rows):
            for head in range(16):
                index = (
                    row // chunk,
                    head // 8,
                    slice(None),
                    row % chunk * 8 + head % 8,
                )
                if not values["active"][row]:
                    expected["out"][row, head * 256 : (head + 1) * 256] = 0
                    continue
                stats = values["stats"][index]
                factors = np.exp(stats[:, 0] - stats[:, 0].max())
                numerator = np.sum(values["partial"][index] * factors[:, None], axis=0)
                denominator = np.sum(stats[:, 1] * factors)
                gate = rounded(
                    values["projection"][row, head * 512 + 256 : head * 512 + 512]
                )
                expected["out"][row, head * 256 : (head + 1) * 256] = rounded(
                    rounded(numerator / denominator) / (1 + np.exp(-gate))
                )
        return ValidationCase(values, expected)
    splits, tile = (p["splits"], p.get("key_rows", 64))
    for slot in range(slots):
        count = int(values["positions"][slot] + values["lengths"][slot])
        tiles = ((count + tile - 1) // tile + splits - 1) // splits
        for head in range(16):
            cache_head = head // 8
            keys, vals = [values[name][slot, cache_head] for name in ("kc", "vc")]
            if keys.dtype == np.uint8:
                keys = rounded(
                    decode_storage(keys)
                    * np.repeat(values["ks"][slot, cache_head], 128, axis=-1)
                )
                vals = rounded(
                    decode_storage(vals)
                    * np.repeat(values["vs"][slot, cache_head], 128, axis=-1)
                )
            for token in range(chunk):
                limit = int(values["positions"][slot]) + token + 1
                for part in range(splits):
                    index = (slot, cache_head, part, token * 8 + head % 8)
                    acc, normalizer, maximum = (np.zeros(256, "float64"), 0.0, -np.inf)
                    if values["lengths"][slot] > 0:
                        begin, end = (
                            part * tiles * tile,
                            min(count, limit, (part + 1) * tiles * tile),
                        )
                        for start in range(begin, end, tile):
                            stop = min(start + tile, end)
                            query = (
                                values["q"][slot * chunk + token, head].astype(
                                    "float64"
                                )
                                if token < values["lengths"][slot]
                                else np.zeros(256)
                            )
                            scores = keys[start:stop].astype("float64") @ query / 16
                            next_maximum = max(maximum, scores.max())
                            correction = np.exp(maximum - next_maximum)
                            probabilities = np.exp(scores - next_maximum)
                            acc = acc * correction + rounded(probabilities).astype(
                                "float64"
                            ) @ vals[start:stop].astype("float64")
                            normalizer = normalizer * correction + probabilities.sum()
                            maximum = next_maximum
                    expected["out"][index] = acc
                    expected["stats"][index] = [maximum, normalizer]
    return ValidationCase(values, expected)


def reference_dtype(rows, heads, capacity, chunk):
    """Bound large prefill oracles to F32; small and decode cases retain F64.

    These are independent NumPy products/softmax, with the kernel's FP16
    operand and probability rounding retained. GPU arithmetic and validation
    tolerances do not change with this host working-set choice.
    """
    return "float32" if chunk > 1 and rows * heads * capacity > 4194304 else "float64"


def canonical_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.host import decode_storage, encode_storage

    if p.get("kv_dtype") == "sealkv" and kind in (
        "cache_write",
        "attention",
        "attention_partial",
    ):
        from akas.quantization.kv.sealkv.validation import canonical_validation

        return canonical_validation(kind, p, signature)
    position = p.get("_decode_position")
    if position is not None and (
        kind != "attention_partial"
        or p["r"] != 1
        or type(position) is not int
        or not 0 <= position < p["capacity"]
    ):
        raise ValueError("invalid attention decode position")
    values = sample_arguments(signature)
    r, d = (p["r"], p["d"])
    if kind in ("rope", "rms_rope"):
        if kind == "rms_rope":
            names = ("x", "w", "out", "positions")
            values = {name: values[f"arg{i}"] for i, name in enumerate(names)}
        h = p["h"]
        limit = p.get("position_limit", 256)
        values["positions"][:] = (np.arange(r) * 17 + 1) % limit
        if limit > 8192:
            values["positions"][-1] = limit - 1
        expected = {
            name: value.copy() if name == "out" else value
            for name, value in values.items()
        }
        x = values["x"].reshape(r, h, d).astype("float64")
        if kind == "rms_rope":
            x = (
                x
                / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + p["eps"])
                * values["w"]
            )
        angle = values["positions"][:, None, None] * p["theta"] ** (
            -2 * np.arange(d // 2)[None, None, :] / d
        )
        left, right = (x[:, :, : d // 2], x[:, :, d // 2 :])
        out = np.concatenate(
            (
                left * np.cos(angle) - right * np.sin(angle),
                left * np.sin(angle) + right * np.cos(angle),
            ),
            axis=-1,
        )
        expected["out"][:] = out.reshape(expected["out"].shape)
        if kind == "rms_rope":
            values = {f"arg{i}": values[name] for i, name in enumerate(names)}
            expected = {f"arg{i}": expected[name] for i, name in enumerate(names)}
        return ValidationCase(values, expected, rtol=0.0002, atol=2e-05)
    h, kh, cap = (p["h"], p["kh"], p["capacity"])
    chunk, splits = (p.get("chunk", 1), p.get("splits", 16))
    values["enabled"][:] = 1
    if r > 1:
        values["enabled"][-1] = 0
    if "positions" in values:
        values["positions"][:] = np.minimum(
            cap - 1, np.arange(r) % chunk + max(0, cap - chunk)
        )
        if position is not None:
            values["positions"][:] = position
    nvfp4 = p.get("kv_dtype") == "nvfp4"
    quantized = p["kv_dtype"] not in ("float16", "float32")
    rng = np.random.default_rng(29)
    for name in ("kc", "vc"):
        if name not in values:
            continue
        if quantized:
            byte_shape = values[name].shape if nvfp4 else (*values[name].shape[:-1], d)
            total = int(np.prod(byte_shape))
            period = 1048573
            if total <= period:
                bits = rng.integers(0, 126, byte_shape, dtype="uint8")
                bits |= rng.integers(0, 2, byte_shape, dtype="uint8") << 7
            else:
                tile = rng.integers(0, 72, period, dtype="uint8")
                tile |= rng.integers(0, 2, period, dtype="uint8") << 7
                bits = np.resize(tile, byte_shape)
            values[name][:] = (
                bits.view("uint32").reshape(values[name].shape)
                if p["provider"] == "webgpu"
                else bits
            )
        elif p["kv_dtype"] == "float16":
            values[name][:] = values[name].astype("float16")
    for name in ("ks", "vs"):
        if name in values:
            if nvfp4:
                values[name][:] = 32  # E4M3 0.125, a realistic cache scale
            else:
                values[name][:] = (
                    1 if p.get("unit_scales", False) else np.abs(values[name]) + 0.01
                )
    if kind == "attention_merge":
        parts = values["parts"].reshape(r, h, splits, d + 2)
        parts[:, :, :, -1] = np.abs(parts[:, :, :, -1]) + 1
        expected = {
            name: value.copy() if name == "out" else value
            for name, value in values.items()
        }
        maxima = parts[:, :, :, -2]
        factors = np.exp(maxima - maxima.max(axis=2, keepdims=True))
        out = (
            np.sum(parts[:, :, :, :d] * factors[:, :, :, None], axis=2)
            / np.sum(parts[:, :, :, -1] * factors, axis=2)[:, :, None]
        )
        out[values["enabled"] == 0] = 0
        expected["out"][:] = out.reshape(expected["out"].shape)
        return ValidationCase(values, expected, rtol=0.0002, atol=2e-05)
    written_names = ("kc", "vc", "ks", "vs") if kind == "cache_write" else ("out",)
    expected = {
        name: value.copy() if name in written_names else value
        for name, value in values.items()
    }
    if kind == "cache_write":
        live = np.flatnonzero(values["enabled"][:r])
        if live.size:
            slots_idx = live // chunk
            pos_idx = values["positions"][live]
            blocks = (d + 127) // 128
            for source, cache, scales in (("keys", "kc", "ks"), ("values", "vc", "vs")):
                src = values[source][live].reshape(-1, kh, d)
                if nvfp4:
                    from akas.quantization.kv.nvfp4.validation import encode

                    for index, (slot, position) in enumerate(zip(slots_idx, pos_idx)):
                        encoded, factors = encode(src[index])
                        expected[cache][slot, :, position] = encoded
                        expected[scales][slot, :, position] = factors
                elif quantized:
                    encoded = np.empty((live.size, kh, d), dtype="uint8")
                    for block in range(blocks):
                        b0, b1 = (block * 128, min(d, (block + 1) * 128))
                        part = src[:, :, b0:b1]
                        scale = np.maximum(
                            np.max(np.abs(part), axis=-1), np.float32(1e-12)
                        ) / np.float32(448)
                        expected[scales][slots_idx, :, pos_idx, block] = scale
                        encoded[:, :, b0:b1] = encode_storage(part / scale[:, :, None])
                    expected[cache][slots_idx, :, pos_idx] = (
                        encoded.view("uint32").reshape(live.size, kh, -1)
                        if p["provider"] == "webgpu"
                        else encoded
                    )
                else:
                    expected[cache][slots_idx, :, pos_idx] = (
                        src.astype("float16") if p["kv_dtype"] == "float16" else src
                    )
                    expected[scales][slots_idx, :, pos_idx, 0] = 1
        return ValidationCase(values, expected, rtol=0, atol=1e-09)
    compute_dtype = reference_dtype(r, h, cap, chunk)
    decoded_cache = {}

    def read_slot(cache, scales, slot, end):
        key = (cache, slot)
        if key not in decoded_cache:
            data = values[cache][slot]
            factors = values[scales][slot]
            if nvfp4:
                from akas.quantization.kv.nvfp4.validation import decode

                decoded_cache[key] = decode(data, factors).astype(compute_dtype)
                return decoded_cache[key][:, :end]
            if quantized:
                bits = (
                    data.view("uint8").reshape(kh, cap, d)
                    if p["provider"] == "webgpu"
                    else data
                )
                data = decode_storage(bits)
            factors = (
                factors
                if factors.shape[-1] == 1
                else np.repeat(factors, 128, axis=-1)[..., :d]
            )
            decoded_cache[key] = data.astype(compute_dtype) * factors
        return decoded_cache[key][:, :end]

    queries = values["q"].reshape(r, h, d).astype(compute_dtype)
    if kind == "attention_partial":
        out = expected["out"].reshape(r, h, splits, d + 2)
    elif kind == "attention":
        out = expected["out"].reshape(r, h, d)
    else:
        raise ValueError(f"attention validation missing for {kind}")
    group = h // kh
    if kind == "attention" and chunk > 1 and (p.get("prefill_precision") == "float16"):
        num_slots = r // chunk
        for slot in range(num_slots):
            r0, r1 = (slot * chunk, (slot + 1) * chunk)
            en = values["enabled"][r0:r1] != 0
            out[r0:r1][~en] = 0
            if not np.any(en):
                continue
            pos = np.minimum(cap - 1, values["positions"][r0:r1])
            max_len = int(pos[en].max()) + 1
            keys = (
                read_slot("kc", "ks", slot, max_len)
                .astype("float16")
                .astype(compute_dtype)
            )
            vals = (
                read_slot("vc", "vs", slot, max_len)
                .astype("float16")
                .astype(compute_dtype)
            )
            q_slot = (
                queries[r0:r1]
                .reshape(chunk, kh, group, d)
                .astype("float16")
                .astype(compute_dtype)
            )
            q_heads = np.ascontiguousarray(q_slot.transpose(1, 0, 2, 3)).reshape(
                kh, chunk * group, d
            )
            maximum = np.full((chunk, kh, group), -np.inf, dtype=compute_dtype)
            normalizer = np.zeros((chunk, kh, group), dtype=compute_dtype)
            accumulated = np.zeros((chunk, kh, group, d), dtype=compute_dtype)
            tile = p.get("key_rows", 64)
            for begin in range(0, max_len, tile):
                end = min(max_len, begin + tile)
                k_idx = np.arange(begin, end)
                valid = k_idx[None, :] <= pos[:, None]
                if not np.any(valid):
                    continue
                scores = (q_heads @ keys[:, begin:end].transpose(0, 2, 1)).reshape(
                    kh, chunk, group, end - begin
                ).transpose(1, 0, 2, 3) * (d**-0.5)
                scores = np.where(valid[:, None, None, :], scores, -np.inf)
                block_max = scores.max(axis=-1)
                has_valid = valid.any(axis=-1)[:, None, None]
                next_maximum = np.where(
                    has_valid, np.maximum(maximum, block_max), maximum
                )
                correction = np.exp(maximum - next_maximum)
                probabilities = np.where(
                    valid[:, None, None, :],
                    np.exp(scores - next_maximum[:, :, :, None]),
                    0.0,
                )
                normalizer = normalizer * correction + probabilities.sum(axis=-1)
                prob_f16 = probabilities.astype("float16").astype(compute_dtype)
                prob_heads = np.ascontiguousarray(
                    prob_f16.transpose(1, 0, 2, 3)
                ).reshape(kh, chunk * group, end - begin)
                contribution = (
                    (prob_heads @ vals[:, begin:end])
                    .reshape(kh, chunk, group, d)
                    .transpose(1, 0, 2, 3)
                )
                accumulated = accumulated * correction[:, :, :, None] + contribution
                maximum = next_maximum
            res = (accumulated / normalizer[:, :, :, None]).reshape(chunk, h, d)
            out[r0:r1][en] = res[en]
        return ValidationCase(values, expected, rtol=0.02, atol=0.002)
    if kind == "attention":
        num_slots = r // chunk
        for slot in range(num_slots):
            r0, r1 = (slot * chunk, (slot + 1) * chunk)
            en = values["enabled"][r0:r1] != 0
            out[r0:r1][~en] = 0
            if not np.any(en):
                continue
            pos = np.minimum(cap - 1, values["positions"][r0:r1])
            max_len = int(pos[en].max()) + 1
            keys = read_slot("kc", "ks", slot, max_len)
            vals = read_slot("vc", "vs", slot, max_len)
            q_slot = queries[r0:r1].reshape(chunk, kh, group, d)
            q_heads = np.ascontiguousarray(q_slot.transpose(1, 0, 2, 3)).reshape(
                kh, chunk * group, d
            )
            maximum = np.full((chunk, kh, group), -np.inf, dtype=compute_dtype)
            normalizer = np.zeros((chunk, kh, group), dtype=compute_dtype)
            accumulated = np.zeros((chunk, kh, group, d), dtype=compute_dtype)
            for begin in range(0, max_len, 64):
                end = min(max_len, begin + 64)
                k_idx = np.arange(begin, end)
                valid = k_idx[None, :] <= pos[:, None]
                if not np.any(valid):
                    continue
                scores = (q_heads @ keys[:, begin:end].transpose(0, 2, 1)).reshape(
                    kh, chunk, group, end - begin
                ).transpose(1, 0, 2, 3) * (d**-0.5)
                scores = np.where(valid[:, None, None, :], scores, -np.inf)
                block_max = scores.max(axis=-1)
                has_valid = valid.any(axis=-1)[:, None, None]
                next_maximum = np.where(
                    has_valid, np.maximum(maximum, block_max), maximum
                )
                correction = np.exp(maximum - next_maximum)
                probabilities = np.where(
                    valid[:, None, None, :],
                    np.exp(scores - next_maximum[:, :, :, None]),
                    0.0,
                )
                normalizer = normalizer * correction + probabilities.sum(axis=-1)
                prob_heads = np.ascontiguousarray(
                    probabilities.transpose(1, 0, 2, 3)
                ).reshape(kh, chunk * group, end - begin)
                contribution = (
                    (prob_heads @ vals[:, begin:end])
                    .reshape(kh, chunk, group, d)
                    .transpose(1, 0, 2, 3)
                )
                accumulated = accumulated * correction[:, :, :, None] + contribution
                maximum = next_maximum
            res = (accumulated / normalizer[:, :, :, None]).reshape(chunk, h, d)
            out[r0:r1][en] = res[en]
        return ValidationCase(values, expected, rtol=0.02, atol=0.002)
    if kind == "attention_partial" and p.get("decode_precision") == "float16":
        queries = queries.astype("float16").astype(compute_dtype)
        tile = p.get("key_rows", 64)
        for row in range(r):
            length = (
                min(cap, int(values["positions"][row]) + 1)
                if values["enabled"][row]
                else 0
            )
            keys = (
                read_slot("kc", "ks", row, max(1, length))
                .astype("float16")
                .astype(compute_dtype)
            )
            vals = (
                read_slot("vc", "vs", row, max(1, length))
                .astype("float16")
                .astype(compute_dtype)
            )
            span = ((length + tile - 1) // tile + splits - 1) // splits * tile
            for head in range(h):
                scores = keys[head // group, :length] @ queries[row, head] * (d**-0.5)
                for part in range(splits):
                    begin, end = part * span, min(length, (part + 1) * span)
                    maximum, normalizer = -np.inf, 0.0
                    accumulated = np.zeros(d, dtype=compute_dtype)
                    for start in range(begin, end, tile):
                        stop = min(end, start + tile)
                        block = scores[start:stop]
                        next_maximum = max(maximum, block.max())
                        correction = (
                            np.exp(maximum - next_maximum)
                            if np.isfinite(maximum)
                            else 0.0
                        )
                        probabilities = np.exp(block - next_maximum)
                        accumulated = (
                            accumulated * correction
                            + probabilities.astype("float16").astype(compute_dtype)
                            @ vals[head // group, start:stop]
                        )
                        normalizer = normalizer * correction + probabilities.sum()
                        maximum = next_maximum
                    out[row, head, part, :d] = accumulated
                    out[row, head, part, d:] = [maximum, normalizer]
        return ValidationCase(values, expected, rtol=0.002, atol=0.002)
    for row in range(r):
        length = (
            min(cap, int(values["positions"][row]) + 1) if values["enabled"][row] else 0
        )
        if not length and kind == "attention":
            out[row] = 0
            continue
        slot = row // chunk
        keys_slot = read_slot("kc", "ks", slot, max(1, length))
        vals_slot = read_slot("vc", "vs", slot, max(1, length))
        for head in range(h):
            keys = keys_slot[head // group, :length]
            vals = vals_slot[head // group, :length]
            scores = keys @ queries[row, head] * (d**-0.5)
            if kind == "attention":
                if not length:
                    out[row, head] = 0
                    continue
                probabilities = np.exp(scores - scores.max())
                out[row, head] = probabilities @ vals / probabilities.sum()
            else:
                span = (length + splits - 1) // splits
                for part in range(splits):
                    begin, end = (part * span, min(length, (part + 1) * span))
                    if p.get("adaptive_splits"):
                        indices = np.flatnonzero(
                            np.arange(length) // p.get("granule", 512) % splits == part
                        )
                        block_scores, block_values = scores[indices], vals[indices]
                    else:
                        block_scores, block_values = scores[begin:end], vals[begin:end]
                    if not len(block_scores):
                        out[row, head, part, :d] = 0
                        out[row, head, part, d:] = [-np.inf, 0]
                        continue
                    maximum = block_scores.max()
                    probabilities = np.exp(block_scores - maximum)
                    out[row, head, part, :d] = probabilities @ block_values
                    out[row, head, part, d:] = [maximum, probabilities.sum()]
    return ValidationCase(values, expected, rtol=0.02, atol=0.002)


def mapped_validation(kind, p, signature, *, mapping=None):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.host import decode_storage, encode_storage

    f16 = any(row["dtype"] == "float16" for row in signature)

    def rounded(x):
        if f16:
            return np.asarray(x, dtype="float16").astype("float32")
        return decode_bfloat16(encode_bfloat16(x))

    values = sample_arguments(signature)
    slots, chunk = (p["slots"], p["chunk"])
    heads, kh, d, cap = (p["heads"], p["kv_heads"], p["d"], p["capacity"])
    rows = slots * chunk
    values["mapping"][:] = np.arange(slots)[::-1] if mapping is None else mapping
    starts = np.minimum(np.arange(slots) * 3, max(0, cap - chunk))
    if kind == "attention_qkv":
        values["positions"][:] = (starts[:, None] + np.arange(chunk)[None, :]).reshape(
            -1
        )
        values["active"][:] = 1
        if rows > 1:
            values["active"][-1] = 0
    else:
        values["positions"][:] = starts
        values["lengths"][:] = chunk
        if slots > 1:
            values["lengths"][-1] = max(1, chunk - 1)
    if "ks" in values:
        rng = np.random.default_rng(29)
        nvfp4 = p.get("kv_dtype") == "nvfp4"
        for name in ("kc", "vc"):
            byte_shape = values[name].shape if nvfp4 else (*values[name].shape[:-1], d)
            period = 1048573
            tile = rng.integers(0, 72, period, dtype="uint8")
            tile |= rng.integers(0, 2, period, dtype="uint8") << 7
            bits = np.resize(tile, byte_shape)
            values[name][:] = (
                bits.view("uint32").reshape(values[name].shape)
                if values[name].dtype == np.uint32
                else bits
            )
        for name in ("ks", "vs"):
            if nvfp4:
                values[name][:] = 32  # E4M3 0.125, a realistic cache scale
            else:
                values[name][:] = 0.125
    written_names = (
        (("q", "kc", "vc", "ks", "vs") if "ks" in values else ("q", "kc", "vc"))
        if kind == "attention_qkv"
        else ("out",)
    )
    expected = {
        name: value.copy() if name in written_names else value
        for name, value in values.items()
    }
    if kind == "attention_qkv":
        live = np.flatnonzero(values["active"][:rows])
        freq = (p["theta"] ** (-2 * np.arange(32) / 64))[None, None, :]
        for start in range(0, live.size, 1024):
            batch_rows = live[start : start + 1024]
            proj = rounded(values["proj"][batch_rows])
            pos = values["positions"][batch_rows]
            angles = pos[:, None, None] * freq
            if "image_grid" in p:
                side = p["image_grid"]
                coordinates = np.zeros((len(pos), 32), dtype=np.int64)
                coordinates[:, 1:33:3] = (pos // side)[:, None]
                coordinates[:, 2:30:3] = (pos % side)[:, None]
                text = pos >= side**2
                coordinates[text] = (pos[text] - side**2 + side)[:, None]
                angles = coordinates[:, None, :] * freq
            cos, sin = (np.cos(angles), np.sin(angles))
            q_raw = (
                proj[:, : 2 * heads * d]
                .reshape(-1, heads, 2, d)[:, :, 0, :]
                .astype("float64")
            )
            q_norm = rounded(
                q_raw
                / np.sqrt(np.mean(q_raw * q_raw, axis=-1, keepdims=True) + p["eps"])
                * (1 + values["qw"])
            )
            q_out = q_norm.copy()
            q_out[..., :32] = q_norm[..., :32] * cos - q_norm[..., 32:64] * sin
            q_out[..., 32:64] = q_norm[..., :32] * sin + q_norm[..., 32:64] * cos
            expected["q"][batch_rows] = rounded(q_out)
            k_raw = (
                proj[:, 2 * heads * d : 2 * heads * d + kh * d]
                .reshape(-1, kh, d)
                .astype("float64")
            )
            k_norm = rounded(
                k_raw
                / np.sqrt(np.mean(k_raw * k_raw, axis=-1, keepdims=True) + p["eps"])
                * (1 + values["kw"])
            )
            k_out = k_norm.copy()
            k_out[..., :32] = k_norm[..., :32] * cos - k_norm[..., 32:64] * sin
            k_out[..., 32:64] = k_norm[..., :32] * sin + k_norm[..., 32:64] * cos
            k_out = rounded(k_out)
            v_out = proj[
                :, 2 * heads * d + kh * d : 2 * heads * d + 2 * kh * d
            ].reshape(-1, kh, d)
            req = values["mapping"][batch_rows // chunk]
            for idx, (r_slot, p_pos) in enumerate(zip(req, pos)):
                if "ks" in expected:
                    for source, cache, metadata in (
                        (k_out[idx], "kc", "ks"),
                        (v_out[idx], "vc", "vs"),
                    ):
                        if p.get("kv_dtype") == "nvfp4":
                            from akas.quantization.kv.nvfp4.validation import encode

                            encoded, factors = encode(source)
                            expected[cache][r_slot, :, p_pos] = encoded
                            expected[metadata][r_slot, :, p_pos] = factors
                            continue
                        encoded = np.empty((kh, d), dtype="uint8")
                        for block in range(d // 128):
                            part = source[:, block * 128 : (block + 1) * 128]
                            scale = np.maximum(
                                np.max(np.abs(part), axis=-1), np.float32(1e-12)
                            ) / np.float32(448)
                            expected[metadata][r_slot, :, p_pos, block] = scale
                            encoded[:, block * 128 : (block + 1) * 128] = (
                                encode_storage(part / scale[:, None])
                            )
                        expected[cache][r_slot, :, p_pos] = (
                            encoded.view("uint32").reshape(kh, d // 4)
                            if expected[cache].dtype == np.uint32
                            else encoded
                        )
                else:
                    expected["kc"][r_slot, :, p_pos] = k_out[idx]
                    expected["vc"][r_slot, :, p_pos] = v_out[idx]
    else:
        group = heads // kh
        for batch in range(slots):
            request = values["mapping"][batch]
            length_b = int(values["lengths"][batch])
            if length_b <= 0:
                continue
            r0, r1 = (batch * chunk, batch * chunk + length_b)
            pos = np.minimum(cap - 1, starts[batch] + np.arange(length_b))
            max_len = int(pos.max()) + 1
            keys_all = values["kc"][request, :, :max_len]
            vals_all = values["vc"][request, :, :max_len]
            if keys_all.dtype in (np.uint8, np.uint32):
                if p.get("kv_dtype") == "nvfp4":
                    from akas.quantization.kv.nvfp4.validation import decode

                    keys_all = rounded(
                        decode(keys_all, values["ks"][request, :, :max_len])
                    )
                    vals_all = rounded(
                        decode(vals_all, values["vs"][request, :, :max_len])
                    )
                else:
                    k_bits = (
                        keys_all.view("uint8").reshape(kh, max_len, d)
                        if keys_all.dtype == np.uint32
                        else keys_all
                    )
                    v_bits = (
                        vals_all.view("uint8").reshape(kh, max_len, d)
                        if vals_all.dtype == np.uint32
                        else vals_all
                    )
                    keys_all = rounded(
                        decode_storage(k_bits)
                        * np.repeat(values["ks"][request, :, :max_len], 128, axis=-1)
                    )
                    vals_all = rounded(
                        decode_storage(v_bits)
                        * np.repeat(values["vs"][request, :, :max_len], 128, axis=-1)
                    )
            keys_all, vals_all = (
                keys_all.astype("float64"),
                vals_all.astype("float64"),
            )
            q_batch = (
                values["q"][r0:r1].reshape(length_b, kh, group, d).astype("float64")
            )
            maximum = np.full((length_b, kh, group), -np.inf, dtype="float64")
            normalizer = np.zeros((length_b, kh, group), dtype="float64")
            acc = np.zeros((length_b, kh, group, d), dtype="float64")
            for start in range(0, max_len, 64):
                end = min(max_len, start + 64)
                k_idx = np.arange(start, end)
                valid = k_idx[None, :] <= pos[:, None]
                if not np.any(valid):
                    continue
                scores = np.einsum(
                    "tkgd,ksd->tkgs", q_batch, keys_all[:, start:end]
                ) / np.sqrt(d)
                scores = np.where(valid[:, None, None, :], scores, -np.inf)
                block_max = scores.max(axis=-1)
                has_valid = valid.any(axis=-1)[:, None, None]
                next_maximum = np.where(
                    has_valid, np.maximum(maximum, block_max), maximum
                )
                correction = np.exp(maximum - next_maximum)
                probability = np.where(
                    valid[:, None, None, :],
                    np.exp(scores - next_maximum[:, :, :, None]),
                    0.0,
                )
                normalizer = normalizer * correction + probability.sum(axis=-1)
                prob_bf16 = rounded(probability).astype("float64")
                acc = acc * correction[:, :, :, None] + np.einsum(
                    "tkgs,ksd->tkgd", prob_bf16, vals_all[:, start:end]
                )
                maximum = next_maximum
            attended = rounded(acc / normalizer[:, :, :, None]).reshape(
                length_b, heads, d
            )
            gates = rounded(
                values["proj"][r0:r1, : 2 * heads * d].reshape(length_b, heads, 2, d)[
                    :, :, 1, :
                ]
            )
            gated = rounded(attended / (1 + np.exp(-gates))).reshape(
                length_b, heads * d
            )
            expected["out"][r0:r1] = gated
    comparators = {}
    if kind == "attention_qkv" and "ks" in expected:

        def check_kc(actual, reference):
            act_u8 = actual.view("uint8").reshape(expected["kc"].shape[:-1] + (-1,))
            ref_u8 = reference.view("uint8").reshape(expected["kc"].shape[:-1] + (-1,))
            mask = np.zeros(act_u8.shape[:-1], dtype=bool)
            live_rows = np.flatnonzero(values["active"][:rows])
            if live_rows.size:
                mask[
                    values["mapping"][live_rows // chunk],
                    :,
                    values["positions"][live_rows],
                ] = True
            np.testing.assert_array_equal(act_u8[~mask], ref_u8[~mask])
            if np.any(mask):
                if nvfp4:
                    _check_nvfp4_payload(act_u8[mask], ref_u8[mask])
                else:
                    diff = np.abs(
                        act_u8[mask].astype("int16") - ref_u8[mask].astype("int16")
                    )
                    np.testing.assert_array_less(diff, 4)

        comparators["kc"] = check_kc
    if kind == "attention":
        # This callable returns a fresh tensor. Padding rows are unspecified;
        # they are not borrowed state whose previous contents must survive.
        live = (
            np.arange(rows) % chunk < np.repeat(values["lengths"], chunk)
        ) & np.repeat(values["mapping"] >= 0, chunk)

        def check_output(actual, reference):
            np.testing.assert_allclose(
                actual[live], reference[live], rtol=0.02, atol=0.002, equal_nan=False
            )

        comparators["out"] = check_output
    return ValidationCase(
        values,
        expected,
        atol=0.004 if kind == "attention_qkv" else 0.002,
        comparators=comparators,
    )


def _split_projection_comparator(values, p, rounded, *, query, chunk):
    """Check BF16 rounding ties without changing the downstream tolerance."""
    import numpy as np
    from akas.validation import ValidationCase

    rtol, atol = ValidationCase.rtol, ValidationCase.atol
    depth = values["w"].size
    if not query:
        slots = values["kc"].shape[0]
        cache_rows = np.full((slots, p["capacity"]), -1, dtype="int32")
        active = np.flatnonzero(values["active"])
        cache_rows[active // chunk, values["positions"][active]] = active

    def compare(actual, expected):
        actual_flat, expected_flat = actual.reshape(-1), expected.reshape(-1)
        for start in range(0, actual.size, 4_194_304):
            stop = start + 4_194_304
            mismatches = ~np.isclose(
                actual_flat[start:stop], expected_flat[start:stop], rtol=rtol, atol=atol
            )
            for flat in start + np.flatnonzero(mismatches):
                index = np.unravel_index(flat, actual.shape)
                if query:
                    row, head, channel = index
                else:
                    slot, head, position, channel = index
                    row = cache_rows[slot, position]
                if row >= 0 and values["active"][row]:
                    offset = head * depth * (2 if query else 1)
                    source = rounded(
                        values["projection"][row, offset : offset + depth]
                    ).astype("float64")
                    lanes = (
                        [channel, (channel + 32) % 64] if channel < 64 else [channel]
                    )
                    exact = (
                        source[lanes]
                        / np.sqrt(np.mean(source * source) + p["eps"])
                        * (1 + values["w"][lanes].astype("float64"))
                    )
                    # Bound FP32 tree-reduction, inverse square root and products
                    # before rounding either of the rotary operands to BF16.
                    error = np.finfo(np.float32).eps * (depth.bit_length() + 8)
                    neighbors = rounded(
                        exact[:, None] * (1 + error * np.array([-1, 1]))
                    )
                    if np.any(neighbors[:, 0] != neighbors[:, 1]):
                        alternatives = neighbors[0]
                        if channel < 64:
                            angle = values["positions"][row] * p["theta"] ** (
                                -2 * (channel % 32) / 64
                            )
                            sine = np.sin(angle) * (-1 if channel < 32 else 1)
                            alternatives = rounded(
                                alternatives[:, None] * np.cos(angle)
                                + neighbors[1][None, :] * sine
                            )
                        if np.isclose(
                            actual_flat[flat], alternatives, rtol=rtol, atol=atol
                        ).any():
                            continue
                raise AssertionError(
                    f"split attention projection differs at {index}: "
                    f"{actual_flat[flat]} != {expected_flat[flat]}"
                )

    return compare


def _check_nvfp4_payload(actual, reference):
    """Allow one E2M1 magnitude step per nibble for fused FP32 projections.

    Q/K normalization and rotary rounding can move a value across one
    quantization boundary relative to the independent NumPy oracle.  Signs and
    the other code must still agree exactly; raw byte distances are not a valid
    substitute because a one-step high-nibble difference has distance 16.
    """
    import numpy as np

    actual = np.asarray(actual, dtype=np.uint8)
    reference = np.asarray(reference, dtype=np.uint8)
    np.testing.assert_array_equal(actual & 0x88, reference & 0x88)
    for shift in (0, 4):
        difference = np.abs(
            ((actual >> shift) & 7).astype("int16")
            - ((reference >> shift) & 7).astype("int16")
        )
        np.testing.assert_array_less(difference, 2)


def split_validation(kind, p, signature):
    """Split projection preparation and partitioned BF16/FP8 attention."""
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.host import decode_storage, encode_storage

    def rounded(x):
        return decode_bfloat16(encode_bfloat16(x))

    values = sample_arguments(signature)
    rows = p.get("r", p.get("slots", 1) * p.get("chunk", 1))
    chunk = p.get("chunk", 1)
    if "active" in values:
        values["active"][:] = 1
        if rows > 1:
            values["active"][-1] = 0
    if "positions" in values:
        if kind == "attention_kv" and chunk > 1:
            starts = np.linspace(0, p["capacity"] - chunk, rows // chunk, dtype="int32")
            values["positions"][:] = (starts[:, None] + np.arange(chunk)).reshape(-1)
        else:
            values["positions"][:] = np.minimum(np.arange(rows) * 7, p["capacity"] - 1)
    if "stats" in values:
        values["stats"][..., 1] = np.abs(values["stats"][..., 1]) + 1
    rng = np.random.default_rng(41)
    for name in ("kc", "vc"):
        if name in values and values[name].dtype == np.uint8:
            values[name][:] = rng.integers(32, 72, values[name].shape, dtype="uint8")
            values[name][:] |= (
                rng.integers(0, 2, values[name].shape, dtype="uint8") << 7
            )
    for name in ("ks", "vs"):
        if name in values:
            values[name][:] = 0.125
    expected = {name: value.copy() for name, value in values.items()}
    comparators = {}
    if kind in ("attention_q", "attention_kv"):
        d = values["w"].size
        query = kind == "attention_q"
        heads = values["q"].shape[1] if query else values["kc"].shape[1]
        for row in range(rows):
            for head in range(heads):
                if not values["active"][row]:
                    if query:
                        expected["q"][row, head] = 0
                    continue
                offset = head * d * (2 if query else 1)
                x = rounded(values["projection"][row, offset : offset + d])
                # The projection rounds the FP32 normalization result to BF16
                # before applying RoPE. Preserve that rounding boundary near ties.
                inverse_rms = np.float32(1) / np.sqrt(
                    np.mean(x * x) + np.float32(p["eps"])
                )
                normalized = rounded(x * inverse_rms * (1 + values["w"]))
                angle = values["positions"][row] * p["theta"] ** (
                    -2 * np.arange(32) / 64
                )
                out = normalized.copy()
                left, right = (normalized[:32], normalized[32:64])
                out[:32] = left * np.cos(angle) - right * np.sin(angle)
                out[32:64] = left * np.sin(angle) + right * np.cos(angle)
                out = rounded(out)
                if query:
                    expected["q"][row, head] = out
                    continue
                slot, position = (row // chunk, values["positions"][row])
                channels = rounded(values["values"][row, head * d : (head + 1) * d])
                for source, cache, metadata in (
                    (out, "kc", "ks"),
                    (channels, "vc", "vs"),
                ):
                    if p.get("kv_dtype") == "nvfp4":
                        from akas.quantization.kv.nvfp4.validation import encode

                        encoded, factors = encode(source)
                        expected[cache][slot, head, position] = encoded
                        expected[metadata][slot, head, position] = factors
                    elif values[cache].dtype == np.uint8:
                        for block in range(d // 128):
                            part = source[block * 128 : (block + 1) * 128]
                            scale = np.maximum(
                                np.max(np.abs(part)), np.float32(1e-12)
                            ) / np.float32(448)
                            expected[metadata][slot, head, position, block] = scale
                            expected[cache][
                                slot, head, position, block * 128 : (block + 1) * 128
                            ] = encode_storage(part / scale)
                    else:
                        expected[cache][slot, head, position] = source
        output = "q" if query else "kc"
        if values[output].dtype.kind == "f":
            comparators[output] = _split_projection_comparator(
                values, p, rounded, query=query, chunk=chunk
            )
        if p.get("kv_dtype") == "nvfp4":

            def quantized_scales(actual, reference):
                np.testing.assert_array_less(
                    np.abs(actual.astype("int16") - reference.astype("int16")), 4
                )

            comparators["kc"] = _check_nvfp4_payload
            comparators["vc"] = _check_nvfp4_payload
            comparators["ks"] = quantized_scales
            comparators["vs"] = quantized_scales
    elif kind == "attention_partial":
        heads, d = values["q"].shape[1:]
        kh, splits = (values["kc"].shape[1], p.get("splits", 16))
        for row in range(rows):
            length = int(values["positions"][row]) + 1 if values["active"][row] else 0
            tiles = ((length + 63) // 64 + splits - 1) // splits
            for head in range(heads):
                cache_head = head // (heads // kh)
                for part in range(splits):
                    begin, end = (
                        part * tiles * 64,
                        min(length, (part + 1) * tiles * 64),
                    )
                    index = (row, cache_head, part, head % (heads // kh))
                    maximum, normalizer = (-np.inf, 0.0)
                    accumulated = np.zeros(d, dtype="float64")
                    for tile in range(begin, end, 64):
                        keys, vals = [
                            values[name][row, cache_head, tile : min(tile + 64, end)]
                            for name in ("kc", "vc")
                        ]
                        if keys.dtype == np.uint8:
                            if p.get("kv_dtype") == "nvfp4":
                                from akas.quantization.kv.nvfp4.validation import decode

                                keys = decode(
                                    keys,
                                    values["ks"][
                                        row, cache_head, tile : min(tile + 64, end)
                                    ],
                                )
                                vals = decode(
                                    vals,
                                    values["vs"][
                                        row, cache_head, tile : min(tile + 64, end)
                                    ],
                                )
                            else:
                                keys = decode_storage(keys) * np.repeat(
                                    values["ks"][
                                        row, cache_head, tile : min(tile + 64, end)
                                    ],
                                    128,
                                    axis=1,
                                )
                                vals = decode_storage(vals) * np.repeat(
                                    values["vs"][
                                        row, cache_head, tile : min(tile + 64, end)
                                    ],
                                    128,
                                    axis=1,
                                )
                        scores = (
                            rounded(keys).astype("float64")
                            @ values["q"][row, head].astype("float64")
                            / np.sqrt(d)
                        )
                        next_maximum = max(maximum, scores.max())
                        correction = np.exp(maximum - next_maximum)
                        probabilities = np.exp(scores - next_maximum)
                        normalizer = normalizer * correction + probabilities.sum()
                        accumulated = accumulated * correction + rounded(
                            probabilities
                        ).astype("float64") @ rounded(vals).astype("float64")
                        maximum = next_maximum
                    expected["out"][index] = accumulated
                    expected["stats"][index] = [maximum, normalizer]
    elif kind == "attention_merge":
        d = values["partial"].shape[-1]
        for row in range(rows):
            for head in range(values["partial"].shape[1] * values["partial"].shape[3]):
                index = (row, head // 8, slice(None), head % 8)
                if not values["active"][row]:
                    expected["out"][row, head * d : (head + 1) * d] = 0
                    continue
                stats = values["stats"][index]
                factors = np.exp(stats[:, 0] - stats[:, 0].max())
                out = np.sum(
                    values["partial"][index] * factors[:, None], axis=0
                ) / np.sum(stats[:, 1] * factors)
                gate = rounded(
                    values["projection"][row, head * 2 * d + d : head * 2 * d + 2 * d]
                )
                expected["out"][row, head * d : (head + 1) * d] = rounded(
                    rounded(out) / (1 + np.exp(-gate))
                )
    else:
        raise ValueError(f"missing split attention reference: {kind}")
    return ValidationCase(values, expected, comparators=comparators)


def validation(kind, parameters, signature):
    if kind == "attention_adaptive_partial":
        kind = "attention_partial"
        parameters = {**parameters, "adaptive_splits": True}
    if "heads" in parameters and any((row["name"] == "mapping" for row in signature)):
        return mapped_validation(kind, parameters, signature)
    if kind in ("attention_q", "attention_kv") or any(
        (row["name"] == "stats" for row in signature)
    ):
        return split_validation(kind, parameters, signature)
    if (
        kind == "attention"
        and "slots" in parameters
        and any((row["name"] == "projection" for row in signature))
    ):
        import numpy as np
        from akas.validation import ValidationCase

        specs = {row["name"]: row for row in signature}
        heads, d = specs["q"]["shape"][1:]
        slots = parameters["slots"]
        inputs = [
            {**row, "name": "proj" if row["name"] == "projection" else row["name"]}
            for row in signature
        ]
        inputs.append(dict(name="mapping", shape=[slots], dtype="int32"))
        case = mapped_validation(
            kind,
            {**parameters, "heads": heads, "kv_heads": specs["kc"]["shape"][1], "d": d},
            inputs,
            mapping=np.arange(slots, dtype="int32"),
        )

        def restore(values):
            return {
                "projection" if name == "proj" else name: value
                for name, value in values.items()
                if name != "mapping"
            }

        nvfp4 = parameters.get("kv_dtype") == "nvfp4"
        rtol, atol = (0.05, 0.05) if nvfp4 else (case.rtol, case.atol)
        comparators = dict(case.comparators)
        if nvfp4:

            def compare_output(actual, reference):
                np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol)

            comparators["out"] = compare_output
        return ValidationCase(
            restore(case.arguments),
            restore(case.expected),
            rtol,
            atol,
            comparators,
        )
    return canonical_validation(kind, parameters, signature)


def full_attention_reference_flash_validation(kind, p, signature):
    """Independent full-sequence reference for vision flash attention."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    arguments = sample_arguments(signature)
    rows, heads, depth, chunk = (p[name] for name in ("r", "h", "d", "chunk"))
    query, key, value = (
        arguments[name].astype("float64").reshape(rows, heads, depth).transpose(1, 0, 2)
        for name in ("q", "k", "v")
    )
    # The kernel evaluates every query against the first ``chunk`` keys.
    key = key[:, :chunk]
    value = value[:, :chunk]
    scores = (query @ key.swapaxes(-1, -2)) * depth**-0.5
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    out = (probabilities @ value).transpose(1, 0, 2).reshape(rows, heads * depth)
    return ValidationCase(
        arguments, {**arguments, "out": out.astype("float32")}, 2e-4, 2e-5
    )


def full_attention_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    arguments = sample_arguments(signature)
    rows, heads, d, chunk = (p[k] for k in ("r", "h", "d", "chunk"))
    shape = (rows // chunk, chunk, heads, d)
    q, k, v = (arguments[name].reshape(shape) for name in ("q", "k", "v"))
    out = np.empty(shape, dtype="float32")
    for slot in range(rows // chunk):
        queries, keys, values = (
            a[slot].transpose(1, 0, 2).astype("float64") for a in (q, k, v)
        )
        scores = (queries @ keys.swapaxes(-1, -2)) * d**-0.5
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        out[slot] = (probabilities @ values).transpose(1, 0, 2)
    return ValidationCase(
        arguments, {**arguments, "out": out.reshape(rows, heads * d)}, 2e-4, 2e-5
    )


def window_validation(kind, p, signature):
    """Independent NumPy rotary, ring addressing and grouped softmax oracles."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    expected = {k: a.copy() for k, a in v.items()}
    r, h, d = (p[k] for k in ("r", "h", "d"))
    if kind == "qkv_split":
        kh = p["kh"]
        x = v["x"].reshape(r, (h + 2 * kh) * d)
        for name, data in [
            ("q", x[:, : h * d]),
            ("k", x[:, h * d : (h + kh) * d]),
            ("v", x[:, (h + kh) * d :]),
        ]:
            expected[name][:] = data.reshape(expected[name].shape)
        return ValidationCase(v, expected, rtol=0, atol=0)
    if kind == "rotary_partial":
        rot = p["rotary"]
        v["positions"][:] = np.resize(
            np.array([0, 1, 511, 512, 130943, 1048575], dtype="int32"), r
        )
        expected["positions"] = v["positions"]
        x = v["x"].reshape(r, h, d).astype("float64")
        out = x.copy()
        a = v["positions"][:, None, None] * p["theta"] ** (
            -2 * np.arange(rot // 2)[None, None, :] / rot
        )
        left, right = x[:, :, : rot // 2], x[:, :, rot // 2 : rot]
        out[:, :, : rot // 2] = left * np.cos(a) - right * np.sin(a)
        out[:, :, rot // 2 : rot] = left * np.sin(a) + right * np.cos(a)
        expected["out"][:] = out.reshape(expected["out"].shape)
        return ValidationCase(v, expected, rtol=2e-4, atol=2e-5)
    v["enabled"][:] = 1
    if r > 1:
        v["enabled"][-1] = 0
    expected["enabled"] = v["enabled"]
    if kind == "window_merge":
        a = v["parts"].reshape(r, h, p["splits"], d + 2)
        a[:, :, :, -1] = np.abs(a[:, :, :, -1]) + 1
        expected["parts"] = v["parts"]
        factors = np.exp(a[:, :, :, -2] - a[:, :, :, -2].max(axis=2, keepdims=True))
        out = (a[:, :, :, :d] * factors[:, :, :, None]).sum(axis=2) / (
            a[:, :, :, -1] * factors
        ).sum(axis=2)[:, :, None]
        out[v["enabled"] == 0] = 0
        expected["out"][:] = out.reshape(-1)
        return ValidationCase(v, expected)
    cap, kh, chunk = (p[k] for k in ("capacity", "kh", "chunk"))
    # Exercise physical wrap and distinct positions within a prefill chunk.
    base = 2 * cap + 7 if p.get("window") else min(4095, max(0, cap - chunk))
    v["positions"][:] = base + np.arange(r) % chunk
    expected["positions"] = v["positions"]
    if kind == "window_cache":
        for row in range(r):
            if not v["enabled"][row]:
                continue
            for src, dst in [("keys", "kc"), ("values", "vc")]:
                expected[dst][row // chunk, :, v["positions"][row] % cap, :] = (
                    v[src][row].reshape(kh, d).astype("float16")
                )
        return ValidationCase(v, expected, rtol=0, atol=0)
    window, splits = p["window"], p["splits"]
    for slot in range(r // chunk):
        active_count = int(v["enabled"][slot * chunk : (slot + 1) * chunk].sum())
        first_live = max(0, base - window + 1) if window else 0
        resident = np.zeros(cap, dtype=bool)
        resident[np.arange(first_live, base + active_count) % cap] = True
        for name in ("kc", "vc"):
            v[name][slot, :, ~resident, :] = np.nan
            expected[name] = v[name]
    out = expected["out"].reshape(r, h, splits, d + 2)
    out.fill(0)
    out[:, :, :, -2] = -1e30
    qm, bk = p.get("query_rows", 16), p.get("key_rows", 64)
    for slot in range(r // chunk):
        for block in range((chunk + qm - 1) // qm):
            row0 = slot * chunk + block * qm
            first = max(0, int(v["positions"][row0]) - window + 1) if window else 0
            live_rows = [
                row
                for row in range(row0, min(slot * chunk + chunk, row0 + qm))
                if v["enabled"][row]
            ]
            last = int(v["positions"][live_rows[-1]]) + 1 if live_rows else first
            tiles = (last - first + bk - 1) // bk
            per_part = (tiles + splits - 1) // splits
            for part in range(splits):
                start, stop = (
                    first + part * per_part * bk,
                    min(last, first + min((part + 1) * per_part, tiles) * bk),
                )
                if start >= stop:
                    continue
                ids = np.arange(start, stop)
                for head in range(h):
                    keys = v["kc"][slot, head // (h // kh), ids % cap].astype("float32")
                    vals = v["vc"][slot, head // (h // kh), ids % cap].astype("float32")
                    for row in range(row0, min(slot * chunk + chunk, row0 + qm)):
                        if not v["enabled"][row]:
                            continue
                        pos = int(v["positions"][row])
                        live = (ids <= pos) & ((ids > pos - window) if window else True)
                        if not live.any():
                            continue
                        q = (
                            v["q"][row]
                            .reshape(h, d)[head]
                            .astype("float16")
                            .astype("float32")
                        )
                        scores = keys[live] @ q * d**-0.5
                        maximum = scores.max()
                        probs = np.exp(scores - maximum)
                        out[row, head, part, :d] = (
                            probs.astype("float16").astype("float32") @ vals[live]
                        )
                        out[row, head, part, -2:] = [maximum, probs.sum()]
    return ValidationCase(v, expected, rtol=0.015, atol=0.02)


def rotary_table_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, d, rot, cap = (p[n] for n in ("r", "h", "d", "rotary", "capacity"))
    v["positions"][:] = np.resize(
        np.array([0, 1, 511, 512, cap - 1, cap + 17, -1], dtype="int32"), r
    )
    positions = v["positions"].clip(0, cap - 1)
    frequencies = p["theta"] ** (-2 * np.arange(rot // 2, dtype="float64") / rot)
    selected = np.unique(positions)
    angle = selected[:, None] * frequencies[None, :]
    v["table"][selected] = np.concatenate(
        (np.cos(angle), np.sin(angle)), axis=1
    ).astype("float32")
    expected = dict(v)
    x = v["x"].reshape(r, h, d).astype("float64")
    angle = positions[:, None, None] * frequencies[None, None, :]
    left, right = x[:, :, : rot // 2], x[:, :, rot // 2 : rot]
    out = x.copy()
    out[:, :, : rot // 2] = left * np.cos(angle) - right * np.sin(angle)
    out[:, :, rot // 2 : rot] = left * np.sin(angle) + right * np.cos(angle)
    expected["out"] = out.reshape(r, h * d).astype("float32")
    return ValidationCase(v, expected, rtol=2e-4, atol=2e-5)


def rotary_compact_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, d, rot, cap, stride, blocks = (
        p[n] for n in ("r", "h", "d", "rotary", "capacity", "stride", "blocks")
    )
    v["positions"][:] = np.resize(
        np.array(
            [0, 1, stride - 1, stride, stride + 1, cap - 1, cap + 17, -1], dtype="int32"
        ),
        r,
    )
    pair = d // 2 if p.get("full_head_pairs", False) else rot // 2
    denominator = d if p.get("full_head_pairs", False) else rot
    frequencies = p["theta"] ** (
        -2 * np.arange(rot // 2, dtype="float64") / denominator
    )
    for name, positions in (
        ("fine", np.arange(stride, dtype="float64")),
        ("coarse", np.arange(blocks, dtype="float64") * stride),
    ):
        angles = positions[:, None] * frequencies[None, :]
        v[name][:] = np.concatenate((np.cos(angles), np.sin(angles)), axis=1)
    pos = v["positions"].clip(0, cap - 1)
    angle = pos[:, None, None] * frequencies[None, None, :]
    x = v["x"].reshape(r, h, d).astype("float64")
    out = x.copy()
    left, right = x[:, :, : rot // 2], x[:, :, pair : pair + rot // 2]
    out[:, :, : rot // 2] = left * np.cos(angle) - right * np.sin(angle)
    out[:, :, pair : pair + rot // 2] = left * np.sin(angle) + right * np.cos(angle)
    return ValidationCase(
        v, {**v, "out": out.reshape(r, h * d).astype("float32")}, rtol=2e-4, atol=2e-5
    )


def qk_norm_rotary_cache_validation(kind, p, signature):
    """FP64 head normalization and absolute-angle rotations with masked KV writes."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, kh, d, rot, cap, stride, blocks, cache_cap = (
        p[n]
        for n in (
            "r",
            "h",
            "kh",
            "d",
            "rotary",
            "capacity",
            "stride",
            "blocks",
            "cache_capacity",
        )
    )
    v["positions"][:] = 2 * cache_cap + 7 + np.arange(r) % p["chunk"]
    v["enabled"][:] = 1
    if r > 1:
        v["enabled"][-1] = 0
    pair = d // 2 if p.get("full_head_pairs", False) else rot // 2
    denominator = d if p.get("full_head_pairs", False) else rot
    frequencies = p["theta"] ** (
        -2 * np.arange(rot // 2, dtype="float64") / denominator
    )
    for name, positions in (
        ("fine", np.arange(stride)),
        ("coarse", np.arange(blocks) * stride),
    ):
        angles = positions[:, None] * frequencies[None, :]
        v[name][:] = np.concatenate((np.cos(angles), np.sin(angles)), axis=1)
    angle = v["positions"].clip(0, cap - 1)[:, None, None] * frequencies[None, None, :]

    def normalized_rotary(source, weight, heads):
        x = source.reshape(r, heads, d).astype("float64")
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + p["eps"])
        x *= weight.astype("float64")
        result = x.copy()
        left, right = x[:, :, : rot // 2], x[:, :, pair : pair + rot // 2]
        result[:, :, : rot // 2] = left * np.cos(angle) - right * np.sin(angle)
        result[:, :, pair : pair + rot // 2] = left * np.sin(angle) + right * np.cos(
            angle
        )
        return result

    query = normalized_rotary(v["q"], v["wq"], h)
    keys = normalized_rotary(v["k"], v["wk"], kh)
    expected = {
        **v,
        "out": query.reshape(r, h * d).astype("float32"),
        "kc": v["kc"].copy(),
        "vc": v["vc"].copy(),
    }
    mask = np.zeros(v["kc"].shape, dtype=bool)
    for row in range(r):
        if v["enabled"][row]:
            position = int(v["positions"][row]) % cache_cap
            expected["kc"][row, :, position, :] = keys[row].astype("float16")
            expected["vc"][row, :, position, :] = (
                v["v"].reshape(r, kh, d)[row].astype("float16")
            )
            mask[row, :, position, :] = True

    def check_keys(actual, reference):
        np.testing.assert_array_equal(actual[~mask], reference[~mask])
        # F32 norm/rotation can straddle a half rounding boundary relative to FP64.
        np.testing.assert_allclose(actual[mask], reference[mask], rtol=0.002, atol=2e-5)

    return ValidationCase(
        v,
        expected,
        rtol=2e-4,
        atol=2e-5,
        comparators={"kc": check_keys, "vc": np.testing.assert_array_equal},
    )


def qkv_rotary_cache_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, kh, d, cap, chunk, rot, context, stride, blocks = (
        p[n]
        for n in (
            "r",
            "h",
            "kh",
            "d",
            "capacity",
            "chunk",
            "rotary",
            "context",
            "stride",
            "blocks",
        )
    )
    base = 2 * cap + 7 if p.get("window") else max(0, context - chunk)
    v["positions"][:] = base + np.arange(r) % chunk
    v["enabled"][:] = 1
    v["enabled"][-1] = 0
    v["x"].reshape(r, -1)[-1] = np.nan
    frequencies = p["theta"] ** (-2 * np.arange(rot // 2, dtype="float64") / rot)
    for name, positions in [
        ("fine", np.arange(stride, dtype="float64")),
        ("coarse", np.arange(blocks, dtype="float64") * stride),
    ]:
        angles = positions[:, None] * frequencies[None, :]
        v[name][:] = np.concatenate((np.cos(angles), np.sin(angles)), axis=1)
    for name in ("kc", "vc"):
        v[name][:] = np.nan
    expected = {
        **v,
        "q": np.zeros_like(v["q"]),
        "kc": v["kc"].copy(),
        "vc": v["vc"].copy(),
    }
    x = v["x"].reshape(r, h + 2 * kh, d).astype("float64")
    for row in range(r):
        if not v["enabled"][row]:
            continue
        pos = int(v["positions"][row])
        angle = np.clip(pos, 0, context - 1) * frequencies
        rotated = x[row].copy()
        for head in range(h + kh):
            left, right = x[row, head, : rot // 2], x[row, head, rot // 2 : rot]
            rotated[head, : rot // 2] = left * np.cos(angle) - right * np.sin(angle)
            rotated[head, rot // 2 : rot] = left * np.sin(angle) + right * np.cos(angle)
        expected["q"][row] = rotated[:h].reshape(-1)
        expected["kc"][
            row // chunk,
            :,
            (row % chunk if p.get("current_chunk", False) else pos % cap),
            :,
        ] = rotated[h : h + kh]
        expected["vc"][
            row // chunk,
            :,
            (row % chunk if p.get("current_chunk", False) else pos % cap),
            :,
        ] = rotated[h + kh :]

    def cache_equal(actual, reference):
        untouched = np.isnan(reference)
        np.testing.assert_array_equal(np.isnan(actual), untouched)
        np.testing.assert_allclose(
            actual[~untouched], reference[~untouched], rtol=0.002, atol=0.0002
        )

    return ValidationCase(
        v,
        expected,
        rtol=0.002,
        atol=0.0002,
        comparators={"kc": cache_equal, "vc": cache_equal},
    )


def window_current_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    cap, chunk = p["capacity"], p["chunk"]
    combined = cap + chunk
    local_signature = [
        dict(a, shape=[p["r"] // chunk, p["kh"], combined, p["d"]])
        if a["name"] in ("kc", "vc")
        else a
        for a in signature
        if a["name"] not in ("current_k", "current_v")
    ]
    local = window_validation(
        "window_attention", {**p, "capacity": combined}, local_signature
    )
    v = sample_arguments(signature)
    for name in ("q", "positions", "enabled"):
        v[name][:] = local.arguments[name]
    for name, current in [("kc", "current_k"), ("vc", "current_v")]:
        v[name][:] = np.nan
        v[current][:] = np.nan
        for slot in range(p["r"] // chunk):
            base = int(v["positions"][slot * chunk])
            active = int(v["enabled"][slot * chunk : (slot + 1) * chunk].sum())
            for pos in range(max(0, base - p["window"] + 1), base):
                v[name][slot, :, pos % cap, :] = local.arguments[name][
                    slot, :, pos % combined, :
                ]
            for pos in range(base, base + active):
                v[current][slot, :, pos - base, :] = local.arguments[name][
                    slot, :, pos % combined, :
                ]
    return ValidationCase(
        v, {**v, "out": local.expected["out"]}, rtol=local.rtol, atol=local.atol
    )


def window_tail_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, cap, chunk = p["r"], p["capacity"], p["chunk"]
    v["positions"][:] = 2 * cap + 7 + np.arange(r) % chunk
    v["enabled"][:] = 1
    v["enabled"][chunk + max(1, cap // 2) :] = 0
    expected = {**v, "kc": v["kc"].copy(), "vc": v["vc"].copy()}
    for row in range(r):
        if not v["enabled"][row]:
            continue
        if row % chunk + cap < chunk and v["enabled"][row + cap]:
            continue
        for name, current in [("kc", "current_k"), ("vc", "current_v")]:
            expected[name][row // chunk, :, v["positions"][row] % cap, :] = v[current][
                row // chunk, :, row % chunk, :
            ]
    return ValidationCase(
        v,
        expected,
        comparators={
            "kc": np.testing.assert_array_equal,
            "vc": np.testing.assert_array_equal,
        },
    )


def _controls(values, p):
    values["positions"][:] = min(4095, p["capacity"] - 1)
    values["enabled"][:] = 1
    if p["r"] > 1:
        values["enabled"][-1] = 0


def merge_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, d, splits, groups = (p[n] for n in ("r", "h", "d", "splits", "merge_splits"))
    count = splits // groups
    source = v["parts"].reshape(r, h, splits, d + 2)
    source[:, :, :, -1] = np.abs(source[:, :, :, -1]) + 0.01
    source[:, :, -count:, :d] = 0
    source[:, :, -count:, -2] = -1e30
    source[:, :, -count:, -1] = 0
    chunks = source.reshape(r, h, groups, count, d + 2).astype("float64")
    maximum = chunks[..., -2].max(axis=-1)
    weight = np.exp(chunks[..., -2] - maximum[..., None])
    expected = np.empty((r, h, groups, d + 2), dtype="float32")
    expected[..., :d] = (chunks[..., :d] * weight[..., None]).sum(axis=-2)
    expected[..., -2] = maximum
    expected[..., -1] = (chunks[..., -1] * weight).sum(axis=-1)
    return ValidationCase(v, {**v, "out": expected.reshape(-1)}, rtol=0.001, atol=2e-5)


def scores_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    _controls(v, p)
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group = h // kh
    result = np.full((r, h, cap), -1e30, dtype="float32")
    query = v["q"].reshape(r, h, d).astype("float64")
    for row in range(r):
        length = min(int(v["positions"][row]) + 1, cap) if v["enabled"][row] else 0
        if length:
            for head in range(kh):
                keys = v["kc"][row, head, :length].astype("float64")
                result[row, head * group : (head + 1) * group, :length] = (
                    query[row, head * group : (head + 1) * group] @ keys.T * d**-0.5
                ).astype("float32")
        v["kc"][row, :, length:, :] = np.nan
    return ValidationCase(v, {**v, "out": result.reshape(-1)}, rtol=0.001, atol=2e-5)


def values_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    _controls(v, p)
    r, h, kh, d, cap, splits = (
        p[n] for n in ("r", "h", "kh", "d", "capacity", "splits")
    )
    result = np.zeros((r, h, splits, d + 2), dtype="float32")
    result[:, :, :, -2] = -1e30
    scores = v["scores"].reshape(r, h, cap)
    for row in range(r):
        length = min(int(v["positions"][row]) + 1, cap) if v["enabled"][row] else 0
        span = ((length + splits * 64 - 1) // (splits * 64)) * 64
        for part in range(splits):
            begin, end = part * span, min((part + 1) * span, length)
            if end <= begin:
                continue
            for head in range(h):
                raw = scores[row, head, begin:end].astype("float64")
                peak = raw.max()
                probability = np.exp(raw - peak)
                values = v["vc"][row, head // (h // kh), begin:end].astype("float64")
                result[row, head, part, :d] = probability @ values
                result[row, head, part, d] = peak
                result[row, head, part, d + 1] = probability.sum()
        scores[row, :, length:] = np.nan
        v["vc"][row, :, length:, :] = np.nan
    return ValidationCase(v, {**v, "out": result.reshape(-1)}, rtol=0.001, atol=2e-5)


def projected_gate_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase
    from akas.ops.attention.validation import window_validation
    from akas.quantization.weights.ggml.validation import sample_weight
    from akas.quantization.weights.ggml.kernel import repack_host

    case = window_validation("window_merge", p, signature)
    v = case.arguments
    matrix = sample_weight(v["w"], 2, seed=31).reshape(p["h"], p["k"])
    score = (
        v["x"].reshape(p["r"], p["k"]).astype("float64") @ matrix.astype("float64").T
    )
    merged = case.expected["out"].reshape(p["r"], p["h"], p["d"]).astype("float64")
    expected = {
        **case.expected,
        "w": v["w"],
        "out": (merged / (1 + np.exp(-score[:, :, None])))
        .astype("float32")
        .reshape(-1),
    }
    if p.get("weight_layout", "raw") == "planar":
        raw = v["w"].view("uint8").reshape(-1)
        raw[:] = repack_host(raw)
    return ValidationCase(v, expected, rtol=0.002, atol=2e-5)


def head_rms_rotary_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    r, h, d = (p[key] for key in ("r", "h", "d"))
    values["positions"][:] = np.arange(r) % p["capacity"]
    x = values["x"].reshape(r, h, d).astype("float64")
    if p.get("normalize", True):
        x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + p.get("eps", 1e-6))
    scales = values["scale"].reshape(p["scale_heads"], d)
    x *= scales[np.arange(h) % p["scale_heads"]]
    table = values["table"][values["positions"]]
    real, imag = x[..., 0::2], x[..., 1::2]
    rotation = table[:, None, : d // 2] + 1j * table[:, None, d // 2 :]
    rotated = (real + 1j * imag) * rotation
    out = np.stack((rotated.real, rotated.imag), axis=-1).reshape(r, h * d)
    return ValidationCase(values, {**values, "out": out.astype("float32")})


def causal_grouped_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    r, h, kh, d, cap, chunk = (
        p[key] for key in ("r", "h", "kh", "d", "capacity", "chunk")
    )
    values["positions"][:] = np.arange(r) % cap
    values["enabled"][:] = 1
    if r > 1:
        values["enabled"][-1] = 0
    q = values["q"].reshape(r, h, d).astype("float64")
    kc, vc = (values[name].astype("float64") for name in ("kc", "vc"))
    out = np.zeros_like(q)
    for row, position in enumerate(values["positions"]):
        if values["enabled"][row]:
            keys = np.repeat(kc[row // chunk, :, : position + 1], h // kh, axis=0)
            vals = np.repeat(vc[row // chunk, :, : position + 1], h // kh, axis=0)
            scores = np.einsum("hd,htd->ht", q[row], keys) * d ** (-0.5)
            probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            out[row] = np.einsum("ht,htd->hd", probabilities, vals)
    return ValidationCase(values, {**values, "out": out.astype("float32").reshape(-1)})


VALIDATIONS = {
    name: validation
    for name in (
        "rope",
        "cache_write",
        "attention",
        "attention_partial",
        "attention_adaptive_partial",
        "attention_merge",
        "attention_qkv",
        "attention_q",
        "attention_kv",
    )
}


def sealkv_rht_validation(kind, parameters, signature):
    from akas.quantization.kv.sealkv.validation import validation

    return validation("rht", parameters, signature)


VALIDATIONS["rht"] = sealkv_rht_validation


def sealkv_seal_validation(kind, parameters, signature):
    from akas.quantization.kv.sealkv.validation import canonical_validation

    return canonical_validation(kind, parameters, signature)


VALIDATIONS["seal"] = sealkv_seal_validation
VALIDATIONS["sealkv_stage"] = sealkv_seal_validation
VALIDATIONS["attention_cache_extent"] = extent_validation
VALIDATIONS["attention_cache_pad"] = pad_validation
VALIDATIONS.update(
    {
        name: pipeline_validation
        for name in (
            "attention_decode_workspace",
            "attention_chunk_active",
            "attention_chunk_partial",
            "attention_chunk_merge",
            "attention_chunk_hopper",
        )
    }
)
VALIDATIONS.update(
    {
        name: window_validation
        for name in (
            "rotary_partial",
            "qkv_split",
            "window_cache",
            "window_attention",
            "window_merge",
        )
    }
)
VALIDATIONS["rotary_table"] = rotary_table_validation
VALIDATIONS["window_grouped"] = window_validation
VALIDATIONS["tile_attention_partial"] = lambda kind, p, signature: validation(
    "attention_partial", p, signature
)
VALIDATIONS["tile_window_attention"] = lambda kind, p, signature: window_validation(
    "window_attention", p, signature
)
VALIDATIONS["grouped_attention_partial"] = VALIDATIONS["tile_attention_partial"]
VALIDATIONS["grouped_window_attention"] = VALIDATIONS["tile_window_attention"]
VALIDATIONS["pipelined_attention_partial"] = VALIDATIONS["tile_attention_partial"]
VALIDATIONS["pipelined_window_attention"] = VALIDATIONS["tile_window_attention"]
VALIDATIONS["rms_rope"] = canonical_validation
VALIDATIONS["cooperative_merge"] = merge_validation
VALIDATIONS.update(
    cooperative_scores=scores_validation, cooperative_values=values_validation
)
VALIDATIONS["projected_gate_merge"] = projected_gate_validation
VALIDATIONS["qk_norm_rotary_cache"] = qk_norm_rotary_cache_validation
VALIDATIONS["rotary_compact"] = rotary_compact_validation
VALIDATIONS["head_rms_rotary"] = head_rms_rotary_validation
VALIDATIONS["causal_grouped"] = causal_grouped_validation
VALIDATIONS["full_attention"] = full_attention_validation


def full_attention_matrix_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    args = sample_arguments(signature)
    r, h, chunk = (p[name] for name in ("r", "h", "chunk"))
    x = args["x"].astype("float64")
    if kind == "full_attention_softmax":
        probability = np.exp(x - x.max(axis=-1, keepdims=True))
        out = probability / probability.sum(axis=-1, keepdims=True)
    else:
        d = p["d"]
        w = args["w"].astype("float64").reshape(r // chunk, chunk, h, d)
        w = w.transpose(0, 2, 1, 3).reshape(-1, chunk, d)
        if p["product"] == "qk":
            q = x.reshape(r // chunk, chunk, h, d).transpose(0, 2, 1, 3)
            out = (q.reshape(-1, chunk, d) @ w.swapaxes(-1, -2)) * d**-0.5
        else:
            # Normalize synthetic scores to a representative probability matrix.
            x = np.exp(x - x.max(axis=-1, keepdims=True))
            x /= x.sum(axis=-1, keepdims=True)
            args["x"][:] = x.astype("float32")
            out = (args["x"].astype("float64") @ w).reshape(r // chunk, h, chunk, d)
            out = out.transpose(0, 2, 1, 3).reshape(r, h * d)
    return ValidationCase(args, {**args, "out": out.astype("float32")}, 2e-4, 2e-5)


VALIDATIONS["full_attention_matrix"] = full_attention_matrix_validation
VALIDATIONS["full_attention_softmax"] = full_attention_matrix_validation


def full_attention_flash_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    args = sample_arguments(signature)
    r, h, d, splits = (p[name] for name in ("r", "h", "d", "splits"))
    if kind == "full_attention_flash_partial":
        q, k, v = (
            args[name].astype("float64").reshape(r, h, d).transpose(1, 0, 2)
            for name in ("q", "k", "v")
        )
        span = ((r + 32 * splits - 1) // (32 * splits)) * 32
        partial = np.empty((splits, r, h * d), dtype="float32")
        stats = np.empty((splits, r, h, 2), dtype="float32")
        for split in range(splits):
            live = slice(split * span, min(r, (split + 1) * span))
            scores = (q @ k[:, live].swapaxes(-1, -2)) * d**-0.5
            peak = scores.max(axis=-1, keepdims=True)
            prob = np.exp(scores - peak)
            partial[split] = (prob @ v[:, live]).transpose(1, 0, 2).reshape(r, h * d)
            stats[split, :, :, 0] = peak[:, :, 0].T
            stats[split, :, :, 1] = prob.sum(axis=-1).T
        return ValidationCase(
            args, {**args, "partial": partial, "stats": stats}, 2e-4, 2e-5
        )
    stats = args["stats"]
    stats[..., 1] = np.abs(stats[..., 1]) + 1
    peak = stats[..., 0].astype("float64")
    factors = np.exp(peak - peak.max(axis=0, keepdims=True))
    mass = (stats[..., 1] * factors).sum(axis=0)
    partial = args["partial"].astype("float64").reshape(splits, r, h, d)
    out = (partial * factors[..., None]).sum(axis=0) / mass[..., None]
    return ValidationCase(
        args, {**args, "out": out.reshape(r, h * d).astype("float32")}, 2e-4, 2e-5
    )


VALIDATIONS["full_attention_flash_partial"] = full_attention_flash_validation
VALIDATIONS["full_attention_flash_merge"] = full_attention_flash_validation
VALIDATIONS["qkv_rotary_cache"] = qkv_rotary_cache_validation
VALIDATIONS["window_attention_current"] = window_current_validation
VALIDATIONS["window_cache_tail"] = window_tail_validation


def relative_controls_validation(kind, p, signature):
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    expected = {
        **values,
        "out": (values["positions"] * 2 + values["enabled"]).astype("float32"),
    }
    return ValidationCase(values, expected, atol=0, rtol=0)


def relative_cache_validation(kind, p, signature):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    rows, chunk, h, kh, depth, capacity = (
        p.get(n) for n in ("r", "chunk", "h", "kh", "d", "capacity")
    )
    slots = rows // chunk
    bases = np.arange(slots) * max(capacity // 2, 1)
    if kind == "relative_decode_grouped" and rows == 1:
        # Exercise contiguous cached tiles, the current token, and ring wrap
        # at the local window size. Large caches also retain inactive tiles.
        bases[0] = min(capacity, 4096) + p["tile"] // 2
    values["positions"][:] = (bases[:, None] + np.arange(chunk)).reshape(-1)
    values["enabled"][:] = 1
    if slots > 1:
        values["enabled"][-1] = 0
    if kind == "commit_relative_cache":
        expected = {**values, "kc": values["kc"].copy(), "vc": values["vc"].copy()}
        for name, source in (("kc", "k"), ("vc", "v")):
            current = decode_bfloat16(encode_bfloat16(values[source])).reshape(
                rows, kh, depth
            )
            for row in np.flatnonzero(values["enabled"]):
                expected[name][row // chunk, :, values["positions"][row] % capacity] = (
                    current[row]
                )
        return ValidationCase(values, expected, atol=0, rtol=0)

    if kind == "relative_decode_grouped":
        for name in ("q", "k", "v"):
            values[name][:] = decode_bfloat16(encode_bfloat16(values[name]))

    tile, splits = p["tile"], p["splits"]
    out = np.zeros((rows, h, splits, depth + 2), dtype="float32")
    out[..., depth] = -1e30
    q = values["q"].reshape(rows, h, depth).astype("float64")
    relative = values["relative"].reshape(rows, h, p["relative_dim"]).astype("float64")
    current_k = values["k"].reshape(rows, kh, depth)
    current_v = values["v"].reshape(rows, kh, depth)
    sinks = decode_bfloat16(encode_bfloat16(values["sinks"]))
    for row in range(rows):
        base = bases[row // chunk]
        position = values["positions"][row]
        live = np.arange(max(0, position + 1 - capacity), position + 1)
        if values["enabled"][row] == 0:
            live = live[:0]
        for head in range(h):
            kv_head = head // (h // kh)
            for split in range(splits):
                indices = live[split * tile : (split + 1) * tile]
                past = indices[indices < base]
                new = row // chunk * chunk + indices[indices >= base] - base
                keys = np.concatenate(
                    (
                        values["kc"][row // chunk, kv_head, past % capacity],
                        current_k[new, kv_head],
                    )
                )
                vectors = np.concatenate(
                    (
                        values["vc"][row // chunk, kv_head, past % capacity],
                        current_v[new, kv_head],
                    )
                )
                logits = keys @ q[row, head] / np.sqrt(depth)
                distances = position - indices
                mask = distances < p["extent"]
                logits[mask] += (
                    relative[row, head] @ values["weights"][:, distances[mask]]
                )
                if not len(logits) and split:
                    continue
                sink = [sinks[row, head]] if split == 0 else []
                all_logits = np.concatenate((logits, sink))
                peak = all_logits.max()
                probabilities = np.exp(logits - peak)
                out[row, head, split, :depth] = probabilities @ vectors
                out[row, head, split, depth] = peak
                out[row, head, split, depth + 1] = np.exp(all_logits - peak).sum()
    expected = {**values, "out": out.reshape(-1)}

    def compare(actual, expected_out):
        actual = actual.reshape(rows, h, splits, depth + 2)
        expected_out = expected_out.reshape(rows, h, splits, depth + 2)
        # Empty splits carry only the sentinel max/denominator. Their value
        # payload is dead storage and is not read by the merge.
        np.testing.assert_allclose(
            actual[..., depth:],
            expected_out[..., depth:],
            rtol=2e-5,
            atol=2e-5,
        )
        live = expected_out[..., depth] > -1e29
        np.testing.assert_allclose(
            actual[..., :depth][live],
            expected_out[..., :depth][live],
            rtol=2e-5,
            atol=2e-5,
        )

    return ValidationCase(
        values,
        expected,
        atol=2e-5,
        rtol=2e-5,
        comparators={"out": compare},
    )


def relative_prefill_validation(kind, p, signature):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    r, chunk, heads, kv_heads, depth, cap = (
        p[name] for name in ("r", "chunk", "h", "kh", "d", "capacity")
    )
    slots = r // chunk
    bases = np.arange(slots, dtype="int32") * (cap // 2 + 1) + cap // 3
    values["positions"][:] = (bases[:, None] + np.arange(chunk)).reshape(-1)
    values["enabled"][:] = 1
    if slots > 1:
        values["enabled"][-1] = 0

    def bf16(array):
        return decode_bfloat16(encode_bfloat16(array))

    query = bf16(values["q"]).reshape(r, heads, depth).astype("float64")
    current_k = bf16(values["k"]).reshape(r, kv_heads, depth)
    current_v = bf16(values["v"]).reshape(r, kv_heads, depth)
    relative = values["relative"].reshape(r, heads, p["relative_dim"]).astype("float64")
    sinks = bf16(values["sinks"])
    out = np.zeros((r, heads, depth), dtype="float32")
    for slot, base in enumerate(bases):
        start = slot * chunk
        rows = np.flatnonzero(values["enabled"][start : start + chunk]) + start
        if not rows.size:
            continue
        positions = values["positions"][rows]
        live = np.arange(max(0, positions.min() + 1 - cap), positions.max() + 1)
        cached = live[live < base] % cap
        fresh = live[live >= base] - base + start
        for head in range(heads):
            kh = head // (heads // kv_heads)
            keys = np.concatenate(
                (values["kc"][slot, kh, cached], current_k[fresh, kh])
            ).astype("float64")
            vectors = np.concatenate(
                (values["vc"][slot, kh, cached], current_v[fresh, kh])
            ).astype("float64")
            # Share cache gathers across queries, with bounded score workspace.
            for first in range(0, rows.size, 32):
                batch = rows[first : first + 32]
                distances = positions[first : first + 32, None] - live
                valid = (distances >= 0) & (distances < cap)
                logits = query[batch, head] @ keys.T / np.sqrt(depth)
                bias = relative[batch, head] @ values["weights"]
                row_index, key_index = np.nonzero(valid & (distances < p["extent"]))
                logits[row_index, key_index] += bias[
                    row_index, distances[row_index, key_index]
                ]
                logits[~valid] = -np.inf
                sink = sinks[batch, head]
                peak = np.maximum(logits.max(axis=1), sink)
                prob = np.exp(logits - peak[:, None])
                denominator = prob.sum(axis=1) + np.exp(sink - peak)
                out[batch, head] = (prob @ vectors) / denominator[:, None]
    return ValidationCase(
        values, {**values, "out": out.reshape(values["q"].shape)}, atol=2e-4, rtol=0.008
    )


def relative_webgpu_validation(kind, p, signature):
    """Reference for the packed WebGPU relative-attention ABI."""
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    rows, chunk, heads, kv_heads, depth, cap = (
        p[name] for name in ("r", "chunk", "h", "kh", "d", "capacity")
    )
    slots = rows // chunk
    bases = np.arange(slots, dtype="int32") * (cap // 2 + 1) + cap // 3
    positions = (bases[:, None] + np.arange(chunk)).reshape(-1)
    enabled = np.ones(rows, dtype="int32")
    if slots > 1:
        enabled[-chunk:] = 0
    values["controls"][:] = (positions * 2 + enabled).astype("float32")

    def bf16(array):
        return decode_bfloat16(encode_bfloat16(array))

    qkv = values["qkv"].reshape(rows, (heads + 2 * kv_heads) * depth)
    relative_sinks = values["relative_sinks"].reshape(
        rows, heads * (p["relative_dim"] + 1)
    )
    query = bf16(qkv[:, : heads * depth]).reshape(rows, heads, depth).astype("float64")
    current_k = bf16(qkv[:, heads * depth : (heads + kv_heads) * depth]).reshape(
        rows, kv_heads, depth
    )
    current_v = bf16(qkv[:, (heads + kv_heads) * depth :]).reshape(
        rows, kv_heads, depth
    )
    relative = (
        relative_sinks[:, : heads * p["relative_dim"]]
        .reshape(rows, heads, p["relative_dim"])
        .astype("float64")
    )
    sinks = bf16(relative_sinks[:, heads * p["relative_dim"] :])
    weights = values["weights"]
    kc, vc = bf16(values["kc"]), bf16(values["vc"])
    out = np.zeros((rows, heads, depth), dtype="float32")
    for slot, base in enumerate(bases):
        start = slot * chunk
        live_rows = np.flatnonzero(enabled[start : start + chunk]) + start
        if not live_rows.size:
            continue
        row_positions = positions[live_rows]
        live = np.arange(max(0, row_positions.min() + 1 - cap), row_positions.max() + 1)
        cached = live[live < base] % cap
        fresh = live[live >= base] - base + start
        for head in range(heads):
            kv_head = head // (heads // kv_heads)
            keys = np.concatenate(
                (kc[slot, kv_head, cached], current_k[fresh, kv_head])
            ).astype("float64")
            vectors = np.concatenate(
                (vc[slot, kv_head, cached], current_v[fresh, kv_head])
            ).astype("float64")
            for first in range(0, live_rows.size, 32):
                batch = live_rows[first : first + 32]
                distances = positions[batch, None] - live
                valid = (distances >= 0) & (distances < cap)
                logits = query[batch, head] @ keys.T / np.sqrt(depth)
                bias = relative[batch, head] @ weights
                row_index, key_index = np.nonzero(valid & (distances < p["extent"]))
                logits[row_index, key_index] += bias[
                    row_index, distances[row_index, key_index]
                ]
                logits[~valid] = -np.inf
                sink = sinks[batch, head]
                peak = np.maximum(logits.max(axis=1), sink)
                probability = np.exp(logits - peak[:, None])
                denominator = probability.sum(axis=1) + np.exp(sink - peak)
                out[batch, head] = (probability @ vectors) / denominator[:, None]
    return ValidationCase(
        values,
        {**values, "out": out.reshape(rows, heads * depth)},
        atol=2e-4,
        rtol=0.008,
    )


def block_bidirectional_validation(kind, p, signature):
    """Independent reference for Elephant-1's per-row inclusive attention limit."""
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    def rounded(value):
        return decode_bfloat16(encode_bfloat16(np.asarray(value, dtype="float32")))

    values = sample_arguments(signature)
    slots, chunk = (p["slots"], p["chunk"])
    rows = slots * chunk
    heads, kh, d, cap = (p["heads"], p["kv_heads"], p["d"], p["capacity"])
    group = heads // kh
    values["mapping"][:] = np.arange(slots, dtype="int32")[::-1]
    starts = np.minimum(np.arange(slots) * 3, max(0, cap - chunk))
    lengths = [
        chunk if slot + 1 < slots else max(1, chunk - 1) for slot in range(slots)
    ]
    for slot, length in enumerate(lengths):
        lo = slot * chunk
        values["positions"][lo : lo + chunk] = starts[slot] + length - 1
        values["lengths"][lo : lo + chunk] = 0
        values["lengths"][lo : lo + length] = 1
    expected = {name: value.copy() for name, value in values.items()}
    for slot, length in enumerate(lengths):
        request = int(values["mapping"][slot])
        limit = int(starts[slot] + length)
        keys = rounded(values["kc"][request, :, :limit]).astype("float64")
        vals = rounded(values["vc"][request, :, :limit]).astype("float64")
        for row in range(slot * chunk, slot * chunk + chunk):
            if not values["lengths"][row]:
                expected["out"][row] = 0
                continue
            q = rounded(values["q"][row]).astype("float64")
            for head in range(heads):
                cache_head = head // group
                scores = keys[cache_head] @ q[head] * d**-0.5
                probabilities = np.exp(scores - scores.max())
                probabilities /= probabilities.sum()
                value = probabilities @ vals[cache_head]
                gate = rounded(
                    values["proj"][row, head * 2 * d + d : head * 2 * d + 2 * d]
                )
                expected["out"][row, head * d : (head + 1) * d] = rounded(
                    rounded(value) / (1 + np.exp(-gate))
                )
    return ValidationCase(values, expected)


VALIDATIONS["attention_block"] = block_bidirectional_validation


def _control(control):
    position = int(control * 0.5)
    return position, int(control) - 2 * position


def _q8_codes(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    peak = np.max(np.abs(values), axis=-1, keepdims=True)
    scale = np.maximum(peak, np.float32(1e-12)) / np.float32(127.0)
    codes = np.clip(np.rint(values / scale), -127, 127).astype(np.int32)
    return codes, scale.astype(np.float32)


def _decode_q8(words, scales):
    import numpy as np

    words = np.asarray(words)
    flat = words.reshape(-1, 1)
    bytes_ = ((flat >> (8 * np.arange(4, dtype=np.uint32))) & 255).astype(np.int32)
    codes = ((bytes_ ^ 128) - 128).reshape(*words.shape, 4)
    scales = np.asarray(scales, dtype=np.float64)
    return (codes.astype(np.float64) * scales[..., None]).reshape(*words.shape[:-1], -1)


def nanbeige_fp8_validation(kind, p, signature):
    """Independent quantized-Q/K/V grouped-attention partial oracle."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    splits = p["splits"]
    bk = p.get("block_k", 32)
    q_stride = p.get("q_stride", h * d)
    group = h // kh
    v["controls"][:] = float(2 * 5 + 1)
    length = min(5 + 1, cap)
    rng = np.random.default_rng(113)
    v["q"][:] = rng.normal(0, 0.15, v["q"].shape).astype("float32")
    v["kc"][:] = rng.integers(0, 256, v["kc"].shape, dtype=np.uint32)
    v["vc"][:] = rng.integers(0, 256, v["vc"].shape, dtype=np.uint32)
    v["ks"][:] = np.float32(0.015625)
    v["vs"][:] = np.float32(0.0078125)
    expected = {name: value.copy() for name, value in v.items()}
    # The FP8 partial kernel leaves inactive split rows untouched. Start from
    # the same zero-initialized output storage so only active split rows have
    # semantic content; this also makes the oracle independent of scratch.
    v["out"][:] = 0.0
    partial = splits > 1
    out = np.zeros((r, h, splits, d + 2) if partial else (r, h, d), dtype=np.float32)
    tiles = (length + bk - 1) // bk
    per_split = (tiles + splits - 1) // splits
    active = (tiles + per_split - 1) // per_split
    chunk = p.get("chunk", 1)
    for row in range(r):
        q_row = v["q"][row * q_stride : row * q_stride + h * d]
        for head in range(h):
            query = q_row[head * d : (head + 1) * d].reshape(4, 32)
            q_codes, q_scales = _q8_codes(query)
            query = (q_codes * q_scales).reshape(-1)
            kv_head = head // group
            slot = row // chunk
            keys = _decode_q8(
                v["kc"][slot, kv_head, :length],
                v["ks"][slot, kv_head, :length],
            )
            values = _decode_q8(
                v["vc"][slot, kv_head, :length],
                v["vs"][slot, kv_head, :length],
            )
            for split in range(active):
                begin_tile = split * per_split
                end_tile = min((split + 1) * per_split, tiles)
                if begin_tile >= end_tile:
                    continue
                token = np.arange(begin_tile * bk, min(end_tile * bk, length))
                if token.size == 0:
                    continue
                scores = (keys[token] @ query.astype(np.float64)) * d**-0.5
                maximum = float(np.max(scores))
                probabilities = np.exp2((scores - maximum) * 1.4426950408889634)
                total = probabilities.sum()
                value = (probabilities[:, None] * values[token]).sum(axis=0)
                if partial:
                    out[row, head, split, :d] = value
                    out[row, head, split, d] = maximum
                    out[row, head, split, d + 1] = total
                else:
                    out[row, head] = value / max(total, 1e-20)
    expected["out"][:] = out.reshape(-1)
    return ValidationCase(v, expected, rtol=0.01, atol=0.005)


def nanbeige_merge_validation(kind, p, signature):
    """Independent merge oracle matching the active-tile partition contract."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, h, d, splits = (p[n] for n in ("r", "h", "d", "splits"))
    bk = p.get("block_k", 32)
    v["controls"][:] = float(2 * 5 + 1)
    length = min(5 + 1, p["capacity"])
    tiles = (length + bk - 1) // bk
    per_split = (tiles + splits - 1) // splits
    active = (tiles + per_split - 1) // per_split
    expected = {name: value.copy() for name, value in v.items()}
    parts = v["parts"].reshape(r, h, splits, d + 2).astype(np.float64)
    out = np.zeros((r, h, d), dtype=np.float64)
    for row in range(r):
        for head in range(h):
            selected = parts[row, head, :active]
            peak = np.max(selected[:, d])
            factors = np.exp2((selected[:, d] - peak) * 1.4426950408889634)
            total = np.sum(selected[:, d + 1] * factors)
            out[row, head] = np.sum(selected[:, :d] * factors[:, None], axis=0) / max(
                total, 1e-30
            )
    expected["out"][:] = out.reshape(-1).astype("float32")
    return ValidationCase(v, expected, rtol=0.001, atol=2e-5)


def cache_write_pair_validation(kind, p, signature):
    """Exact Q8 pair-cache writes with constant codewords."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, kh, d, cap, chunk = (p[n] for n in ("r", "kh", "d", "capacity", "chunk"))
    v["keys"][:] = 127
    v["values"][:] = 127
    v["controls"][:] = float(2 * 5 + 1)
    expected = {name: value.copy() for name, value in v.items()}
    for row in range(r):
        position, enabled = _control(v["controls"][row])
        if not enabled:
            continue
        slot = row // chunk
        for head in range(kh):
            expected["ks"][slot, head, position, :] = 1
            expected["vs"][slot, head, position, :] = 1
            expected["kc"][slot, head, position, :] = np.uint32(0x7F7F7F7F)
            expected["vc"][slot, head, position, :] = np.uint32(0x7F7F7F7F)
    return ValidationCase(v, expected, rtol=0, atol=0)


def rotary_cache_q8_validation(kind, p, signature):
    """Identity-rotation Q8 cache/qkv oracle with exact codewords."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, hq, hk, d = (p[n] for n in ("r", "hq", "hk", "d"))
    rot, stride = p["rotary"], p["stride"]
    half = rot // 2
    v["qkv"][:] = 127
    v["controls"][:] = float(2 * 5 + 1)
    rope = np.zeros_like(v["rope"])
    position = 5
    for row in (position % stride, stride + position // stride):
        rope[row, :half] = 1
    v["rope"][:] = rope
    expected = {name: value.copy() for name, value in v.items()}
    expected["qkv"][:] = 127
    for row in range(r):
        pos, enabled = _control(v["controls"][row])
        if not enabled:
            continue
        slot = row // p.get("chunk", 1)
        for head in range(hk):
            expected["ks"][slot, head, pos, :] = 1
            expected["vs"][slot, head, pos, :] = 1
            expected["kc"][slot, head, pos, :] = np.uint32(0x7F7F7F7F)
            expected["vc"][slot, head, pos, :] = np.uint32(0x7F7F7F7F)
    return ValidationCase(v, expected, rtol=0, atol=0)


def rotary_pair_validation(kind, p, signature):
    """Identity-rotation oracle for the paired compact-RoPE operation."""
    from akas.validation import ValidationCase, sample_arguments

    v = sample_arguments(signature)
    r, d, rot = p["r"], p["d"], p["rotary"]
    stride = p["stride"]
    half = rot // 2
    position = 5
    v["positions"][:] = position
    v["fine"][:] = 0
    v["coarse"][:] = 0
    v["fine"][position % stride, :half] = 1
    v["coarse"][position // stride, :half] = 1
    expected = {name: value.copy() for name, value in v.items()}
    expected["qr"][:] = v["q"].reshape(r, -1)
    expected["kr"][:] = v["k"].reshape(r, -1)
    return ValidationCase(v, expected, rtol=0, atol=0)


VALIDATIONS.update(
    {
        "attention_fp8": nanbeige_fp8_validation,
        "attention_merge_fp8": nanbeige_merge_validation,
        "cache_write_pair": cache_write_pair_validation,
        "rotary_cache_q8": rotary_cache_q8_validation,
        "rotary_pair": rotary_pair_validation,
    }
)
