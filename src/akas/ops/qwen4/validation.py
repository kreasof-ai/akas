"""Independent numerical and state qualification for Qwen4 operations."""

import numpy as np

from akas.validation import ValidationCase, sample_arguments


def _bf16(values):
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

    return decode_bfloat16(encode_bfloat16(np.asarray(values, dtype="float32")))


def _rope(values, positions, theta, dim):
    result = values.copy()
    for index in range(values.shape[0]):
        position = positions[index]
        for j in range(64):
            angle = position * np.exp(-2 * (j % 32) / 64 * np.log(theta))
            pair = values[index, (j + 32) % 64]
            result[index, j] = values[index, j] * np.cos(angle) + (
                -pair if j < 32 else pair
            ) * np.sin(angle)
    return result


def group_rms_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, groups, width, eps = (p[n] for n in ("r", "groups", "width", "eps"))
    x = values["x"].reshape(rows, groups, width).astype("float64")
    w = values["w"].reshape(groups, width).astype("float64")
    out = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * (1 + w)
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"] = _bf16(out.reshape(rows, groups * width))
    return ValidationCase(values, expected)


def hyper_mix_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, width, count = (p[n] for n in ("r", "width", "count"))
    normed = values["normed"].reshape(rows, count, width).astype("float64")
    up = _bf16(values["up"]).reshape(rows, count, width).astype("float64")
    mix = _bf16(1 / (1 + np.exp(-up))).astype("float64")
    out = np.mean(_bf16(normed * mix), axis=1)
    return ValidationCase(values, {**values, "out": _bf16(out)}, rtol=0.002, atol=0.002)


def hyper_update_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, width, count = (p[n] for n in ("r", "width", "count"))
    hyper = values["hyper"].reshape(rows, count, width).astype("float64")
    block = _bf16(values["block"]).astype("float64")
    offset = p.get("injection_offset", 0)
    injection = _bf16(values["injection"][:, offset : offset + count]).astype("float64")
    weight = _bf16(2 / (1 + np.exp(-injection / 4))).astype("float64")
    out = hyper + _bf16(block[:, None, :] * weight[:, :, None])
    return ValidationCase(
        values, {**values, "out": _bf16(out.reshape(rows, count * width))}
    )


def hyper_project_mix_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, width, branches, depth = (p[name] for name in ("r", "width", "count", "k"))
    normed = values["normed"].reshape(rows, branches, width)
    weights = values["w"].reshape(branches * width, depth).astype("float64")
    out = np.empty((rows, width), "float32")
    for start in range(0, rows, 256):
        stop = min(start + 256, rows)
        up = _bf16(values["x"][start:stop].astype("float64") @ weights.T)
        gate = _bf16(
            1
            / (1 + np.exp(-up.astype("float64").reshape(stop - start, branches, width)))
        ).astype("float64")
        out[start:stop] = _bf16(np.mean(_bf16(normed[start:stop] * gate), axis=1))
    return ValidationCase(values, {**values, "out": out}, rtol=0.002, atol=0.002)


def hyper_update_norm_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, width, branches, offset = (
        p[name] for name in ("r", "width", "count", "injection_offset")
    )
    hyper = values["hyper"].reshape(rows, branches, width).astype("float64")
    block = _bf16(values["block"]).astype("float64")
    injection = _bf16(values["injection"][:, offset : offset + branches]).astype(
        "float64"
    )
    weight = _bf16(2 / (1 + np.exp(-injection / 4))).astype("float64")
    residual = _bf16(hyper + _bf16(block[:, None, :] * weight[:, :, None]))
    updated = residual.astype("float64")
    weight = values["w"].reshape(branches, width).astype("float64")
    normalized = updated / np.sqrt(
        np.mean(updated * updated, axis=-1, keepdims=True) + p["eps"]
    )
    return ValidationCase(
        values,
        {
            **values,
            "out": residual.reshape(rows, branches * width),
            "normed": _bf16(normalized * (1 + weight)).reshape(rows, branches * width),
        },
    )


def ngram_context_validation(kind, p, signature):
    values = sample_arguments(signature)
    slots, chunk, eos = p["slots"], p["chunk"], p["eos"]
    values["mapping"][:] = np.arange(slots) % p["pool"]
    values["lengths"][:] = chunk
    if slots > 1:
        values["lengths"][-1] = max(0, chunk - 1)
    values["position"][:] = 0
    values["tokens"][:] = (
        np.arange(slots * chunk).reshape(slots, chunk) % 1000
    ).reshape(-1)
    values["state"][:] = np.arange(p["pool"] * 2).reshape(p["pool"], 2) % 17
    expected = {name: value.copy() for name, value in values.items()}
    context = expected["context"]
    state = expected["state"]
    for slot in range(slots):
        request = values["mapping"][slot]
        old0, old1 = values["state"][request]
        start = values["position"][request]
        for t in range(chunk):
            row = slot * chunk + t
            if t >= values["lengths"][slot]:
                context[row] = eos
                continue
            current = values["tokens"][row]
            if t == 0:
                previous = old1 if start > 0 else eos
                before = old0 if start > 0 else eos
            elif t == 1:
                previous = values["tokens"][row - 1]
                before = old1 if start > 0 else eos
            else:
                previous = values["tokens"][row - 1]
                before = values["tokens"][row - 2]
            if previous == eos:
                before = eos
            context[row] = current, previous, before
        live = values["lengths"][slot]
        if live >= 2:
            state[request] = (
                values["tokens"][slot * chunk + live - 2],
                values["tokens"][slot * chunk + live - 1],
            )
        elif live == 1:
            state[request] = (
                old1 if start > 0 else eos,
                values["tokens"][slot * chunk],
            )
    return ValidationCase(values, expected, rtol=0, atol=0)


def ple_embed_validation(kind, p, signature):
    from akas.quantization.host import decode_storage

    values = sample_arguments([arg for arg in signature if arg["name"] != "table"])
    rows, heads, width = p["r"], p["heads"], p["width"]
    table_rows = p["table_rows"]
    values["context"][:] = np.arange(rows * 3).reshape(rows, 3) % 31
    values["multipliers"][:] = np.array([3, 5, 7], dtype="int64")
    values["sizes"][:] = np.arange(heads, dtype="int64") + 11
    values["offsets"][:] = np.arange(heads, dtype="int64") * 13
    if table_rows * width > np.iinfo(np.int32).max:
        values["offsets"][1::2] = table_rows - values["sizes"][1::2]
    values["scale"][:] = 0.03125
    tokens = values["context"].astype("int64") * values["multipliers"]
    bigram = tokens[:, 0] ^ tokens[:, 1]
    trigram = bigram ^ tokens[:, 2]
    order = np.arange(heads) // p["heads_per_ngram"] + 2
    mixed = np.where(order == 3, trigram[:, None], bigram[:, None])
    indices = values["offsets"] + mixed % values["sizes"]

    # The device still receives the full table; only the addressed rows need
    # nonzero fixture data and host dequantization.
    table = values["table"] = np.zeros((table_rows, width), dtype="uint8")
    used = np.unique(indices)
    table[used] = (used[:, None] * width + np.arange(width)) % 60
    out = decode_storage(table[indices]) * values["scale"][0]
    return ValidationCase(values, {**values, "out": _bf16(out.reshape(rows, -1))})


def ple_gate_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, groups, width, eps = (p[n] for n in ("r", "groups", "width", "eps"))
    gated = np.empty_like(values["gated"])
    conv_input = np.empty_like(values["conv_input"])
    key_weight, query_weight, conv_weight = (
        1 + values[f"{name}_weight"].reshape(groups, width)
        for name in ("key", "query", "conv")
    )
    for start in range(0, rows, 256):
        tile = slice(start, start + 256)
        shape = (-1, groups, width)
        key = _bf16(values["key"][tile]).reshape(shape).astype("float64")
        query = values["hyper"][tile].reshape(shape).astype("float64")
        value = _bf16(values["value"][tile]).astype("float64")
        key /= np.sqrt(np.mean(key * key, axis=-1, keepdims=True) + eps)
        query /= np.sqrt(np.mean(query * query, axis=-1, keepdims=True) + eps)
        key = _bf16(key * key_weight).astype("float64")
        query = _bf16(query * query_weight).astype("float64")
        products = _bf16(key * query).astype("float64")
        gate = _bf16(np.sum(products, axis=-1, keepdims=True)).astype("float64")
        gate = _bf16(gate / np.sqrt(width)).astype("float64")
        gate = np.sign(gate) * _bf16(np.sqrt(np.maximum(np.abs(gate), 1e-6))).astype(
            "float64"
        )
        gate = _bf16(1 / (1 + np.exp(-gate))).astype("float64")
        mixed = _bf16(gate * value[:, None, :]).astype("float64")
        conv = mixed / np.sqrt(np.mean(mixed * mixed, axis=-1, keepdims=True) + eps)
        gated[tile] = mixed.reshape(-1, groups * width)
        conv_input[tile] = _bf16(conv * conv_weight).reshape(-1, groups * width)
    return ValidationCase(
        values,
        {**values, "gated": gated, "conv_input": conv_input},
    )


def ple_conv_validation(kind, p, signature):
    values = sample_arguments(signature)
    slots, chunk, width = p["slots"], p["chunk"], p["width"]
    values["mapping"][:] = np.arange(slots) % p["pool"]
    values["lengths"][:] = chunk
    if slots > 1:
        values["lengths"][-1] = max(0, chunk - 1)
    expected = {name: value.copy() for name, value in values.items()}
    x = values["x"].reshape(slots, chunk, width)
    w = values["w"][:, 0].astype("float64")
    state = expected["state"]
    out = expected["out"].reshape(slots, chunk, width)
    for slot in range(slots):
        request = values["mapping"][slot]
        history = values["state"][request].astype("float64").copy()
        for t in range(chunk):
            row = slot * chunk + t
            if t < values["lengths"][slot]:
                current = float(values["x"][row, 0])
                value = (
                    history[0] * w[:, 0]
                    + history[3] * w[:, 1]
                    + history[6] * w[:, 2]
                    + x[slot, t] * w[:, 3]
                )
                value = _bf16(value).astype("float64")
                value = _bf16(value / (1 + np.exp(-value))).astype("float64")
                combined = _bf16(values["gated"][row].astype("float64") + value).astype(
                    "float64"
                )
                out[slot, t] = _bf16(values["hyper"][row].astype("float64") + combined)
                history[:-1] = history[1:]
                history[-1] = x[slot, t]
            else:
                out[slot, t] = 0
        state[request] = history
    return ValidationCase(values, expected)


def qsa_qk_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, heads, dim = p["r"], p["heads"], p["dim"]
    projection = _bf16(values["projection"]).reshape(rows, (heads + 1) * dim)
    positions = values["positions"]
    query = np.zeros((rows, heads, dim), dtype="float32")
    for row in range(rows):
        for head in range(heads):
            value = projection[row, head * dim : (head + 1) * dim].astype("float64")
            value = value / np.sqrt(np.mean(value * value) + p["eps"])
            value = value * (1 + values["q_weight"].astype("float64"))
            query[row, head] = _rope(
                value[None, :], positions[row : row + 1], p["theta"], dim
            )[0]
    key = projection[:, heads * dim :]
    return ValidationCase(
        values,
        {**values, "query": _bf16(query), "key": _bf16(key)},
    )


def qsa_compress_validation(kind, p, signature):
    values = sample_arguments(signature)
    slots, chunk, ratio, dim = p["slots"], p["chunk"], p["ratio"], p["dim"]
    values["mapping"][:] = np.arange(slots) % p["pool"]
    values["lengths"][:] = chunk
    if slots > 1:
        values["lengths"][-1] = max(0, chunk - 1)
    values["positions"][:] = np.arange(p["pool"]) % ratio
    expected = {name: value.copy() for name, value in values.items()}
    compressed = expected["compressed"]
    for slot in range(slots):
        request = values["mapping"][slot]
        start = values["positions"][request]
        total = start + values["lengths"][slot]
        for group in range(p["groups"]):
            first = group * ratio
            if not (first + ratio > start and first + ratio <= total):
                continue
            old_start = start - start % ratio
            rows = []
            for part in range(ratio):
                absolute = first + part
                if absolute >= start:
                    rows.append(values["key"][slot * chunk + absolute - start])
                else:
                    rows.append(values["tail"][request, absolute - old_start])
            value = np.mean(np.asarray(rows, dtype="float64"), axis=0)
            value = _bf16(value).astype("float64")
            value = value / np.sqrt(np.mean(value * value) + p["eps"])
            value = value * (1 + values["k_weight"].astype("float64"))
            compressed[request, group] = _bf16(
                _rope(value[None, :], [first], p["theta"], dim)[0]
            )
    return ValidationCase(values, expected)


def qsa_tail_validation(kind, p, signature):
    values = sample_arguments(signature)
    slots, chunk, ratio, dim = p["slots"], p["chunk"], p["ratio"], p["dim"]
    values["mapping"][:] = np.arange(slots) % p["pool"]
    values["lengths"][:] = chunk
    if slots > 1:
        values["lengths"][-1] = max(0, chunk - 1)
    values["positions"][:] = np.arange(p["pool"]) % ratio
    expected = {name: value.copy() for name, value in values.items()}
    tail = expected["tail"]
    for slot in range(slots):
        request = values["mapping"][slot]
        start = values["positions"][request]
        total = start + values["lengths"][slot]
        count = total % ratio
        if not count:
            continue
        old_start = start - start % ratio
        first = total - count
        for part in range(count):
            absolute = first + part
            if absolute >= start:
                tail[request, part] = values["key"][slot * chunk + absolute - start]
            else:
                tail[request, part] = values["tail"][request, absolute - old_start]
        tail[request, count:] = 0
    return ValidationCase(values, expected, rtol=0, atol=0)


def qsa_select_validation(kind, p, signature):
    values = sample_arguments(signature)
    slots, chunk = p["slots"], p["chunk"]
    ratio, budget, dim = p["ratio"], p["budget"], p["dim"]
    values["mapping"][:] = np.arange(slots) % p["pool"]
    values["lengths"][:] = chunk
    if slots > 1:
        values["lengths"][-1] = max(0, chunk - 1)
    values["positions"][:] = (
        p["groups"] * ratio - (slots * chunk) // 2 + np.arange(slots * chunk)
    )
    expected = {name: value.copy() for name, value in values.items()}
    indices = expected["indices"]
    group_budget = budget // ratio
    for row in range(slots * chunk):
        slot, local = row // chunk, row % chunk
        request = values["mapping"][slot]
        if request < 0 or local >= values["lengths"][slot]:
            indices[row] = -1
            continue
        position = values["positions"][row]
        complete = (position + 1) // ratio
        tail = position + 1 - complete * ratio
        if complete <= group_budget:
            selected = list(range(complete))
        else:
            scores = []
            for group in range(complete):
                score = 0.0
                for head in range(4):
                    score += np.maximum(
                        values["query"][row, head].astype("float64")
                        * values["compressed"][request, group].astype("float64"),
                        0,
                    ).sum()
                scores.append(score / np.sqrt(dim))
            order = np.argsort(-np.asarray(scores), kind="stable")[:group_budget]
            selected = sorted(order.tolist())
        flat = [group * ratio + part for group in selected for part in range(ratio)]
        flat += [-1] * (budget - len(flat))
        flat += [
            complete * ratio + part if part < tail else -1 for part in range(ratio - 1)
        ]
        indices[row] = flat
    return ValidationCase(values, expected, rtol=0, atol=0)


def _qsa_ranking_inputs(p, signature):
    values = sample_arguments(signature)
    slots, chunk, groups, ratio = (
        p[name] for name in ("slots", "chunk", "groups", "ratio")
    )
    values["mapping"][:] = p["pool"] - 1 - np.arange(slots)
    values["positions"][:] = groups * ratio - 1
    values["lengths"][:] = chunk
    if slots > 1:
        values["positions"][chunk] = max(0, min(groups * ratio, p["budget"]) - 2)
        values["lengths"][-1] = chunk - 1
    return values


def qsa_score_validation(kind, p, signature):
    values = _qsa_ranking_inputs(p, signature)
    scores = np.zeros_like(values["scores"])
    groups, ratio, chunk = (p[name] for name in ("groups", "ratio", "chunk"))
    for row, position in enumerate(values["positions"]):
        slot, token = divmod(row, chunk)
        complete = (position + 1) // ratio
        if token < values["lengths"][slot] and complete > p["budget"] // ratio:
            assert complete <= groups
            q = values["query"][row].astype("float64")
            k = values["compressed"][values["mapping"][slot], :complete].astype(
                "float64"
            )
            scores[row, :complete] = np.maximum(q @ k.T, 0).sum(axis=0) / np.sqrt(
                p["dim"]
            )
    return ValidationCase(values, {**values, "scores": scores})


def qsa_select_scores_validation(kind, p, signature):
    values = _qsa_ranking_inputs(p, signature)
    scores = values["scores"]
    np.abs(scores, out=scores)
    # All scores tied in one sparse row, to check the context-order tie break.
    if len(scores) > 1:
        scores[0] = 0
    groups, ratio, budget, chunk = (
        p[name] for name in ("groups", "ratio", "budget", "chunk")
    )
    indices = np.full_like(values["indices"], -1)
    for row, position in enumerate(values["positions"]):
        slot, token = divmod(row, chunk)
        if token >= values["lengths"][slot]:
            continue
        complete = min((position + 1) // ratio, groups)
        if complete <= budget // ratio:
            chosen = np.arange(complete)
        else:
            ranked = np.argsort(-scores[row, :complete], stable=True)
            chosen = np.sort(ranked[: budget // ratio])
        indices[row, : len(chosen) * ratio] = (
            chosen[:, None] * ratio + np.arange(ratio)
        ).ravel()
        tail = (position + 1) % ratio
        indices[row, budget : budget + tail] = complete * ratio + np.arange(tail)
    return ValidationCase(values, {**values, "indices": indices}, rtol=0, atol=0)


def _qsa_attention_reference(values, p, kc, vc):
    slots, chunk, capacity = p["slots"], p["chunk"], p["capacity"]
    rows = slots * chunk
    values["mapping"][:] = np.arange(slots) % p["pool"]
    values["indices"][:] = np.arange(p["selected"])[None, :].repeat(rows, axis=0)
    values["indices"][:] %= capacity
    if rows > 1:
        values["indices"][-1, -3:] = -1
    out = np.zeros((rows, 16, 256), dtype="float32")
    gates = _bf16(values["projection"].reshape(rows, 16, 512)[..., 256:])
    for row in range(rows):
        request = values["mapping"][row // chunk]
        indices = values["indices"][row]
        live = indices[(indices >= 0) & (indices < capacity)]
        if request < 0 or not live.size:
            continue
        for group in range(2):
            heads = slice(group * 8, (group + 1) * 8)
            query = values["q"][row, heads].astype("float64")
            keys = kc[request, group, live].astype("float64")
            vectors = vc[request, group, live].astype("float64")
            scores = query @ keys.T / 16
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            value = _bf16(weights @ vectors).astype("float64")
            out[row, heads] = value / (1 + np.exp(-gates[row, heads]))
    return ValidationCase(values, {**values, "out": _bf16(out.reshape(rows, 4096))})


def qsa_attention_validation(kind, p, signature):
    values = sample_arguments(signature)
    if "ks" not in values:
        return _qsa_attention_reference(values, p, values["kc"], values["vc"])
    from akas.quantization.kv.nvfp4.validation import decode

    return _qsa_attention_reference(
        values,
        p,
        decode(values["kc"], values["ks"]),
        decode(values["vc"], values["vs"]),
    )


def _qsa_partial_reference(values, p, kc, vc):
    slots, chunk, capacity, selected, splits = (
        p[name] for name in ("slots", "chunk", "capacity", "selected", "splits")
    )
    rows = slots * chunk
    values["mapping"][:] = p["pool"] - 1 - np.arange(slots)
    values["indices"][:] = np.arange(selected) % capacity
    values["indices"][0, -max(1, selected // 4) :] = -1
    if rows > 1:
        values["indices"][-1] = -1
    out = np.zeros_like(values["partial"])
    roundoff = np.zeros_like(out)
    stats = np.zeros_like(values["stats"])
    span = (selected + splits - 1) // splits
    for row in range(rows):
        request = values["mapping"][row // chunk]
        for split, begin in enumerate(range(0, selected, span)):
            indices = values["indices"][row, begin : begin + span]
            active = indices[indices >= 0]
            if not active.size:
                continue
            for head in range(2):
                q = values["q"][row, 8 * head : 8 * (head + 1)].astype("float64")
                key = kc[request, head, active].astype("float64")
                score = q @ key.T / 16
                maximum = score.max(axis=1)
                probability = np.exp(score - maximum[:, None])
                vectors = vc[request, head, active]
                out[row, head, split] = probability @ vectors
                # The device rounds each tile's probability operand to BF16
                # before the value MMA. Rescaling changes neither this bound
                # nor its dependence on the absolute value contributions.
                roundoff[row, head, split] = (probability @ np.abs(vectors)) * 2**-8
                stats[row, head, split, :, 0] = maximum
                stats[row, head, split, :, 1] = probability.sum(axis=1)

    def compare_partial(actual, reference):
        np.testing.assert_array_less(np.abs(actual - reference), roundoff + 2e-5)

    return ValidationCase(
        values,
        {**values, "partial": out, "stats": stats},
        rtol=2e-5,
        atol=2e-5,
        comparators={"partial": compare_partial},
    )


def qsa_partial_validation(kind, p, signature):
    values = sample_arguments(signature)
    if "ks" not in values:
        return _qsa_partial_reference(values, p, values["kc"], values["vc"])
    from akas.quantization.kv.nvfp4.validation import decode

    return _qsa_partial_reference(
        values,
        p,
        decode(values["kc"], values["ks"]),
        decode(values["vc"], values["vs"]),
    )


def qsa_merge_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows = p["slots"] * p["chunk"]
    stats = values["stats"].astype("float64")
    stats[..., 1] = np.abs(stats[..., 1])
    stats[0, :, 0, :, 1] = 0
    if rows > 1:
        stats[-1, ..., 1] = 0
    values["stats"][:] = stats
    weights = np.exp(stats[..., 0] - stats[..., 0].max(axis=2, keepdims=True))
    weights *= stats[..., 1] > 0
    denominator = (weights * stats[..., 1]).sum(axis=2)
    summed = (weights[..., None] * values["partial"]).sum(axis=2)
    attention = np.divide(
        summed,
        denominator[..., None],
        out=np.zeros_like(summed),
        where=denominator[..., None] > 0,
    )
    gate = _bf16(values["projection"]).reshape(rows, 16, 512)[..., 256:]
    out = _bf16(attention.astype("float32")).reshape(rows, 16, 256) / (
        1 + np.exp(-gate)
    )
    return ValidationCase(values, {**values, "out": _bf16(out.reshape(rows, 4096))})


def gather_position_validation(kind, p, signature):
    values = sample_arguments(signature)
    values["mapping"][:] = np.arange(p["r"]) % p["r"]
    out = np.zeros(p["r"], dtype="int32")
    for row in range(p["r"]):
        request = values["mapping"][row]
        out[row] = values["positions"][request] if request >= 0 else 0
    return ValidationCase(values, {**values, "out": out}, rtol=0, atol=0)


VALIDATIONS = {
    "group_rms": group_rms_validation,
    "hyper_mix": hyper_mix_validation,
    "hyper_update": hyper_update_validation,
    "hyper_project_mix": hyper_project_mix_validation,
    "hyper_update_norm": hyper_update_norm_validation,
    "ngram_context": ngram_context_validation,
    "ple_embed": ple_embed_validation,
    "ple_gate": ple_gate_validation,
    "ple_conv": ple_conv_validation,
    "qsa_qk": qsa_qk_validation,
    "qsa_compress": qsa_compress_validation,
    "qsa_tail": qsa_tail_validation,
    "qsa_select": qsa_select_validation,
    "qsa_score": qsa_score_validation,
    "qsa_select_scores": qsa_select_scores_validation,
    "qsa_attention": qsa_attention_validation,
    "qsa_partial": qsa_partial_validation,
    "qsa_merge": qsa_merge_validation,
    "gather_position": gather_position_validation,
}


def silu_scale_validation(kind, p, signature):
    values = sample_arguments(signature)
    offset = p.get("input_offset", 0)
    source = values["x"][:, offset : offset + p["width"]]
    value = _bf16(source).astype("float64") * p["scale"]
    out = value / (1 + np.exp(-value))
    return ValidationCase(values, {**values, "out": _bf16(out)})


VALIDATIONS["silu_scale"] = silu_scale_validation


def hyper_repeat_validation(kind, p, signature):
    values = sample_arguments(signature)
    out = np.tile(values["x"], (1, p["count"]))
    return ValidationCase(values, {**values, "out": out}, rtol=0, atol=0)


VALIDATIONS["hyper_repeat"] = hyper_repeat_validation


def qwen4_gdn_scan_validation(kind, p, signature):
    from akas.ops.gdn.validation import validation as gdn_validation

    return gdn_validation("gdn_scan", p, signature)


VALIDATIONS["qwen4_gdn_scan"] = qwen4_gdn_scan_validation


def qwen4_gdn_norm_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, heads, dim = p["r"], p["heads"], p["d"]
    x = _bf16(values["x"]).astype("float64")
    z = _bf16(values["z"]).astype("float64")
    weighted = _bf16(
        x
        / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + p["eps"])
        * values["w"].astype("float64")
    )
    out = weighted / (1 + np.exp(-z.reshape(rows, heads, dim)))
    return ValidationCase(
        values, {**values, "out": _bf16(out.reshape(rows, heads * dim))}
    )


VALIDATIONS["qwen4_gdn_norm"] = qwen4_gdn_norm_validation


def round_bf16_validation(kind, p, signature):
    values = sample_arguments(signature)
    return ValidationCase(values, {**values, "out": _bf16(values["x"])})


VALIDATIONS["round_bf16"] = round_bf16_validation


def qwen4_gdn_scan_int8_validation(kind, p, signature):
    from akas.ops.gdn.validation import int8_validation

    return int8_validation(kind, p, signature)


VALIDATIONS["qwen4_gdn_scan_int8"] = qwen4_gdn_scan_int8_validation
