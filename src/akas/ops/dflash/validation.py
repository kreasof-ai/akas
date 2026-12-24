"""Independent host references for DFlash2 draft-head primitives."""

import numpy as np

from akas.validation import ValidationCase, sample_arguments


def dynamic_conv_validation(kind, p, signature):
    values = sample_arguments(signature)
    hidden = values["hidden"].reshape(p["rows"], p["chunk"], p["width"])
    dynamic = values["dynamic"].reshape(p["rows"], p["chunk"], -1)
    base = values["base"].reshape(2, p["kernel"], p["width"])
    groups = p["width"] // p["group"]
    expected = np.zeros_like(hidden, dtype=np.float32)
    for row in range(p["rows"]):
        for position in range(p["chunk"]):
            for channel in range(p["width"]):
                total = 0.0
                group = channel // p["group"]
                for tap in range(min(p["kernel"], position + 1)):
                    coefficient = (
                        dynamic[
                            row,
                            position,
                            p["side"] * p["kernel"] * groups + tap * groups + group,
                        ]
                        + base[p["side"], tap, channel]
                    )
                    total += coefficient * hidden[row, position - tap, channel]
                expected[row, position, channel] = total
    return ValidationCase(values, {**values, "out": expected.reshape(-1)})


def topk_validation(kind, p, signature):
    values = sample_arguments(signature)
    logits = values["logits"].reshape(p["rows"], p["vocab"])
    k = p["k"]
    candidates = np.empty((p["rows"], k), dtype=np.int32)
    unary = np.empty((p["rows"], k), dtype=np.float32)
    mass = np.empty(p["rows"], dtype=np.float32)
    for row, values_row in enumerate(logits):
        order = np.argsort(-values_row, kind="stable")[:k]
        candidates[row] = order
        unary[row] = values_row[order]
        peak = np.max(values_row)
        full = np.exp(values_row.astype(np.float64) - peak).sum()
        top = np.exp(unary[row].astype(np.float64) - peak).sum()
        mass[row] = np.log(top) - np.log(full)
    return ValidationCase(
        values,
        {
            **values,
            "candidates": candidates.reshape(-1),
            "unary": unary.reshape(-1),
            "mass": mass,
        },
    )


def path_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk, k, rank = (p[n] for n in ("rows", "chunk", "k", "rank"))
    candidates = values["candidates"].reshape(rows, chunk, k)
    unary = values["unary"].reshape(rows, chunk, k)
    successor = values["successor"].reshape(rows, chunk, k, rank)
    predecessor = values["predecessor"].reshape(rows, chunk, k, rank)
    gate = values["gate"].reshape(rows, chunk, rank)
    anchor = values["anchor"].reshape(rows)
    anchor_predecessor = values["anchor_predecessor"].reshape(rows, rank)
    tokens = np.zeros((rows, chunk), dtype=np.int32)
    for row in range(rows):
        tokens[row, 0] = anchor[row]
        previous = anchor_predecessor[row]
        for position in range(1, chunk):
            scores = np.empty(k, dtype=np.float64)
            for candidate in range(k):
                scores[candidate] = (
                    np.sum(
                        successor[row, position, candidate].astype(np.float64)
                        * previous.astype(np.float64)
                        * gate[row, position].astype(np.float64)
                    )
                    + unary[row, position, candidate]
                )
            selected = int(np.argmax(scores))
            tokens[row, position] = candidates[row, position, selected]
            previous = predecessor[row, position, selected]
    return ValidationCase(values, {**values, "out": tokens.reshape(-1)})


def path_lattice_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk, k = (p[n] for n in ("rows", "chunk", "k"))
    lattice = values["lattice"].reshape(rows, chunk - 1, k, k)
    candidates = values["candidates"].reshape(rows, chunk, k)
    anchor = values["anchor"].reshape(rows)
    tokens = np.zeros((rows, chunk), dtype=np.int32)
    for row in range(rows):
        tokens[row, 0] = anchor[row]
        selected = 0
        for position in range(1, chunk):
            selected = int(np.argmax(lattice[row, position - 1, selected]))
            tokens[row, position] = candidates[row, position, selected]
    return ValidationCase(values, {**values, "out": tokens.reshape(-1)})


def lattice_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk, k, rank = (p[n] for n in ("rows", "chunk", "k", "rank"))
    unary = values["unary"].reshape(rows, chunk, k)
    successor = values["successor"].reshape(rows, chunk, k, rank)
    predecessor = values["predecessor"].reshape(rows, chunk, k, rank)
    gate = values["gate"].reshape(rows, chunk, rank)
    anchor_predecessor = values["anchor_predecessor"].reshape(rows, rank)
    mass = values["mass"].reshape(rows, chunk)
    lattice = np.full((rows, chunk - 1, k, k), -3.402823e38, dtype=np.float32)
    for row in range(rows):
        for position in range(1, chunk):
            for previous_index in range(k):
                if position == 1 and previous_index != 0:
                    continue
                previous = (
                    anchor_predecessor[row]
                    if position == 1
                    else predecessor[row, position - 1, previous_index]
                )
                scores = np.array(
                    [
                        unary[row, position, candidate]
                        + np.sum(
                            successor[row, position, candidate].astype(np.float64)
                            * previous.astype(np.float64)
                            * gate[row, position].astype(np.float64)
                        )
                        for candidate in range(k)
                    ]
                )
                peak = np.max(scores)
                norm = np.exp(scores - peak).sum()
                lattice[row, position - 1, previous_index] = (
                    scores - peak - np.log(norm) + mass[row, position]
                )
    return ValidationCase(values, {**values, "out": lattice.reshape(-1)})


def context_gather_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk, width = p["rows"], p["chunk"], p["width"]
    feature_width = 5 * width
    paths = np.full((rows, chunk), -1, dtype=np.int32)
    for row in range(rows):
        paths[row, : chunk - 1] = np.arange(1, chunk)
    values["paths"] = paths.reshape(-1)
    sources = [
        values[f"source{index}"].reshape(rows, chunk, width) for index in range(5)
    ]
    expected = np.zeros((rows, chunk, feature_width), dtype=np.float32)
    for row in range(rows):
        for slot in range(chunk):
            position = paths[row, slot]
            if position >= 0:
                for layer in range(5):
                    expected[row, slot, layer * width : (layer + 1) * width] = sources[
                        layer
                    ][row, position]
    return ValidationCase(values, {**values, "out": expected.reshape(-1)})


def tree_lattice_validation(kind, p, signature):
    import heapq

    values = sample_arguments(signature)
    rows, chunk, k = (p[n] for n in ("rows", "chunk", "k"))
    lattice = values["lattice"].reshape(rows, chunk - 1, k, k)
    candidates = values["candidates"].reshape(rows, chunk, k)
    anchor = values["anchor"].reshape(rows)
    tokens = np.zeros((rows, chunk), dtype=np.int32)
    parents = np.full((rows, chunk), -1, dtype=np.int32)
    scores = np.zeros((rows, chunk), dtype=np.float32)
    for row in range(rows):
        tokens[row, 0] = anchor[row]
        frontier = []
        for candidate in range(k):
            score = float(lattice[row, 0, 0, candidate])
            if np.isfinite(score):
                heapq.heappush(frontier, (-score, 1, candidate, 0))
        for node in range(1, chunk):
            if frontier:
                neg_score, position, candidate, parent = heapq.heappop(frontier)
                score = -neg_score
            else:
                position, candidate, parent, score = 1, 0, 0, -3.402823e38
            tokens[row, node] = candidates[row, position, candidate]
            parents[row, node] = parent
            scores[row, node] = score
            if position + 1 < chunk:
                for child in range(k):
                    child_score = score + float(
                        lattice[row, position, candidate, child]
                    )
                    if np.isfinite(child_score):
                        heapq.heappush(
                            frontier,
                            (-child_score, position + 1, child, node),
                        )
    packed = np.concatenate(
        (
            tokens.reshape(-1),
            parents.reshape(-1),
            scores.reshape(-1).view(np.int32),
        )
    )
    return ValidationCase(values, {**values, "packed": packed})


def conv_verify_tree_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk, length, channels = (
        p["r"],
        p["chunk"],
        p["length"],
        p["c"],
    )
    parent = np.empty((rows, chunk), dtype=np.int32)
    parent[:, 0] = -1
    for node in range(1, chunk):
        parent[:, node] = (node - 1) // 2
    values["parent"] = parent.reshape(-1)
    x = values["x"].reshape(rows, chunk, 3, channels)
    w = values["w"].reshape(channels, length)
    state = values["state"]
    parent = values["parent"].reshape(rows, chunk)
    journal = np.zeros((rows, chunk, length - 1, channels), dtype=np.float32)
    out = np.zeros((rows, chunk, channels), dtype=np.float32)
    for row in range(rows):
        for token in range(chunk):
            ancestor = int(parent[row, token])
            history = (
                state[row].copy() if ancestor < 0 else journal[row, ancestor].copy()
            )
            current = x[row, token, 0] * x[row, token, 2]
            acc = current * w[:, length - 1]
            for tap in range(length - 1):
                acc += history[tap] * w[:, tap]
            out[row, token] = x[row, token, 1] * acc
            history[:-1] = history[1:]
            history[-1] = current
            journal[row, token] = history
    return ValidationCase(
        values,
        {
            **values,
            "journal": journal.reshape(-1),
            "out": out.reshape(-1),
        },
    )


def conv_commit_tree_validation(kind, p, signature):
    values = sample_arguments(signature)
    values["accepted"] = np.full((p["r"],), p["chunk"] - 1, dtype=np.int32)
    state = values["state"].copy()
    journal = values["journal"].reshape(p["r"], p["chunk"], p["length"] - 1, p["c"])
    for row, accepted in enumerate(values["accepted"]):
        state[row] = journal[row, accepted]
    return ValidationCase(values, {**values, "state": state})


def tree_positions_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk = p["rows"], p["chunk"]
    parent = np.empty((rows, chunk), dtype=np.int32)
    parent[:, 0] = -1
    for node in range(1, chunk):
        parent[:, node] = (node - 1) // 2
    values["parent"] = parent.reshape(-1)
    values["positions"] = np.full((rows,), 7, dtype=np.int32)
    out = np.empty((rows, chunk), dtype=np.int32)
    for row in range(rows):
        for node in range(chunk):
            depth = 0
            cursor = node
            while cursor > 0:
                depth += 1
                cursor = int(parent[row, cursor])
            out[row, node] = 7 + depth
    return ValidationCase(values, {**values, "out": out.reshape(-1)})


def tree_attention_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk = p["rows"], p["chunk"]
    base = p["capacity"] - chunk + 1
    positions = np.tile(np.arange(chunk, dtype=np.int32) + base, rows)
    parent = np.empty((rows, chunk), dtype=np.int32)
    parent[:, 0] = -1
    for node in range(1, chunk):
        parent[:, node] = (node - 1) // 2
    depths = np.zeros((rows, chunk), dtype=np.int32)
    for row in range(rows):
        for node in range(chunk):
            depth = 0
            cursor = node
            while cursor > 0:
                depth += 1
                cursor = int(parent[row, cursor])
            depths[row, node] = depth
    depth_positions = base + depths
    values["positions"] = positions
    values["depth_positions"] = depth_positions.reshape(-1)
    values["parent"] = parent.reshape(-1)
    heads, kv_heads, d = (p["h"], p["kh"], p["d"])
    capacity, window = p["capacity"], p["window"]
    group = heads // kv_heads
    q = values["q"].reshape(rows * chunk, heads * d)
    kc = values["kc"]
    vc = values["vc"]
    out = np.zeros((rows * chunk, heads * d), dtype=np.float32)
    row_begin = max(0, base - window + 1) if window else 0
    row_end = base + chunk - 1
    for row_flat in range(rows * chunk):
        row = row_flat // chunk
        token_index = row_flat % chunk
        query_depth = int(depth_positions[row, token_index])
        for head in range(heads):
            kv_head = head // group
            scores = []
            keys = []
            for key_position in range(row_begin, row_end + 1):
                if key_position < base:
                    key_depth = key_position
                else:
                    node = key_position - base
                    key_depth = int(depth_positions[row, node])
                    ancestor = token_index
                    matches = False
                    for _ in range(chunk):
                        if ancestor == node:
                            matches = True
                        ancestor = int(parent[row, ancestor]) if ancestor >= 0 else -1
                    if not matches:
                        continue
                if window and key_depth <= query_depth - window:
                    continue
                keys.append(key_position)
                scores.append(
                    np.dot(
                        q[row_flat, head * d : (head + 1) * d].astype(np.float64),
                        kc[row, kv_head, key_position % capacity].astype(np.float64),
                    )
                    * d**-0.5
                )
            if not keys:
                continue
            scores = np.asarray(scores)
            peak = np.max(scores)
            weights = np.exp(scores - peak)
            weights /= weights.sum()
            value = np.zeros(d, dtype=np.float64)
            for weight, key_position in zip(weights, keys):
                value += weight * vc[row, kv_head, key_position % capacity]
            out[row_flat, head * d : (head + 1) * d] = value
    return ValidationCase(values, {**values, "out": out.reshape(-1)})


def cache_commit_tree_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, chunk = p["rows"], p["chunk"]
    parent = np.empty((rows, chunk), dtype=np.int32)
    parent[:, 0] = -1
    for node in range(1, chunk):
        parent[:, node] = (node - 1) // 2
    values["positions"] = np.tile(np.arange(chunk, dtype=np.int32) + 7, rows)
    values["parent"] = parent.reshape(-1)
    values["accepted"] = np.full((rows,), chunk - 1, dtype=np.int32)
    kc = values["kc"].copy()
    vc = values["vc"].copy()
    rows, chunk = p["rows"], p["chunk"]
    parent = values["parent"].reshape(rows, chunk)
    positions = values["positions"]
    for row, accepted in enumerate(values["accepted"]):
        path = []
        node = int(accepted)
        while node >= 0:
            path.append(node)
            node = int(parent[row, node])
        path = path[::-1]
        base = int(positions[row * chunk])
        for depth, source in enumerate(path):
            if source != depth:
                kc[row, :, (base + depth) % p["capacity"]] = kc[
                    row, :, (base + source) % p["capacity"]
                ]
                vc[row, :, (base + depth) % p["capacity"]] = vc[
                    row, :, (base + source) % p["capacity"]
                ]
    return ValidationCase(values, {**values, "kc": kc, "vc": vc})


def vocab_map_validation(kind, p, signature):
    values = sample_arguments(signature)
    rows, vocab = p["rows"], p["vocab"]
    ids = (np.arange(vocab, dtype=np.int32) * 3 + 1).astype(np.int32)
    indices = (np.arange(rows, dtype=np.int32) % vocab).astype(np.int32)
    values["ids"] = ids
    values["indices"] = indices
    return ValidationCase(values, {**values, "out": ids[indices]})


VALIDATIONS = {
    "dflash_dynamic_conv": dynamic_conv_validation,
    "dflash_topk": topk_validation,
    "dflash_path": path_validation,
    "dflash_path_lattice": path_lattice_validation,
    "dflash_lattice": lattice_validation,
    "dflash_tree_lattice": tree_lattice_validation,
    "dflash_vocab_map": vocab_map_validation,
    "dflash_context_gather": context_gather_validation,
    "dflash_conv_verify_tree": conv_verify_tree_validation,
    "dflash_conv_commit_tree": conv_commit_tree_validation,
    "dflash_tree_attention": tree_attention_validation,
    "dflash_tree_positions": tree_positions_validation,
    "dflash_cache_commit_tree": cache_commit_tree_validation,
}
