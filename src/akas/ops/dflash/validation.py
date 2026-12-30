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
    return ValidationCase(
        values, {**values, "out": expected.reshape(values["out"].shape)}
    )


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
                    # Each edge extends the stored FP32 parent, including its
                    # previous rounding. The packed score is compared bitwise.
                    child_score = (
                        scores[row, node] + lattice[row, position, candidate, child]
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
            "journal": journal.reshape(values["journal"].shape),
            "out": out.reshape(values["out"].shape),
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
    # Exercise wraparound only on circular caches. A full cache must retain
    # position zero through the final legal write.
    base = p["capacity"] - chunk + int(bool(p["window"]))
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
    prefix = np.arange(row_begin, base, dtype=np.int32)
    for row_flat in range(rows * chunk):
        row = row_flat // chunk
        token_index = row_flat % chunk
        query_depth = int(depth_positions[row, token_index])
        path = []
        node = token_index
        while node >= 0:
            if not window or depth_positions[row, node] > query_depth - window:
                path.append(base + node)
            node = int(parent[row, node])
        live = prefix[prefix > query_depth - window] if window else prefix
        keys = np.concatenate((live, path[::-1])) % capacity
        for kv_head in range(kv_heads):
            channels = slice(kv_head * group * d, (kv_head + 1) * group * d)
            queries = q[row_flat, channels].reshape(group, d).astype(np.float64)
            scores = queries @ kc[row, kv_head, keys].astype(np.float64).T * d**-0.5
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            value = weights @ vc[row, kv_head, keys].astype(np.float64)
            out[row_flat, channels] = value.reshape(-1)
    return ValidationCase(values, {**values, "out": out.reshape(values["out"].shape)})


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


def _entropy_uniform(seed, position, token):
    x = (
        (int(seed) & 0xFFFFFFFF)
        ^ ((int(position) * 0x9E3779B9) & 0xFFFFFFFF)
        ^ ((int(token) * 0x85EBCA6B) & 0xFFFFFFFF)
    )
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return ((x & 0xFFFFFF) + 1) / 16777217.0


def ze_lattice_validation(kind, p, signature):
    rows, chunk, k = p["rows"], p["chunk"], p["k"]
    beta = p.get("beta", 0.25)
    seed = p.get("seed", 0)
    rng = np.random.default_rng(19)
    lattice = rng.normal(-2.0, 1.0, (rows * (chunk - 1) * k * k,)).astype(np.float32)
    mass = rng.normal(-1.0, 0.2, (rows * chunk,)).astype(np.float32)
    candidates = rng.integers(0, 1000, (rows * chunk * k,), dtype=np.int32)
    positions = np.arange(rows, dtype=np.int32)
    values = dict(
        lattice=lattice, mass=mass, candidates=candidates, positions=positions
    )
    expected = np.empty_like(lattice)
    for row in range(rows):
        for position in range(1, chunk):
            for previous in range(k):
                scores = np.empty(k, dtype=np.float32)
                for candidate in range(k):
                    index = (
                        (row * (chunk - 1) + position - 1) * k + previous
                    ) * k + candidate
                    raw = lattice[index]
                    if raw < -1.0e30:
                        scores[candidate] = -3.402823e38
                        continue
                    q = np.exp(raw - mass[row * chunk + position])
                    if q > 0:
                        token = candidates[(row * chunk + position) * k + candidate]
                        u = _entropy_uniform(seed, positions[row] + position - 1, token)
                        scores[candidate] = beta * np.log(u) / q
                    else:
                        scores[candidate] = -3.402823e38
                peak = np.max(scores)
                norm = (
                    np.sum(np.exp(scores[scores > -1.0e30] - peak))
                    if np.any(scores > -1.0e30)
                    else 0.0
                )
                for candidate in range(k):
                    index = (
                        (row * (chunk - 1) + position - 1) * k + previous
                    ) * k + candidate
                    expected[index] = (
                        scores[candidate] - peak - np.log(norm)
                        if norm > 0
                        else -3.402823e38
                    )
    return ValidationCase(
        {**values, "out": np.zeros_like(lattice)},
        {**values, "out": expected},
    )


def certificate_validation(kind, p, signature):
    rows, chunk, vocab = p["rows"], p["chunk"], p["vocab"]
    mode = p.get("mode", "mze")
    seed = p.get("seed", 0)
    eos = p.get("eos", 124900)
    top_k = p.get("top_k", 64)
    top_p = p.get("top_p", 0.95)
    rng = np.random.default_rng(23)
    logits = rng.normal(0.0, 2.0, (rows, chunk, vocab)).astype(np.float32)
    tokens = rng.integers(0, vocab, (rows, chunk), dtype=np.int32)
    parents = np.full((rows, chunk), -1, dtype=np.int32)
    for row in range(rows):
        for node in range(1, chunk):
            parents[row, node] = rng.integers(0, node)
    positions = np.tile(np.arange(chunk, dtype=np.int32), (rows, 1)) + 7
    limits = np.full((rows,), chunk, dtype=np.int32)
    top_ids = np.empty((rows, chunk, top_k), dtype=np.int32)
    top_values = np.empty((rows, chunk, top_k), dtype=np.float32)
    for row in range(rows):
        for node in range(chunk):
            order = np.lexsort((np.arange(vocab), -logits[row, node]))[:top_k]
            top_ids[row, node] = order
            top_values[row, node] = logits[row, node, order]
    values = dict(
        logits=logits.reshape(-1),
        tokens=tokens.reshape(-1),
        parents=parents.reshape(-1),
        depth_positions=positions.reshape(-1),
        limits=limits,
        top_ids=top_ids.reshape(-1),
        top_values=top_values.reshape(-1),
        accepted=np.zeros((rows,), dtype=np.int32),
        count=np.zeros((rows,), dtype=np.int32),
        emitted=np.zeros((rows * chunk,), dtype=np.int32),
    )
    accepted = np.zeros((rows,), dtype=np.int32)
    count = np.zeros((rows,), dtype=np.int32)
    emitted = np.zeros((rows, chunk), dtype=np.int32)
    for row in range(rows):
        z_id = np.empty((chunk,), dtype=np.int32)
        z_logit = np.empty((chunk,), dtype=np.float32)
        kept_tokens = []
        for node in range(chunk):
            values_row = top_values[row, node]
            peak = values_row[0]
            norm = np.float32(0.0)
            for rank in range(top_k):
                norm = np.float32(norm + np.exp(values_row[rank] - peak))
            kept = top_k
            cumulative = np.float32(0.0)
            for rank in range(top_k):
                cumulative = np.float32(cumulative + np.exp(values_row[rank] - peak))
                if cumulative >= np.float32(top_p) * norm:
                    kept = rank + 1
                    break
            ids = top_ids[row, node, :kept]
            kept_tokens.append(set(int(token) for token in ids))
            best_score = -np.inf
            best_id = 0
            best_raw = 0.0
            for rank, index in enumerate(ids):
                u = _entropy_uniform(seed, positions[row, node], index)
                score = float(values_row[rank]) - np.log(-np.log(u))
                if score > best_score or (score == best_score and index < best_id):
                    best_score = score
                    best_id = int(index)
                    best_raw = values_row[rank]
            z_id[node] = best_id
            z_logit[node] = best_raw
        if mode == "mze":
            depth = np.zeros((chunk,), dtype=np.int32)
            reachable = np.zeros((chunk,), dtype=np.int32)
            reachable[0] = 1
            selected = 0
            best_depth = 0
            for node in range(1, chunk):
                parent = parents[row, node]
                if parent >= 0 and reachable[parent]:
                    if tokens[row, parent] != eos:
                        token = tokens[row, node]
                        if token in kept_tokens[parent]:
                            if logits[row, parent, token] >= z_logit[parent]:
                                reachable[node] = 1
                                depth[node] = depth[parent] + 1
                                if depth[node] > best_depth:
                                    best_depth = depth[node]
                                    selected = node
            path_nodes = []
            cursor = selected
            while cursor > 0:
                path_nodes.append(cursor)
                cursor = parents[row, cursor]
            path_nodes.reverse()
            path_tokens = [tokens[row, node] for node in path_nodes]
            length = len(path_tokens)
            has_bonus = True
            for step, token in enumerate(path_tokens):
                if token == eos:
                    length = step + 1
                    has_bonus = False
                    break
            total = min(length + int(has_bonus), limits[row])
            if total == 0:
                accepted[row] = 0
            elif has_bonus and total == length + 1:
                accepted[row] = selected
            elif total == 1:
                accepted[row] = 0
            else:
                accepted[row] = path_nodes[total - 2]
            count[row] = total
            for step in range(total):
                emitted[row, step] = (
                    path_tokens[step] if step < length else z_id[selected]
                )
        else:
            cursor = 0
            path_nodes = []
            path_tokens = []
            while len(path_tokens) < chunk - 1:
                z = z_id[cursor]
                child = -1
                for other in range(1, chunk):
                    if parents[row, other] == cursor and tokens[row, other] == z:
                        child = other
                if child < 0:
                    break
                path_nodes.append(child)
                path_tokens.append(tokens[row, child])
                cursor = child
                if tokens[row, child] == eos:
                    break
            length = len(path_tokens)
            has_bonus = True
            for step, token in enumerate(path_tokens):
                if token == eos:
                    length = step + 1
                    has_bonus = False
                    break
            total = min(length + int(has_bonus), limits[row])
            if total == 0:
                accepted[row] = 0
            elif has_bonus and total == length + 1:
                accepted[row] = cursor
            elif total == 1:
                accepted[row] = 0
            else:
                accepted[row] = path_nodes[total - 2]
            count[row] = total
            for step in range(total):
                emitted[row, step] = (
                    path_tokens[step] if step < length else z_id[cursor]
                )
    return ValidationCase(
        values,
        {
            **values,
            "accepted": accepted,
            "count": count,
            "emitted": emitted.reshape(-1),
        },
    )


def sampler_validation(kind, p, signature):
    rows, chunk, vocab = p["rows"], p["chunk"], p["vocab"]
    window = p["window"]
    temperature = p["temperature"]
    penalty = p["penalty"]
    tree = p.get("tree", True)
    values = sample_arguments(signature)
    logits = values["logits"].reshape(rows * chunk, vocab)
    tokens = values["tokens"].reshape(rows * chunk)
    parents = values["parents"].reshape(rows * chunk)
    for row in range(rows):
        for node in range(1, chunk):
            parents[row * chunk + node] = (node - 1) // 2
    history = values["history"].reshape(rows, window)
    adjusted = np.zeros_like(logits)
    for node in range(rows * chunk):
        row = node // chunk
        seen = set(int(value) for value in history[row])
        if tree:
            cursor = node - row * chunk
            while cursor > 0:
                seen.add(int(tokens[row * chunk + cursor]))
                cursor = int(parents[row * chunk + cursor])
        row_values = np.array(logits[node], dtype=np.float32, copy=True)
        for column in seen:
            if 0 <= column < vocab:
                value = float(row_values[column])
                row_values[column] = value / penalty if value > 0 else value * penalty
        if temperature > 0:
            row_values /= temperature
        adjusted[node] = row_values
    return ValidationCase(values, {**values, "adjusted": adjusted.reshape(-1)})


def sample_path_validation(kind, p, signature):
    v = sample_arguments(signature)
    rows, chunk, k = (p[n] for n in ("rows", "chunk", "k"))
    v["lattice"][:] = -np.abs(v["lattice"])
    lattice = v["lattice"].reshape(rows, chunk - 1, k, k)
    candidates = v["candidates"].reshape(rows, chunk, k)
    out = np.empty((rows, chunk), dtype=np.int32)
    for row in range(rows):
        history = v["history"][row].tolist()
        out[row, 0] = v["anchor"][row]
        selected = 0
        for pos in range(1, chunk):
            ids = candidates[row, pos]
            scores = lattice[row, pos - 1, selected].astype(float)
            raw = v["unary"].reshape(rows, chunk, k)[row, pos].astype(float)
            adjusted = np.where(raw > 0, raw / p["penalty"], raw * p["penalty"])
            scores += np.where(np.isin(ids, history), adjusted - raw, 0)
            noise = [
                _entropy_uniform(p["seed"], int(v["positions"][row]) + pos - 1, token)
                for token in ids
            ]
            selected = int(
                np.argmax(scores / p["temperature"] - np.log(-np.log(noise)))
            )
            out[row, pos] = ids[selected]
            history = history[1:] + [int(ids[selected])]
    return ValidationCase(v, {**v, "out": out.reshape(-1)})


def gumbel_validation(kind, p, signature):
    rows, k = p["rows"], p["k"]
    seed = p["seed"]
    temperature = p["temperature"]
    values = sample_arguments(signature)
    ids = values["ids"].reshape(rows, k)
    logits = values["values"].reshape(rows, k)
    positions = values["positions"].reshape(rows)
    sampled = np.zeros((rows,), dtype=np.int32)
    for row in range(rows):
        if temperature <= 0:
            sampled[row] = ids[row, 0]
            continue
        best_score = -np.inf
        chosen = int(ids[row, 0])
        for rank in range(k):
            uniform = _entropy_uniform(seed, positions[row], ids[row, rank])
            score = logits[row, rank] - np.log(-np.log(uniform))
            if score > best_score:
                best_score = score
                chosen = int(ids[row, rank])
        sampled[row] = chosen
    return ValidationCase(values, {**values, "sampled": sampled})


def gumbel_stateful_validation(kind, p, signature):
    rows, k = p["rows"], p["k"]
    seed = p["seed"]
    temperature = p["temperature"]
    window = p["window"]
    values = sample_arguments(signature)
    ids = values["ids"].reshape(rows, k)
    logits = values["values"].reshape(rows, k)
    positions = values["positions"].reshape(rows)
    history = values["history"].reshape(rows, window).copy()
    sampled = np.zeros((rows,), dtype=np.int32)
    for row in range(rows):
        if temperature <= 0:
            sampled[row] = ids[row, 0]
        else:
            best_score = -np.inf
            chosen = int(ids[row, 0])
            for rank in range(k):
                uniform = _entropy_uniform(seed, positions[row], ids[row, rank])
                score = logits[row, rank] - np.log(-np.log(uniform))
                if score > best_score:
                    best_score = score
                    chosen = int(ids[row, rank])
            sampled[row] = chosen
        history[row, :-1] = history[row, 1:]
        history[row, -1] = sampled[row]
    return ValidationCase(
        values,
        {
            **values,
            "sampled": sampled,
            "history": history.reshape(values["history"].shape),
        },
    )


VALIDATIONS = {
    "dflash_dynamic_conv": dynamic_conv_validation,
    "dflash_topk": topk_validation,
    "dflash_path": path_validation,
    "dflash_path_lattice": path_lattice_validation,
    "dflash_lattice": lattice_validation,
    "dflash_tree_lattice": tree_lattice_validation,
    "dflash_ze_lattice": ze_lattice_validation,
    "dflash_certificate": certificate_validation,
    "dflash_sampler": sampler_validation,
    "dflash_gumbel": gumbel_validation,
    "dflash_sample_path": sample_path_validation,
    "dflash_gumbel_stateful": gumbel_stateful_validation,
    "dflash_vocab_map": vocab_map_validation,
    "dflash_context_gather": context_gather_validation,
    "dflash_conv_verify_tree": conv_verify_tree_validation,
    "dflash_conv_commit_tree": conv_commit_tree_validation,
    "dflash_tree_attention": tree_attention_validation,
    "dflash_tree_positions": tree_positions_validation,
    "dflash_cache_commit_tree": cache_commit_tree_validation,
}
