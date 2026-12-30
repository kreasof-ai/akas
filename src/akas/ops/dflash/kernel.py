"""Portable TileLang kernels for the DFlash2 draft head."""


def _dynamic_conv(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]
    width, kernel_size = p["width"], p["kernel"]
    group_size, side = p["group"], p["side"]
    groups = width // group_size
    projected = 2 * kernel_size * groups
    count = rows * chunk

    @kernel
    def compute(
        hidden: Tensor((count, width), "float32"),
        dynamic: Tensor((count, projected), "float32"),
        base: Tensor((2, kernel_size, width), "float32"),
    ) -> Tensor((count, width), "float32"):
        out = output((count, width), "float32")
        with T.Kernel(T.ceildiv(count * width, 256), threads=256) as block:
            index = block * 256 + T.get_thread_binding()
            if index < count * width:
                token = index // width
                channel = index - token * width
                position = token % chunk
                group = channel // group_size
                total = T.alloc_var("float32")
                total = 0.0
                for tap in T.unroll(kernel_size):
                    if position >= tap:
                        coefficient = (
                            dynamic[
                                token,
                                side * kernel_size * groups + tap * groups + group,
                            ]
                            + base[side, tap, channel]
                        )
                        total += coefficient * hidden[token - tap, channel]
                out[token, channel] = total
        return out

    return compute


def _topk_shortlist(spec, schedule):
    """Top-k using a short per-lane sorted list and exact refill fallback."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, vocab, k = p["rows"], p["vocab"], p["k"]
    threads = int(p.get("topk_threads", 512))
    shortlist = int(p.get("topk_shortlist", 4))
    if threads not in (32, 64, 128, 256, 512):
        raise ValueError("DFlash2 top-k requires 32–512 power-of-two threads")
    if not 1 <= shortlist <= k:
        raise ValueError("DFlash2 top-k shortlist must not exceed k")
    stages = threads.bit_length() - 1

    @kernel
    def compute(
        logits: Tensor((rows * vocab,), "float32"),
    ) -> tuple[
        Tensor((rows * k,), "int32"),
        Tensor((rows * k,), "float32"),
        Tensor((rows,), "float32"),
    ]:
        candidates = output((rows * k,), "int32")
        unary = output((rows * k,), "float32")
        mass = output((rows,), "float32")
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            local_scores = T.alloc_local((shortlist,), "float32")
            local_ids = T.alloc_local((shortlist,), "int32")
            scores = T.alloc_shared((threads,), "float32")
            ids = T.alloc_shared((threads,), "int32")
            winners = T.alloc_shared((k,), "int32")
            winner = T.alloc_shared((1,), "int32")
            full_max = T.alloc_shared((1,), "float32")
            for slot in T.unroll(shortlist):
                local_scores[slot] = -3.402823e38
                local_ids[slot] = vocab
            for tile in T.serial(T.ceildiv(vocab, threads)):
                index = tile * threads + lane
                if index < vocab:
                    value = logits[row * vocab + index]
                    if value > local_scores[shortlist - 1] or (
                        value == local_scores[shortlist - 1]
                        and index < local_ids[shortlist - 1]
                    ):
                        position = T.alloc_var("int32")
                        position = shortlist - 1
                        active = T.alloc_var("int32")
                        active = 1
                        while (position > 0) and (active != 0):
                            previous_position = position - 1
                            previous_score = local_scores[previous_position]
                            previous_id = local_ids[previous_position]
                            if value > previous_score or (
                                value == previous_score and index < previous_id
                            ):
                                local_scores[position] = previous_score
                                local_ids[position] = previous_id
                                position -= 1
                            else:
                                active = 0
                        local_scores[position] = value
                        local_ids[position] = index
            head = T.alloc_var("int32")
            head = 0
            for rank in T.serial(k):
                if head < shortlist:
                    scores[lane] = local_scores[head]
                    ids[lane] = local_ids[head]
                else:
                    scores[lane] = -3.402823e38
                    ids[lane] = vocab
                T.sync_threads()
                for stage in T.unroll(stages):
                    step = (threads // 2) >> stage
                    if lane < step:
                        if scores[lane + step] > scores[lane] or (
                            scores[lane + step] == scores[lane]
                            and ids[lane + step] < ids[lane]
                        ):
                            scores[lane] = scores[lane + step]
                            ids[lane] = ids[lane + step]
                    T.sync_threads()
                if lane == 0:
                    candidates[row * k + rank] = ids[0]
                    unary[row * k + rank] = scores[0]
                    winners[rank] = ids[0]
                    winner[0] = ids[0]
                    if rank == 0:
                        full_max[0] = scores[0]
                T.sync_threads()
                selected = T.alloc_var("int32")
                selected = 0
                if head < shortlist:
                    if local_ids[head] == winner[0]:
                        selected = 1
                if selected != 0:
                    head += 1
                T.sync_threads()
                if selected != 0:
                    if head == shortlist:
                        for slot in T.unroll(shortlist):
                            local_scores[slot] = -3.402823e38
                            local_ids[slot] = vocab
                        for tile in T.serial(T.ceildiv(vocab, threads)):
                            index = tile * threads + lane
                            if index < vocab:
                                excluded = T.alloc_var("int32")
                                excluded = 0
                                for prior in T.unroll(k):
                                    if prior <= rank and index == winners[prior]:
                                        excluded = 1
                                if excluded == 0:
                                    value = logits[row * vocab + index]
                                    if value > local_scores[shortlist - 1] or (
                                        value == local_scores[shortlist - 1]
                                        and index < local_ids[shortlist - 1]
                                    ):
                                        position = T.alloc_var("int32")
                                        position = shortlist - 1
                                        active = T.alloc_var("int32")
                                        active = 1
                                        while (position > 0) and (active != 0):
                                            previous_position = position - 1
                                            previous_score = local_scores[
                                                previous_position
                                            ]
                                            previous_id = local_ids[previous_position]
                                            if value > previous_score or (
                                                value == previous_score
                                                and index < previous_id
                                            ):
                                                local_scores[position] = previous_score
                                                local_ids[position] = previous_id
                                                position -= 1
                                            else:
                                                active = 0
                                        local_scores[position] = value
                                        local_ids[position] = index
                        head = 0
                T.sync_threads()
            partial = T.alloc_local((1,), "float32")
            partial[0] = 0.0
            for tile in T.serial(T.ceildiv(vocab, threads)):
                index = tile * threads + lane
                if index < vocab:
                    partial[0] += T.exp(logits[row * vocab + index] - full_max[0])
            scores[lane] = partial[0]
            T.sync_threads()
            for stage in T.unroll(stages):
                step = (threads // 2) >> stage
                if lane < step:
                    scores[lane] += scores[lane + step]
                T.sync_threads()
            if lane == 0:
                top = T.alloc_var("float32")
                top = 0.0
                for rank in T.serial(k):
                    top += T.exp(unary[row * k + rank] - full_max[0])
                mass[row] = T.log(top) - T.log(scores[0])
        return candidates, unary, mass

    return compute


def _topk(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    if p.get("topk_algorithm") == "shortlist":
        return _topk_shortlist(spec, schedule)
    rows, vocab, k = p["rows"], p["vocab"], p["k"]
    threads = int(p.get("topk_threads", 512))
    if threads not in (32, 64, 128, 256, 512):
        raise ValueError("DFlash2 top-k requires 32–512 power-of-two threads")
    stages = threads.bit_length() - 1
    if not 1 <= k <= vocab:
        raise ValueError("DFlash2 top-k requires 1 <= k <= vocabulary size")

    @kernel
    def compute(
        logits: Tensor((rows * vocab,), "float32"),
    ) -> tuple[
        Tensor((rows * k,), "int32"),
        Tensor((rows * k,), "float32"),
        Tensor((rows,), "float32"),
    ]:
        candidates = output((rows * k,), "int32")
        unary = output((rows * k,), "float32")
        mass = output((rows,), "float32")
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            local_scores = T.alloc_local((k,), "float32")
            local_ids = T.alloc_local((k,), "int32")
            scores = T.alloc_shared((threads,), "float32")
            ids = T.alloc_shared((threads,), "int32")
            winner = T.alloc_shared((1,), "int32")
            full_max = T.alloc_shared((1,), "float32")
            for slot in T.unroll(k):
                local_scores[slot] = -3.402823e38
                local_ids[slot] = vocab
            for tile in T.serial(T.ceildiv(vocab, threads)):
                index = tile * threads + lane
                if index < vocab:
                    value = logits[row * vocab + index]
                    worst = local_scores[k - 1]
                    worst_id = local_ids[k - 1]
                    if value > worst or (value == worst and index < worst_id):
                        position = T.alloc_var("int32")
                        position = k - 1
                        active = T.alloc_var("int32")
                        active = 1
                        while (position > 0) and (active != 0):
                            previous_position = position - 1
                            previous_score = local_scores[previous_position]
                            previous_id = local_ids[previous_position]
                            if value > previous_score or (
                                value == previous_score and index < previous_id
                            ):
                                local_scores[position] = previous_score
                                local_ids[position] = previous_id
                                position -= 1
                            else:
                                active = 0
                        local_scores[position] = value
                        local_ids[position] = index
            head = T.alloc_var("int32")
            head = 0
            for rank in T.serial(k):
                if head < k:
                    scores[lane] = local_scores[head]
                    ids[lane] = local_ids[head]
                else:
                    scores[lane] = -3.402823e38
                    ids[lane] = vocab
                T.sync_threads()
                for stage in T.unroll(stages):
                    step = (threads // 2) >> stage
                    if lane < step:
                        if scores[lane + step] > scores[lane] or (
                            scores[lane + step] == scores[lane]
                            and ids[lane + step] < ids[lane]
                        ):
                            scores[lane] = scores[lane + step]
                            ids[lane] = ids[lane + step]
                    T.sync_threads()
                if lane == 0:
                    candidates[row * k + rank] = ids[0]
                    unary[row * k + rank] = scores[0]
                    winner[0] = ids[0]
                    if rank == 0:
                        full_max[0] = scores[0]
                T.sync_threads()
                if head < k and local_ids[head] == winner[0]:
                    head += 1
                T.sync_threads()
            partial = T.alloc_local((1,), "float32")
            partial[0] = 0.0
            for tile in T.serial(T.ceildiv(vocab, threads)):
                index = tile * threads + lane
                if index < vocab:
                    partial[0] += T.exp(logits[row * vocab + index] - full_max[0])
            scores[lane] = partial[0]
            T.sync_threads()
            for stage in T.unroll(stages):
                step = (threads // 2) >> stage
                if lane < step:
                    scores[lane] += scores[lane + step]
                T.sync_threads()
            if lane == 0:
                top = T.alloc_var("float32")
                top = 0.0
                for rank in T.serial(k):
                    top += T.exp(unary[row * k + rank] - full_max[0])
                mass[row] = T.log(top) - T.log(scores[0])
        return candidates, unary, mass

    return compute


def _path(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]
    k, rank = p["k"], p["rank"]
    if k > 256:
        raise ValueError("DFlash2 selector requires at most 256 candidates")

    @kernel
    def compute(
        candidates: Tensor((rows * chunk * k,), "int32"),
        unary: Tensor((rows * chunk * k,), "float32"),
        successor: Tensor((rows * chunk * k * rank,), "float32"),
        predecessor: Tensor((rows * chunk * k * rank,), "float32"),
        gate: Tensor((rows * chunk * rank,), "float32"),
        anchor: Tensor((rows,), "int32"),
        anchor_predecessor: Tensor((rows * rank,), "float32"),
    ) -> Tensor((rows * chunk,), "int32"):
        out = output((rows * chunk,), "int32")
        with T.Kernel(rows, threads=k) as row:
            candidate = T.get_thread_binding()
            scores = T.alloc_shared((k,), "float32")
            selected = T.alloc_shared((1,), "int32")
            if candidate == 0:
                out[row * chunk] = anchor[row]
                selected[0] = 0
            T.sync_threads()
            for position in T.serial(1, chunk):
                previous_index = selected[0]
                total = T.alloc_var("float32")
                total = 0.0
                for channel in T.serial(rank):
                    previous = (
                        anchor_predecessor[row * rank + channel]
                        if position == 1
                        else predecessor[
                            ((row * chunk + position - 1) * k + previous_index) * rank
                            + channel
                        ]
                    )
                    total += (
                        successor[
                            ((row * chunk + position) * k + candidate) * rank + channel
                        ]
                        * previous
                        * gate[(row * chunk + position) * rank + channel]
                    )
                scores[candidate] = (
                    total + unary[(row * chunk + position) * k + candidate]
                )
                T.sync_threads()
                if candidate == 0:
                    best = T.alloc_var("int32")
                    best = 0
                    for other in T.serial(1, k):
                        if scores[other] > scores[best]:
                            best = other
                    selected[0] = best
                    out[row * chunk + position] = candidates[
                        (row * chunk + position) * k + best
                    ]
                T.sync_threads()
        return out

    return compute


def _vocab_map(spec, schedule):
    """Map compact draft-vocabulary indices back to target token ids."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    rows = int(spec.parameters["rows"])
    vocab = int(spec.parameters["vocab"])

    @kernel
    def compute(
        indices: Tensor((rows,), "int32"),
        ids: Tensor((vocab,), "int32"),
    ) -> Tensor((rows,), "int32"):
        out = output((rows,), "int32")
        with T.Kernel(T.ceildiv(rows, 256), threads=256) as block:
            index = block * 256 + T.get_thread_binding()
            if index < rows:
                out[index] = ids[indices[index]]
        return out

    return compute


def _tree_lattice(spec, schedule):
    """Best-first DFlash2 lattice tree construction on device."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, k = p["rows"], p["chunk"], p["k"]
    capacity = chunk * k
    empty = -3.402823e38

    @kernel
    def compute(
        lattice: Tensor((rows * (chunk - 1) * k * k,), "float32"),
        candidates: Tensor((rows * chunk * k,), "int32"),
        anchor: Tensor((rows,), "int32"),
    ) -> Tensor((3 * rows * chunk,), "int32"):
        packed = output((3 * rows * chunk,), "int32")
        with T.Kernel(rows, threads=1) as row:
            frontier_score = T.alloc_shared((capacity,), "float32")
            frontier_position = T.alloc_shared((capacity,), "int32")
            frontier_candidate = T.alloc_shared((capacity,), "int32")
            frontier_parent = T.alloc_shared((capacity,), "int32")
            count = T.alloc_var("int32")
            count = 0
            packed[row * chunk] = anchor[row]
            packed[rows * chunk + row * chunk] = -1
            packed[2 * rows * chunk + row * chunk] = 0
            for candidate in T.unroll(k):
                score = lattice[((row * (chunk - 1) + 0) * k + 0) * k + candidate]
                if T.isfinite(score):
                    frontier_score[count] = score
                    frontier_position[count] = 1
                    frontier_candidate[count] = candidate
                    frontier_parent[count] = 0
                    count += 1
            for node in T.serial(1, chunk):
                best = T.alloc_var("int32")
                best = 0
                position = T.alloc_var("int32")
                candidate = T.alloc_var("int32")
                parent = T.alloc_var("int32")
                score = T.alloc_var("float32")
                if count > 0:
                    for other in T.serial(1, count):
                        if frontier_score[other] > frontier_score[best] or (
                            frontier_score[other] == frontier_score[best]
                            and (
                                frontier_position[other] < frontier_position[best]
                                or (
                                    frontier_position[other] == frontier_position[best]
                                    and (
                                        frontier_candidate[other]
                                        < frontier_candidate[best]
                                        or (
                                            frontier_candidate[other]
                                            == frontier_candidate[best]
                                            and frontier_parent[other]
                                            < frontier_parent[best]
                                        )
                                    )
                                )
                            )
                        ):
                            best = other
                    position = frontier_position[best]
                    candidate = frontier_candidate[best]
                    parent = frontier_parent[best]
                    score = frontier_score[best]
                    count -= 1
                    frontier_score[best] = frontier_score[count]
                    frontier_position[best] = frontier_position[count]
                    frontier_candidate[best] = frontier_candidate[count]
                    frontier_parent[best] = frontier_parent[count]
                else:
                    position = 1
                    candidate = 0
                    parent = 0
                    score = empty
                packed[row * chunk + node] = candidates[
                    (row * chunk + position) * k + candidate
                ]
                packed[rows * chunk + row * chunk + node] = parent
                packed[2 * rows * chunk + row * chunk + node] = T.reinterpret(
                    "int32", score
                )
                if position + 1 < chunk:
                    next_position = position + 1
                    for child in T.unroll(k):
                        child_score = (
                            score
                            + lattice[
                                ((row * (chunk - 1) + position) * k + candidate) * k
                                + child
                            ]
                        )
                        if T.isfinite(child_score):
                            frontier_score[count] = child_score
                            frontier_position[count] = next_position
                            frontier_candidate[count] = child
                            frontier_parent[count] = node
                            count += 1
        return packed

    return compute


def _entropy_uniform(T, seed, position, token):
    """Counter-based uniform shared by draft and target fixed randomness."""
    x = (
        T.uint32(seed)
        ^ (T.uint32(position) * T.uint32(0x9E3779B9))
        ^ (T.uint32(token) * T.uint32(0x85EBCA6B))
    )
    x = x ^ (x >> 16)
    x = x * T.uint32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * T.uint32(0x846CA68B)
    x = x ^ (x >> 16)
    return (T.cast(x & T.uint32(0xFFFFFF), "float32") + 1.0) * (1.0 / 16777217.0)


def _ze_lattice(spec, schedule):
    """Transform DFlash2 log draft weights into ZE fixed-randomness weights."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, k = p["rows"], p["chunk"], p["k"]
    beta = float(p.get("beta", 0.25))
    seed = int(p.get("seed", 0))

    @kernel
    def compute(
        lattice: Tensor((rows * (chunk - 1) * k * k,), "float32"),
        mass: Tensor((rows * chunk,), "float32"),
        candidates: Tensor((rows * chunk * k,), "int32"),
        positions: Tensor((rows,), "int32"),
    ) -> Tensor((rows * (chunk - 1) * k * k,), "float32"):
        out = output((rows * (chunk - 1) * k * k,), "float32")
        with T.Kernel(rows * (chunk - 1) * k, threads=k) as work:
            candidate = T.get_thread_binding()
            previous_index = work % k
            position = (work // k) % (chunk - 1) + 1
            row = work // ((chunk - 1) * k)
            index = (
                (row * (chunk - 1) + position - 1) * k + previous_index
            ) * k + candidate
            scores = T.alloc_shared((k,), "float32")
            stats = T.alloc_shared((2,), "float32")
            raw = lattice[index]
            if raw < -1.0e30:
                scores[candidate] = -3.402823e38
            else:
                logq = raw - mass[row * chunk + position]
                q = T.exp(logq)
                if q > 0:
                    token = candidates[(row * chunk + position) * k + candidate]
                    u = _entropy_uniform(T, seed, positions[row] + position - 1, token)
                    scores[candidate] = beta * T.log(u) / q
                else:
                    scores[candidate] = -3.402823e38
            T.sync_threads()
            if candidate == 0:
                peak = T.alloc_var("float32")
                peak = -3.402823e38
                for other in T.serial(k):
                    peak = T.max(peak, scores[other])
                norm = T.alloc_var("float32")
                norm = 0.0
                for other in T.serial(k):
                    if scores[other] > -1.0e30:
                        norm += T.exp(scores[other] - peak)
                stats[0] = peak
                stats[1] = norm
            T.sync_threads()
            out[index] = (
                scores[candidate] - stats[0] - T.log(stats[1])
                if stats[1] > 0
                else -3.402823e38
            )
        return out

    return compute


def _sampler(spec, schedule):
    """Temperature and repetition-adjusted logits for tree verification."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, vocab = p["rows"], p["chunk"], p["vocab"]
    window = p["window"]
    temperature = float(p["temperature"])
    penalty = float(p["penalty"])
    tree = bool(p.get("tree", True))
    if not 1 <= window <= 1024:
        raise ValueError("sampler history window must be within 1024")
    if temperature < 0:
        raise ValueError("sampler temperature must be non-negative")
    if penalty <= 0:
        raise ValueError("sampler repetition penalty must be positive")

    @kernel
    def compute(
        logits: Tensor((rows * chunk * vocab,), "float32"),
        tokens: Tensor((rows * chunk,), "int32"),
        parents: Tensor((rows * chunk,), "int32"),
        history: Tensor((rows, window), "int32"),
    ) -> Tensor((rows * chunk * vocab,), "float32"):
        adjusted = output((rows * chunk * vocab,), "float32")
        with T.Kernel(rows * chunk, threads=128) as node:
            tx = T.get_thread_binding()
            row = node // chunk
            seen = T.alloc_var("int32")
            cursor = T.alloc_var("int32")
            next_cursor = T.alloc_var("int32")
            value = T.alloc_var("float32")
            for tile in T.serial(T.ceildiv(vocab, 128)):
                column = tile * 128 + tx
                if column < vocab:
                    seen = 0
                    for index in T.serial(window):
                        if history[row, index] == column:
                            seen = 1
                    if tree:
                        cursor = node - row * chunk
                        while cursor > 0:
                            if tokens[row * chunk + cursor] == column:
                                seen = 1
                            next_cursor = parents[row * chunk + cursor]
                            if (next_cursor < 0) | (next_cursor >= cursor):
                                cursor = 0
                            else:
                                cursor = next_cursor
                    value = logits[node * vocab + column]
                    if seen != 0:
                        value = T.if_then_else(
                            value > 0.0,
                            value / T.float32(penalty),
                            value * T.float32(penalty),
                        )
                    if temperature > 0:
                        value = value / T.float32(temperature)
                    adjusted[node * vocab + column] = value
        return adjusted

    return compute


def _gumbel_sample(spec, schedule):
    """Sample one token per row from top-k logits with fixed randomness."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, k = p["rows"], p["k"]
    seed = int(p["seed"])
    temperature = float(p["temperature"])
    position_rows = p.get("position_rows", rows)
    stateful = bool(p.get("stateful", False))
    window = p.get("window", 64)

    if stateful:

        @kernel
        def compute(
            ids: Tensor((rows * k,), "int32"),
            values: Tensor((rows * k,), "float32"),
            positions: Tensor((position_rows,), "int32"),
            history: Tensor((rows, window), "int32"),
        ) -> tuple[
            Tensor((rows,), "int32"),
            Tensor((rows, window), "int32"),
        ]:
            sampled = output((rows,), "int32")
            with T.Kernel(rows, threads=1) as row:
                if temperature <= 0:
                    sampled[row] = ids[row * k]
                else:
                    best_score = T.alloc_var("float32")
                    chosen = T.alloc_var("int32")
                    best_score = -T.infinity("float32")
                    chosen = ids[row * k]
                    for rank in T.serial(k):
                        uniform = _entropy_uniform(
                            T, seed, positions[row], ids[row * k + rank]
                        )
                        score = values[row * k + rank] - T.log(-T.log(uniform))
                        if score > best_score:
                            best_score = score
                            chosen = ids[row * k + rank]
                    sampled[row] = chosen
                for index in T.serial(window - 1):
                    history[row, index] = history[row, index + 1]
                history[row, window - 1] = sampled[row]
            return sampled, history
    else:

        @kernel
        def compute(
            ids: Tensor((rows * k,), "int32"),
            values: Tensor((rows * k,), "float32"),
            positions: Tensor((position_rows,), "int32"),
        ) -> Tensor((rows,), "int32"):
            sampled = output((rows,), "int32")
            with T.Kernel(rows, threads=1) as row:
                if temperature <= 0:
                    sampled[row] = ids[row * k]
                else:
                    best_score = T.alloc_var("float32")
                    chosen = T.alloc_var("int32")
                    best_score = -T.infinity("float32")
                    chosen = ids[row * k]
                    for rank in T.serial(k):
                        uniform = _entropy_uniform(
                            T, seed, positions[row], ids[row * k + rank]
                        )
                        score = values[row * k + rank] - T.log(-T.log(uniform))
                        if score > best_score:
                            best_score = score
                            chosen = ids[row * k + rank]
                    sampled[row] = chosen
            return sampled

    return compute


def _gumbel_stateful(spec, schedule):
    return _gumbel_sample(spec, {**schedule, "stateful": True})


def _certificate(spec, schedule):
    """ZE/MZE fixed-randomness tree verification with device path selection."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, vocab = p["rows"], p["chunk"], p["vocab"]
    mode = p.get("mode", "mze")
    seed = int(p.get("seed", 0))
    eos = int(p.get("eos", 124900))
    top_k = int(p.get("top_k", 64))
    top_p = float(p.get("top_p", 0.95))
    if mode not in ("ze", "mze"):
        raise ValueError("certificate mode must be ze or mze")
    if not 1 <= top_k <= vocab:
        raise ValueError("certificate top-k must be within the vocabulary")
    if not 0 < top_p <= 1:
        raise ValueError("certificate top-p must be in (0, 1]")

    @kernel
    def compute(
        logits: Tensor((rows * chunk * vocab,), "float32"),
        tokens: Tensor((rows * chunk,), "int32"),
        parents: Tensor((rows * chunk,), "int32"),
        depth_positions: Tensor((rows * chunk,), "int32"),
        limits: Tensor((rows,), "int32"),
        top_ids: Tensor((rows * chunk * top_k,), "int32"),
        top_values: Tensor((rows * chunk * top_k,), "float32"),
    ) -> tuple[
        Tensor((rows,), "int32"),
        Tensor((rows,), "int32"),
        Tensor((rows * chunk,), "int32"),
    ]:
        accepted = output((rows,), "int32")
        count = output((rows,), "int32")
        emitted = output((rows * chunk,), "int32")
        with T.Kernel(rows, threads=1) as row:
            lane = T.get_thread_binding()
            z_id = T.alloc_local((chunk,), "int32")
            z_logit = T.alloc_local((chunk,), "float32")
            cutoff = T.alloc_local((chunk,), "int32")
            candidate_ids = T.alloc_local((top_k,), "int32")
            candidate_values = T.alloc_local((top_k,), "float32")
            for node in T.serial(chunk):
                for rank in T.serial(top_k):
                    candidate_ids[rank] = top_ids[(row * chunk + node) * top_k + rank]
                    candidate_values[rank] = top_values[
                        (row * chunk + node) * top_k + rank
                    ]
                peak = candidate_values[0]
                norm = T.alloc_var("float32")
                norm = 0.0
                for rank in T.serial(top_k):
                    norm += T.exp(candidate_values[rank] - peak)
                kept = T.alloc_var("int32")
                kept = top_k
                cumulative = T.alloc_var("float32")
                cumulative = 0.0
                found = T.alloc_var("int32")
                found = 0
                for rank in T.serial(top_k):
                    if found == 0:
                        cumulative += T.exp(candidate_values[rank] - peak)
                        if cumulative >= top_p * norm:
                            kept = rank + 1
                            found = 1
                cutoff[node] = kept
                best_score = T.alloc_var("float32")
                best_score = -3.402823e38
                best_id = T.alloc_var("int32")
                best_id = 0
                best_raw = T.alloc_var("float32")
                best_raw = 0.0
                for rank in T.serial(top_k):
                    if rank < kept:
                        token = candidate_ids[rank]
                        u = _entropy_uniform(
                            T, seed, depth_positions[row * chunk + node], token
                        )
                        value = logits[(row * chunk + node) * vocab + token]
                        score = value - T.log(-T.log(u))
                        if score > best_score or (
                            score == best_score and token < best_id
                        ):
                            best_score = score
                            best_id = token
                            best_raw = value
                z_id[node] = best_id
                z_logit[node] = best_raw
            accepted_value = T.alloc_var("int32")
            accepted_value = 0
            count_value = T.alloc_var("int32")
            count_value = 0
            emitted_values = T.alloc_local((chunk,), "int32")
            if mode == "mze":
                depth = T.alloc_local((chunk,), "int32")
                reachable = T.alloc_local((chunk,), "int32")
                node_path = T.alloc_local((chunk,), "int32")
                token_path = T.alloc_local((chunk,), "int32")
                depth[0] = 0
                reachable[0] = 1
                selected = T.alloc_var("int32")
                selected = 0
                best_depth = T.alloc_var("int32")
                best_depth = 0
                for node in T.serial(1, chunk):
                    parent = parents[row * chunk + node]
                    depth[node] = 0
                    reachable[node] = 0
                    if parent >= 0 and reachable[parent] != 0:
                        if tokens[row * chunk + parent] != eos:
                            token = tokens[row * chunk + node]
                            member = T.alloc_var("int32")
                            member = 0
                            for rank in T.serial(top_k):
                                if rank < cutoff[parent]:
                                    if (
                                        top_ids[(row * chunk + parent) * top_k + rank]
                                        == token
                                    ):
                                        member = 1
                            if member != 0:
                                if (
                                    logits[(row * chunk + parent) * vocab + token]
                                    >= z_logit[parent]
                                ):
                                    reachable[node] = 1
                                    depth[node] = depth[parent] + 1
                                    if depth[node] > best_depth:
                                        best_depth = depth[node]
                                        selected = node
                length = T.alloc_var("int32")
                length = best_depth
                cursor = T.alloc_var("int32")
                cursor = selected
                for step in T.serial(length):
                    node_path[length - 1 - step] = cursor
                    token_path[length - 1 - step] = tokens[row * chunk + cursor]
                    cursor = parents[row * chunk + cursor]
                has_bonus = T.alloc_var("int32")
                has_bonus = 1
                for step in T.serial(chunk):
                    if step < length:
                        if token_path[step] == eos:
                            length = step + 1
                            has_bonus = 0
                total = T.alloc_var("int32")
                total = length + has_bonus
                limit = limits[row]
                if total > limit:
                    total = limit
                count_value = total
                if total == 0:
                    accepted_value = 0
                else:
                    if has_bonus != 0 and total == length + 1:
                        accepted_value = selected
                    else:
                        if total == 1:
                            accepted_value = 0
                        else:
                            accepted_value = node_path[total - 2]
                for step in T.serial(total):
                    emitted_values[step] = (
                        token_path[step] if step < length else z_id[selected]
                    )
            else:
                node_path = T.alloc_local((chunk,), "int32")
                token_path = T.alloc_local((chunk,), "int32")
                cursor = T.alloc_var("int32")
                cursor = 0
                length = T.alloc_var("int32")
                length = 0
                done = T.alloc_var("int32")
                done = 0
                while done == 0 and length < chunk - 1:
                    z = z_id[cursor]
                    child = T.alloc_var("int32")
                    child = -1
                    for other in T.serial(1, chunk):
                        if parents[row * chunk + other] == cursor:
                            if tokens[row * chunk + other] == z:
                                child = other
                    if child < 0:
                        done = 1
                    else:
                        node_path[length] = child
                        token_path[length] = tokens[row * chunk + child]
                        length += 1
                        cursor = child
                        if tokens[row * chunk + child] == eos:
                            done = 1
                has_bonus = T.alloc_var("int32")
                has_bonus = 1
                for step in T.serial(chunk):
                    if step < length:
                        if token_path[step] == eos:
                            length = step + 1
                            has_bonus = 0
                total = T.alloc_var("int32")
                total = length + has_bonus
                limit = limits[row]
                if total > limit:
                    total = limit
                count_value = total
                if total == 0:
                    accepted_value = 0
                else:
                    if has_bonus != 0 and total == length + 1:
                        accepted_value = cursor
                    else:
                        if total == 1:
                            accepted_value = 0
                        else:
                            accepted_value = node_path[total - 2]
                for step in T.serial(total):
                    emitted_values[step] = (
                        token_path[step] if step < length else z_id[cursor]
                    )
            if lane == 0:
                accepted[row] = accepted_value
                count[row] = count_value
                for step in T.serial(count_value):
                    emitted[row * chunk + step] = emitted_values[step]
        return accepted, count, emitted

    return compute


def _context_gather(spec, schedule):
    """Gather accepted root-to-node target features into draft context rows."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, width = p["rows"], p["chunk"], p["width"]
    feature_width = 5 * width

    @kernel
    def compute(
        paths: Tensor((rows * chunk,), "int32"),
        target_hidden: Tensor((rows * chunk * feature_width,), "float32"),
        source0: Tensor((rows * chunk * width,), "float32"),
        source1: Tensor((rows * chunk * width,), "float32"),
        source2: Tensor((rows * chunk * width,), "float32"),
        source3: Tensor((rows * chunk * width,), "float32"),
        source4: Tensor((rows * chunk * width,), "float32"),
    ) -> Tensor((rows * chunk * feature_width,), "float32"):
        out = output((rows * chunk * feature_width,), "float32")
        with T.Kernel(
            T.ceildiv(rows * chunk * feature_width, 256), threads=256
        ) as block:
            tx = T.get_thread_binding()
            index = block * 256 + tx
            if index < rows * chunk * feature_width:
                if paths[0] == -2:
                    out[index] = target_hidden[index]
                else:
                    row = index // (chunk * feature_width)
                    rem = index - row * chunk * feature_width
                    slot = rem // feature_width
                    channel = rem - slot * feature_width
                    layer = channel // width
                    within = channel - layer * width
                    source_position = paths[row * chunk + slot]
                    value = T.alloc_var("float32")
                    value = 0.0
                    if source_position >= 0:
                        source_index = (row * chunk + source_position) * width + within
                        if layer == 0:
                            value = source0[source_index]
                        elif layer == 1:
                            value = source1[source_index]
                        elif layer == 2:
                            value = source2[source_index]
                        elif layer == 3:
                            value = source3[source_index]
                        else:
                            value = source4[source_index]
                    out[index] = value
        return out

    return compute


def _sample_path(spec, schedule):
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, k, window = (p[n] for n in ("rows", "chunk", "k", "window"))
    seed, penalty, temperature = p["seed"], p["penalty"], p["temperature"]

    @kernel
    def compute(
        lattice: Tensor((rows * (chunk - 1) * k * k,), "float32"),
        candidates: Tensor((rows * chunk * k,), "int32"),
        anchor: Tensor((rows,), "int32"),
        positions: Tensor((rows,), "int32"),
        history: Tensor((rows, window), "int32"),
        unary: Tensor((rows * chunk * k,), "float32"),
    ) -> Tensor((rows * chunk,), "int32"):
        out = output((rows * chunk,), "int32")
        with T.Kernel(rows, threads=k) as row:
            lane = T.get_thread_binding()
            scores = T.alloc_shared((k,), "float32")
            path = T.alloc_shared((chunk,), "int32")
            selected = T.alloc_shared((1,), "int32")
            if lane == 0:
                selected[0] = 0
                path[0] = anchor[row]
                out[row * chunk] = anchor[row]
            T.sync_threads()
            for pos in T.serial(1, chunk):
                token = candidates[(row * chunk + pos) * k + lane]
                seen = T.alloc_var("int32")
                seen = 0
                for i in T.serial(pos - 1, window):
                    if history[row, i] == token:
                        seen = 1
                for j in T.serial(1, pos):
                    if path[j] == token:
                        seen = 1
                value = lattice[
                    ((row * (chunk - 1) + pos - 1) * k + selected[0]) * k + lane
                ]
                uniform = _entropy_uniform(T, seed, positions[row] + pos - 1, token)
                # Preserve the learned transition, penalize the raw token logit.
                raw = unary[(row * chunk + pos) * k + lane]
                adjusted = T.if_then_else(raw > 0, raw / penalty, raw * penalty)
                scores[lane] = T.if_then_else(
                    seen != 0, value + (adjusted - raw), value
                ) / temperature - T.log(-T.log(uniform))
                T.sync_threads()
                if lane == 0:
                    best = T.alloc_var("int32")
                    best = 0
                    for other in T.serial(1, k):
                        if scores[other] > scores[best]:
                            best = other
                    selected[0] = best
                    path[pos] = candidates[(row * chunk + pos) * k + best]
                    out[row * chunk + pos] = path[pos]
                T.sync_threads()
        return out

    return compute


def _path_lattice(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]
    k = p["k"]

    @kernel
    def compute(
        lattice: Tensor((rows * (chunk - 1) * k * k,), "float32"),
        candidates: Tensor((rows * chunk * k,), "int32"),
        anchor: Tensor((rows,), "int32"),
    ) -> Tensor((rows * chunk,), "int32"):
        out = output((rows * chunk,), "int32")
        with T.Kernel(rows, threads=1) as row:
            selected = T.alloc_var("int32")
            selected = 0
            out[row * chunk] = anchor[row]
            for position in T.serial(1, chunk):
                best = T.alloc_var("int32")
                best = 0
                best_score = T.alloc_var("float32")
                best_score = lattice[
                    ((row * (chunk - 1) + position - 1) * k + selected) * k
                ]
                for other in T.serial(1, k):
                    score = lattice[
                        ((row * (chunk - 1) + position - 1) * k + selected) * k + other
                    ]
                    if score > best_score:
                        best = other
                        best_score = score
                selected = best
                out[row * chunk + position] = candidates[
                    (row * chunk + position) * k + best
                ]
        return out

    return compute


def _lattice(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, k, rank = (p[n] for n in ("rows", "chunk", "k", "rank"))

    @kernel
    def compute(
        unary: Tensor((rows * chunk * k,), "float32"),
        successor: Tensor((rows * chunk * k * rank,), "float32"),
        predecessor: Tensor((rows * chunk * k * rank,), "float32"),
        gate: Tensor((rows * chunk * rank,), "float32"),
        anchor_predecessor: Tensor((rows * rank,), "float32"),
        mass: Tensor((rows * chunk,), "float32"),
    ) -> Tensor((rows * (chunk - 1) * k * k,), "float32"):
        out = output((rows * (chunk - 1) * k * k,), "float32")
        with T.Kernel(rows * (chunk - 1) * k, threads=k) as work:
            candidate = T.get_thread_binding()
            previous_index = work % k
            position = (work // k) % (chunk - 1) + 1
            row = work // ((chunk - 1) * k)
            scores = T.alloc_shared((k,), "float32")
            stats = T.alloc_shared((2,), "float32")
            if position == 1 and previous_index != 0:
                out[
                    ((row * (chunk - 1) + position - 1) * k + previous_index) * k
                    + candidate
                ] = -3.402823e38
            else:
                total = T.alloc_var("float32")
                total = 0.0
                for channel in T.serial(rank):
                    previous = (
                        anchor_predecessor[row * rank + channel]
                        if position == 1
                        else predecessor[
                            ((row * chunk + position - 1) * k + previous_index) * rank
                            + channel
                        ]
                    )
                    total += (
                        successor[
                            ((row * chunk + position) * k + candidate) * rank + channel
                        ]
                        * previous
                        * gate[(row * chunk + position) * rank + channel]
                    )
                scores[candidate] = (
                    total + unary[(row * chunk + position) * k + candidate]
                )
                T.sync_threads()
                if candidate == 0:
                    peak = T.alloc_var("float32")
                    peak = -3.402823e38
                    for other in T.serial(k):
                        peak = T.max(peak, scores[other])
                    norm = T.alloc_var("float32")
                    norm = 0.0
                    for other in T.serial(k):
                        norm += T.exp(scores[other] - peak)
                    stats[0] = peak
                    stats[1] = norm
                T.sync_threads()
                out[
                    ((row * (chunk - 1) + position - 1) * k + previous_index) * k
                    + candidate
                ] = (
                    scores[candidate]
                    - stats[0]
                    - T.log(stats[1])
                    + mass[row * chunk + position]
                )
        return out

    return compute


def _conv_verify_tree(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, channels, length, chunk = (p[n] for n in ("r", "c", "length", "chunk"))

    @kernel
    def compute(
        x: Tensor((rows * chunk * 3 * channels,), "float32"),
        w: Tensor((channels * length,), "float32"),
        state: Tensor((rows, length - 1, channels), "float32"),
        parent: Tensor((rows * chunk,), "int32"),
    ) -> tuple[
        Tensor((rows, chunk, length - 1, channels), "float32"),
        Tensor((rows * chunk * channels,), "float32"),
    ]:
        journal = output((rows, chunk, length - 1, channels), "float32", position=3)
        out = output((rows * chunk * channels,), "float32", position=4)
        with T.Kernel(T.ceildiv(channels, 64), rows, threads=64) as (block, row):
            tx = T.get_thread_binding()
            col = block * 64 + tx
            if col < channels:
                history = T.alloc_local((length - 1,), "float32")
                for token in T.serial(chunk):
                    ancestor = parent[row * chunk + token]
                    for tap in T.serial(length - 1):
                        history[tap] = (
                            state[row, tap, col]
                            if ancestor < 0
                            else journal[row, ancestor, tap, col]
                        )
                    index = row * chunk + token
                    current = T.alloc_var("float32")
                    acc = T.alloc_var("float32")
                    current = (
                        x[index * 3 * channels + col]
                        * x[index * 3 * channels + 2 * channels + col]
                    )
                    acc = current * w[col * length + length - 1]
                    for tap in T.serial(length - 1):
                        acc += history[tap] * w[col * length + tap]
                    out[index * channels + col] = (
                        x[index * 3 * channels + channels + col] * acc
                    )
                    for tap in T.serial(length - 2):
                        history[tap] = history[tap + 1]
                    history[length - 2] = current
                    for tap in T.serial(length - 1):
                        journal[row, token, tap, col] = history[tap]
        return journal, out

    return compute


def _conv_commit_tree(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel

    p = {**spec.parameters, **schedule}
    rows, channels, length, chunk = (p[n] for n in ("r", "c", "length", "chunk"))

    @kernel
    def compute(
        state: Tensor((rows, length - 1, channels), "float32"),
        journal: Tensor((rows, chunk, length - 1, channels), "float32"),
        accepted: Tensor((rows,), "int32"),
    ) -> Tensor((rows, length - 1, channels), "float32"):
        with T.Kernel(T.ceildiv((length - 1) * channels, 128), rows, threads=128) as (
            block,
            row,
        ):
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < (length - 1) * channels:
                    state[row, index // channels, index % channels] = journal[
                        row,
                        accepted[row],
                        index // channels,
                        index % channels,
                    ]
        return state

    return compute


def _tree_positions(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]

    @kernel
    def compute(
        positions: Tensor((rows,), "int32"),
        parent: Tensor((rows * chunk,), "int32"),
    ) -> Tensor((rows * chunk,), "int32"):
        out = output((rows * chunk,), "int32")
        with T.Kernel(T.ceildiv(rows * chunk, 64), threads=64) as block:
            tx = T.get_thread_binding()
            index = block * 64 + tx
            if index < rows * chunk:
                row, node = index // chunk, index % chunk
                depth = T.alloc_var("int32")
                depth = 0
                cursor = T.alloc_var("int32")
                cursor = node
                while cursor > 0:
                    depth += 1
                    cursor = parent[row * chunk + cursor]
                out[index] = positions[row] + depth
        return out

    return compute


def _tree_attention(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]
    heads, kv_heads, d = (p[n] for n in ("h", "kh", "d"))
    capacity, window = p["capacity"], p["window"]
    if d > 128 or d < 1 or d & (d - 1) or heads % kv_heads:
        raise ValueError("tree attention requires power-of-two GQA heads <=128")
    group = heads // kv_heads
    stages = d.bit_length() - 1
    tile_k = p.get("tile_k", 64)
    queries = min(chunk, int(p.get("queries_per_block", 4)))
    if queries <= 0 or chunk % queries:
        queries = 1
    if tile_k not in (16, 32, 64) or tile_k > d:
        raise ValueError("tree attention tile must be 16, 32 or 64 and <= depth")

    @kernel
    def compute(
        q: Tensor((rows * chunk, heads * d), "float32"),
        kc: Tensor((rows, kv_heads, capacity, d), "float16"),
        vc: Tensor((rows, kv_heads, capacity, d), "float16"),
        positions: Tensor((rows * chunk,), "int32"),
        depth_positions: Tensor((rows * chunk,), "int32"),
        parent: Tensor((rows * chunk,), "int32"),
    ) -> Tensor((rows * chunk * heads * d,), "float32"):
        out = output((rows * chunk * heads * d,), "float32")
        with T.Kernel(rows, heads, chunk // queries, threads=d) as (row, head, part):
            lane = T.get_thread_binding()
            kv_head = head // group
            query = T.alloc_shared((queries, d), "float32")
            # Offset consecutive keys by one LDS bank during channel reduction.
            keys = T.alloc_shared((tile_k, d + 2), "float16")
            values = T.alloc_shared((tile_k, d), "float16")
            weights = T.alloc_shared((tile_k,), "float32")
            scores = T.alloc_shared((d,), "float32")
            maxima = T.alloc_local((queries,), "float32")
            norms = T.alloc_local((queries,), "float32")
            accumulated = T.alloc_local((queries,), "float32")
            for token in T.serial(queries):
                query[token, lane] = q[
                    (row * chunk + part * queries + token), head * d + lane
                ]
                maxima[token] = -3.402823e38
                norms[token] = 0.0
                accumulated[token] = 0.0
            T.sync_threads()
            row_base = positions[row * chunk]
            row_begin = T.max(0, row_base - window + 1) if window else 0
            row_end = row_base + chunk - 1
            row_span = T.max(row_end - row_begin + 1, 0)
            for tile in T.serial(T.ceildiv(row_span, tile_k)):
                for key in T.serial(tile_k):
                    key_position = row_begin + tile * tile_k + key
                    if key_position <= row_end:
                        cache_slot = key_position % capacity
                        keys[key, lane] = kc[row, kv_head, cache_slot, lane]
                        values[key, lane] = vc[row, kv_head, cache_slot, lane]
                    else:
                        keys[key, lane] = 0.0
                        values[key, lane] = 0.0
                T.sync_threads()
                for token in T.serial(queries):
                    token_index = part * queries + token
                    base = row_base
                    query_depth = depth_positions[row * chunk + token_index]
                    key_position = row_begin + tile * tile_k + lane
                    key_depth = T.alloc_var("int32")
                    if key_position < base:
                        key_depth = key_position
                    else:
                        key_depth = depth_positions[
                            row * chunk + T.min(key_position - base, chunk - 1)
                        ]
                    ancestor = T.alloc_var("int32")
                    ancestor = token_index
                    matches = T.alloc_var("int32")
                    matches = 0
                    for _ in T.unroll(chunk):
                        if ancestor == key_position - base:
                            matches = 1
                        ancestor = T.if_then_else(
                            ancestor >= 0,
                            parent[row * chunk + T.max(ancestor, 0)],
                            -1,
                        )
                    visible = (
                        (lane < tile_k)
                        & (key_position <= row_end)
                        & (key_position <= positions[row * chunk + token_index])
                        & ((key_position < base) | (matches != 0))
                        & ((key_depth > query_depth - window) if window else True)
                    )
                    score = T.alloc_var("float32")
                    score = 0.0
                    if visible:
                        for channel in T.serial(d):
                            score += query[token, channel] * T.cast(
                                keys[lane, channel], "float32"
                            )
                    score = score * d**-0.5
                    scores[lane] = T.if_then_else(visible, score, -3.402823e38)
                    T.sync_threads()
                    for stage in T.unroll(stages):
                        step = (d // 2) >> stage
                        if lane < step:
                            scores[lane] = T.max(scores[lane], scores[lane + step])
                        T.sync_threads()
                    tile_max = scores[0]
                    next_max = T.max(maxima[token], tile_max)
                    factor = T.exp(maxima[token] - next_max)
                    weight = T.if_then_else(visible, T.exp(score - next_max), 0.0)
                    if lane < tile_k:
                        weights[lane] = weight
                    T.sync_threads()
                    scores[lane] = T.if_then_else(lane < tile_k, weight, 0.0)
                    T.sync_threads()
                    for stage in T.unroll(stages):
                        step = (d // 2) >> stage
                        if lane < step:
                            scores[lane] += scores[lane + step]
                        T.sync_threads()
                    tile_sum = scores[0]
                    norms[token] = norms[token] * factor + tile_sum
                    value = T.alloc_var("float32")
                    value = 0.0
                    for key in T.serial(tile_k):
                        value += weights[key] * T.cast(values[key, lane], "float32")
                    accumulated[token] = accumulated[token] * factor + value
                    maxima[token] = next_max
                    T.sync_threads()
            for token in T.serial(queries):
                out[
                    (row * chunk + part * queries + token) * heads * d + head * d + lane
                ] = accumulated[token] / T.max(norms[token], 1e-30)
        return out

    return compute


def _cache_commit_tree(spec, schedule):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]
    heads, capacity, d = (p[n] for n in ("kh", "capacity", "d"))
    if d > 128 or chunk > 16:
        raise ValueError("tree cache commit supports at most 16 tokens/128 channels")

    @kernel
    def compute(
        kc: Tensor((rows, heads, capacity, d), "float16"),
        vc: Tensor((rows, heads, capacity, d), "float16"),
        positions: Tensor((rows * chunk,), "int32"),
        parent: Tensor((rows * chunk,), "int32"),
        accepted: Tensor((rows,), "int32"),
    ) -> tuple[
        Tensor((rows, heads, capacity, d), "float16"),
        Tensor((rows, heads, capacity, d), "float16"),
    ]:
        with T.Kernel(rows * heads, threads=d) as row_head:
            lane = T.get_thread_binding()
            row, head = row_head // heads, row_head % heads
            base = positions[row * chunk]
            node = accepted[row]
            depth = T.alloc_var("int32")
            depth = 0
            cursor = T.alloc_var("int32")
            cursor = node
            while cursor > 0:
                depth += 1
                cursor = parent[row * chunk + cursor]
            path = T.alloc_local((16,), "int32")
            cursor = node
            for index in T.serial(depth + 1):
                path[depth - index] = cursor
                if cursor > 0:
                    cursor = parent[row * chunk + cursor]
            for index in T.serial(1, depth + 1):
                source = path[index]
                if source != index:
                    kc[row, head, (base + index) % capacity, lane] = kc[
                        row, head, (base + source) % capacity, lane
                    ]
                    vc[row, head, (base + index) % capacity, lane] = vc[
                        row, head, (base + source) % capacity, lane
                    ]
        return kc, vc

    return compute
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk = p["rows"], p["chunk"]
    k, rank = p["k"], p["rank"]
    if k > 256:
        raise ValueError("DFlash2 selector requires at most 256 candidates")

    @kernel
    def compute(
        candidates: Tensor((rows * chunk * k,), "int32"),
        unary: Tensor((rows * chunk * k,), "float32"),
        successor: Tensor((rows * chunk * k * rank,), "float32"),
        predecessor: Tensor((rows * chunk * k * rank,), "float32"),
        gate: Tensor((rows * chunk * rank,), "float32"),
        anchor: Tensor((rows,), "int32"),
        anchor_predecessor: Tensor((rows * rank,), "float32"),
    ) -> Tensor((rows * chunk,), "int32"):
        out = output((rows * chunk,), "int32")
        with T.Kernel(rows, threads=k) as row:
            candidate = T.get_thread_binding()
            scores = T.alloc_shared((k,), "float32")
            selected = T.alloc_shared((1,), "int32")
            if candidate == 0:
                out[row * chunk] = anchor[row]
                selected[0] = 0
            T.sync_threads()
            for position in T.serial(1, chunk):
                previous_index = selected[0]
                total = T.alloc_var("float32")
                total = 0.0
                for channel in T.serial(rank):
                    previous = (
                        anchor_predecessor[row * rank + channel]
                        if position == 1
                        else predecessor[
                            ((row * chunk + position - 1) * k + previous_index) * rank
                            + channel
                        ]
                    )
                    total += (
                        successor[
                            ((row * chunk + position) * k + candidate) * rank + channel
                        ]
                        * previous
                        * gate[(row * chunk + position) * rank + channel]
                    )
                scores[candidate] = (
                    total + unary[(row * chunk + position) * k + candidate]
                )
                T.sync_threads()
                if candidate == 0:
                    best = T.alloc_var("int32")
                    best = 0
                    for other in T.serial(1, k):
                        if scores[other] > scores[best]:
                            best = other
                    selected[0] = best
                    out[row * chunk + position] = candidates[
                        (row * chunk + position) * k + best
                    ]
                T.sync_threads()
        return out

    return compute
