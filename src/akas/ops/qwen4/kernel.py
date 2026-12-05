"""Shared TileLang computations for Qwen4 hyper, PLE and QSA operations."""

from collections.abc import Mapping

from akas.kernels.kernel import Tensor, kernel, output
from akas.kernels.spec import KernelSpec


def group_rms(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, groups, width, eps = (p[n] for n in ("r", "groups", "width", "eps"))

    @kernel
    def compute(
        x: Tensor((rows, groups * width), "bfloat16"),
        w: Tensor((groups * width,), "bfloat16"),
    ) -> Tensor((rows, groups * width), "bfloat16"):
        out = output((rows, groups * width), "bfloat16")
        with T.Kernel(rows, groups, threads=256) as (row, group):
            values = T.alloc_fragment((width,), "float32")
            squares = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(width):
                value = T.cast(x[row, group * width + j], "float32")
                values[j] = value
                squares[j] = value * value
            T.reduce_sum(squares, total, dim=0)
            for j in T.Parallel(width):
                out[row, group * width + j] = T.cast(
                    values[j]
                    * T.rsqrt(total[0] / width + eps)
                    * (1 + T.cast(w[group * width + j], "float32")),
                    "bfloat16",
                )
        return out

    return compute


def hyper_mix(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, width, count = (p[n] for n in ("r", "width", "count"))

    @kernel
    def compute(
        normed: Tensor((rows, count * width), "bfloat16"),
        up: Tensor((rows, count * width), "float32"),
    ) -> Tensor((rows, width), "bfloat16"):
        out = output((rows, width), "bfloat16")
        with T.Kernel(rows, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < width:
                    total = T.alloc_var("float32")
                    total = 0
                    for branch in T.serial(count):
                        gate = T.cast(
                            1
                            / (
                                1
                                + T.exp(
                                    -T.cast(
                                        T.cast(
                                            up[row, branch * width + column],
                                            "bfloat16",
                                        ),
                                        "float32",
                                    )
                                )
                            ),
                            "bfloat16",
                        )
                        total += T.cast(
                            T.cast(
                                T.cast(
                                    normed[row, branch * width + column],
                                    "float32",
                                )
                                * T.cast(gate, "float32"),
                                "bfloat16",
                            ),
                            "float32",
                        )
                    out[row, column] = T.cast(total / count, "bfloat16")
        return out

    return compute


def hyper_update(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, width, count = (p[n] for n in ("r", "width", "count"))
    injection_width = p.get("injection_width", count)
    injection_offset = p.get("injection_offset", 0)

    @kernel
    def compute(
        hyper: Tensor((rows, count * width), "bfloat16"),
        block: Tensor((rows, width), "float32"),
        injection: Tensor((rows, injection_width), "float32"),
    ) -> Tensor((rows, count * width), "bfloat16"):
        out = output((rows, count * width), "bfloat16")
        with T.Kernel(rows, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < width:
                    value = T.cast(T.cast(block[row, column], "bfloat16"), "float32")
                    for branch in T.serial(count):
                        weight = T.cast(
                            2
                            / (
                                1
                                + T.exp(
                                    -T.cast(
                                        T.cast(
                                            injection[row, injection_offset + branch],
                                            "bfloat16",
                                        ),
                                        "float32",
                                    )
                                    / 4
                                )
                            ),
                            "bfloat16",
                        )
                        product = T.cast(
                            T.cast(value, "float32") * T.cast(weight, "float32"),
                            "bfloat16",
                        )
                        out[row, branch * width + column] = T.cast(
                            T.cast(hyper[row, branch * width + column], "float32")
                            + T.cast(product, "float32"),
                            "bfloat16",
                        )
        return out

    return compute


def ngram_context(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool, eos = (p[n] for n in ("slots", "chunk", "pool", "eos"))
    rows = slots * chunk

    @kernel
    def compute(
        tokens: Tensor((rows,), "int32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
        position: Tensor((pool,), "int32"),
        state: Tensor((pool, 2), "int32"),
    ) -> tuple[Tensor((pool, 2), "int32"), Tensor((rows, 3), "int32")]:
        context = output((rows, 3), "int32")
        with T.Kernel(slots, threads=1) as slot:
            request = mapping[slot]
            if request >= 0:
                start = position[request]
                old0 = state[request, 0]
                old1 = state[request, 1]
                for t in T.serial(chunk):
                    row = slot * chunk + t
                    if t < lengths[slot]:
                        current = tokens[row]
                        previous = T.alloc_var("int32")
                        before = T.alloc_var("int32")
                        if t == 0:
                            previous = old1 if start > 0 else eos
                            before = old0 if start > 0 else eos
                        elif t == 1:
                            previous = tokens[row - 1]
                            before = old1 if start > 0 else eos
                        else:
                            previous = tokens[row - 1]
                            before = tokens[row - 2]
                        if previous == eos:
                            before = eos
                        context[row, 0] = current
                        context[row, 1] = previous
                        context[row, 2] = before
                    else:
                        context[row, 0] = eos
                        context[row, 1] = eos
                        context[row, 2] = eos
                live = lengths[slot]
                if live >= 2:
                    state[request, 0] = tokens[slot * chunk + live - 2]
                    state[request, 1] = tokens[slot * chunk + live - 1]
                elif live == 1:
                    state[request, 0] = old1 if start > 0 else eos
                    state[request, 1] = tokens[slot * chunk]
            else:
                for t in T.serial(chunk):
                    row = slot * chunk + t
                    context[row, 0] = eos
                    context[row, 1] = eos
                    context[row, 2] = eos
        return state, context

    return compute


def ple_embed(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, heads, width = (p[n] for n in ("r", "heads", "width"))
    table_rows = p["table_rows"]
    ngram_size = p["ngram_size"]
    per_ngram = p["heads_per_ngram"]

    @kernel
    def compute(
        context: Tensor((rows, 3), "int32"),
        multipliers: Tensor((ngram_size,), "int64"),
        sizes: Tensor((heads,), "int64"),
        offsets: Tensor((heads,), "int64"),
        table: Tensor((table_rows, width), "uint8"),
        scale: Tensor((1,), "bfloat16"),
    ) -> Tensor((rows, heads * width), "bfloat16"):
        out = output((rows, heads * width), "bfloat16")
        with T.Kernel(rows, heads, threads=128) as (row, head):
            order = head // per_ngram + 2
            mixed = T.alloc_var("int64")
            mixed = T.cast(context[row, 0], "int64") * multipliers[0]
            mixed = mixed ^ (T.cast(context[row, 1], "int64") * multipliers[1])
            if order == 3:
                mixed = mixed ^ (T.cast(context[row, 2], "int64") * multipliers[2])
            remainder = T.alloc_var("int64")
            remainder = mixed % sizes[head]
            if remainder < 0:
                remainder += sizes[head]
            index = offsets[head] + remainder
            row_index = T.cast(index, "int32")
            for j in T.Parallel(width):
                value = T.call_extern(
                    "float32",
                    "tensor_decode_e4m3",
                    T.cast(table[row_index, j], "uint32"),
                ) * T.cast(scale[0], "float32")
                out[row, head * width + j] = T.cast(value, "bfloat16")
        return out

    return compute


def ple_gate(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, groups, width, eps = (p[n] for n in ("r", "groups", "width", "eps"))

    @kernel
    def compute(
        key: Tensor((rows, groups * width), "float32"),
        value: Tensor((rows, width), "float32"),
        hyper: Tensor((rows, groups * width), "bfloat16"),
        key_weight: Tensor((groups * width,), "bfloat16"),
        query_weight: Tensor((groups * width,), "bfloat16"),
        conv_weight: Tensor((groups * width,), "bfloat16"),
    ) -> tuple[
        Tensor((rows, groups * width), "bfloat16"),
        Tensor((rows, groups * width), "bfloat16"),
    ]:
        gated = output((rows, groups * width), "bfloat16")
        conv_input = output((rows, groups * width), "bfloat16")
        with T.Kernel(rows, groups, threads=1) as (row, group):
            keys = T.alloc_local((width,), "float32")
            gated_values = T.alloc_local((width,), "float32")
            key_sum = T.alloc_var("float32")
            query_sum = T.alloc_var("float32")
            dot = T.alloc_var("float32")
            conv_sum = T.alloc_var("float32")
            key_sum = 0
            query_sum = 0
            for j in T.serial(width):
                k = T.cast(T.cast(key[row, group * width + j], "bfloat16"), "float32")
                q = T.cast(hyper[row, group * width + j], "float32")
                keys[j] = k
                key_sum += k * k
                query_sum += q * q
            key_inv = T.alloc_var("float32")
            query_inv = T.alloc_var("float32")
            key_inv = T.rsqrt(key_sum / width + eps)
            query_inv = T.rsqrt(query_sum / width + eps)
            dot = 0
            for j in T.serial(width):
                k = T.cast(
                    T.cast(
                        keys[j]
                        * key_inv
                        * (1 + T.cast(key_weight[group * width + j], "float32")),
                        "bfloat16",
                    ),
                    "float32",
                )
                q = T.cast(
                    T.cast(
                        T.cast(hyper[row, group * width + j], "float32")
                        * query_inv
                        * (1 + T.cast(query_weight[group * width + j], "float32")),
                        "bfloat16",
                    ),
                    "float32",
                )
                keys[j] = k
                dot += T.cast(T.cast(k * q, "bfloat16"), "float32")
            gate = T.alloc_var("float32")
            gate = T.cast(T.cast(dot, "bfloat16"), "float32")
            gate = T.cast(
                T.cast(gate / T.sqrt(T.float32(width)), "bfloat16"), "float32"
            )
            gate = (
                gate
                / T.max(T.abs(gate), T.float32(1e-30))
                * T.cast(
                    T.cast(T.sqrt(T.max(T.abs(gate), T.float32(1e-6))), "bfloat16"),
                    "float32",
                )
            )
            gate = T.cast(T.cast(1 / (1 + T.exp(-gate)), "bfloat16"), "float32")
            conv_sum = 0
            for j in T.serial(width):
                value_j = T.cast(T.cast(value[row, j], "bfloat16"), "float32")
                gated_values[j] = T.cast(gate * value_j, "bfloat16")
                gated[row, group * width + j] = gated_values[j]
                conv_sum += gated_values[j] * gated_values[j]
            conv_inv = T.alloc_var("float32")
            conv_inv = T.rsqrt(conv_sum / width + eps)
            for j in T.serial(width):
                conv_input[row, group * width + j] = T.cast(
                    gated_values[j]
                    * conv_inv
                    * (1 + T.cast(conv_weight[group * width + j], "float32")),
                    "bfloat16",
                )
        return gated, conv_input

    return compute


def ple_conv(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool, width = (p[n] for n in ("slots", "chunk", "pool", "width"))
    rows = slots * chunk

    @kernel
    def compute(
        x: Tensor((rows, width), "bfloat16"),
        w: Tensor((width, 1, 4), "bfloat16"),
        gated: Tensor((rows, width), "bfloat16"),
        hyper: Tensor((rows, width), "bfloat16"),
        state: Tensor((pool, 9, width), "float32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
    ) -> tuple[Tensor((pool, 9, width), "float32"), Tensor((rows, width), "bfloat16")]:
        out = output((rows, width), "bfloat16")
        with T.Kernel(slots, T.ceildiv(width, 256), threads=256) as (slot, tile):
            request = mapping[slot]
            if request >= 0:
                for lane in T.Parallel(256):
                    column = tile * 256 + lane
                    if column < width:
                        h0 = T.alloc_var("float32")
                        h1 = T.alloc_var("float32")
                        h2 = T.alloc_var("float32")
                        h3 = T.alloc_var("float32")
                        h4 = T.alloc_var("float32")
                        h5 = T.alloc_var("float32")
                        h6 = T.alloc_var("float32")
                        h7 = T.alloc_var("float32")
                        h8 = T.alloc_var("float32")
                        h0 = state[request, 0, column]
                        h1 = state[request, 1, column]
                        h2 = state[request, 2, column]
                        h3 = state[request, 3, column]
                        h4 = state[request, 4, column]
                        h5 = state[request, 5, column]
                        h6 = state[request, 6, column]
                        h7 = state[request, 7, column]
                        h8 = state[request, 8, column]
                        for t in T.serial(chunk):
                            row = slot * chunk + t
                            if t < lengths[slot]:
                                current = T.cast(x[row, column], "float32")
                                value = T.alloc_var("float32")
                                value = (
                                    h0 * T.cast(w[column, 0, 0], "float32")
                                    + h3 * T.cast(w[column, 0, 1], "float32")
                                    + h6 * T.cast(w[column, 0, 2], "float32")
                                    + current * T.cast(w[column, 0, 3], "float32")
                                )
                                value = T.cast(T.cast(value, "bfloat16"), "float32")
                                value = T.cast(value / (1 + T.exp(-value)), "bfloat16")
                                value = T.cast(
                                    T.cast(
                                        T.cast(gated[row, column], "float32")
                                        + T.cast(value, "float32"),
                                        "bfloat16",
                                    ),
                                    "float32",
                                )
                                out[row, column] = T.cast(
                                    T.cast(hyper[row, column], "float32") + value,
                                    "bfloat16",
                                )
                                h0 = h1
                                h1 = h2
                                h2 = h3
                                h3 = h4
                                h4 = h5
                                h5 = h6
                                h6 = h7
                                h7 = h8
                                h8 = current
                            else:
                                out[row, column] = 0
                        state[request, 0, column] = h0
                        state[request, 1, column] = h1
                        state[request, 2, column] = h2
                        state[request, 3, column] = h3
                        state[request, 4, column] = h4
                        state[request, 5, column] = h5
                        state[request, 6, column] = h6
                        state[request, 7, column] = h7
                        state[request, 8, column] = h8
        return state, out

    return compute


def qsa_qk(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, heads, dim, eps, theta = (
        p["r"],
        p["heads"],
        p["dim"],
        p["eps"],
        p["theta"],
    )

    @kernel
    def compute(
        projection: Tensor((rows, (heads + 1) * dim), "float32"),
        q_weight: Tensor((dim,), "bfloat16"),
        positions: Tensor((rows,), "int32"),
    ) -> tuple[
        Tensor((rows, heads, dim), "bfloat16"),
        Tensor((rows, dim), "bfloat16"),
    ]:
        query = output((rows, heads, dim), "bfloat16")
        key = output((rows, dim), "bfloat16")
        with T.Kernel(rows, heads, threads=128) as (row, head):
            values = T.alloc_shared((dim,), "float32")
            squares = T.alloc_fragment((dim,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(dim):
                value = T.cast(
                    T.cast(projection[row, head * dim + j], "bfloat16"),
                    "float32",
                )
                values[j] = value
                squares[j] = value * value
            T.reduce_sum(squares, total, dim=0)
            for j in T.Parallel(dim):
                value = T.alloc_var("float32")
                value = (
                    values[j]
                    * T.rsqrt(total[0] / dim + eps)
                    * (1 + T.cast(q_weight[j], "float32"))
                )
                if j < 64:
                    angle = positions[row] * T.exp(
                        T.cast(-2 * (j % 32), "float32") / 64 * T.log(T.float32(theta))
                    )
                    pair = T.alloc_var("float32")
                    pair = (
                        values[(j + 32) % 64]
                        * T.rsqrt(total[0] / dim + eps)
                        * (1 + T.cast(q_weight[(j + 32) % 64], "float32"))
                    )
                    value = value * T.cos(angle) + T.if_then_else(
                        j < 32, -pair, pair
                    ) * T.sin(angle)
                query[row, head, j] = T.cast(value, "bfloat16")
            if head == 0:
                for j in T.Parallel(dim):
                    key[row, j] = T.cast(projection[row, heads * dim + j], "bfloat16")
        return query, key

    return compute


def qsa_compress(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool, groups, ratio, dim, eps, theta = (
        p[n]
        for n in ("slots", "chunk", "pool", "groups", "ratio", "dim", "eps", "theta")
    )
    rows = slots * chunk

    @kernel
    def compute(
        key: Tensor((rows, dim), "bfloat16"),
        k_weight: Tensor((dim,), "bfloat16"),
        positions: Tensor((pool,), "int32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
        tail: Tensor((pool, 3, dim), "bfloat16"),
        compressed: Tensor((pool, groups, dim), "bfloat16"),
    ) -> Tensor((pool, groups, dim), "bfloat16"):
        with T.Kernel(slots, groups, threads=128) as (slot, group):
            request = mapping[slot]
            if request >= 0:
                start = positions[request]
                total = start + lengths[slot]
                first = group * ratio
                if (first + ratio > start) & (first + ratio <= total):
                    old_start = start - start % ratio
                    values = T.alloc_shared((dim,), "float32")
                    squares = T.alloc_fragment((dim,), "float32")
                    total_sq = T.alloc_fragment((1,), "float32")
                    for j in T.Parallel(dim):
                        acc = T.alloc_var("float32")
                        acc = 0
                        for part in T.serial(ratio):
                            absolute = first + part
                            value = T.alloc_var("float32")
                            if absolute >= start:
                                value = T.cast(
                                    key[slot * chunk + absolute - start, j],
                                    "float32",
                                )
                            else:
                                value = T.cast(
                                    tail[request, absolute - old_start, j],
                                    "float32",
                                )
                            acc += value
                        values[j] = T.cast(T.cast(acc / ratio, "bfloat16"), "float32")
                        squares[j] = values[j] * values[j]
                    T.reduce_sum(squares, total_sq, dim=0)
                    for j in T.Parallel(dim):
                        value = T.alloc_var("float32")
                        value = (
                            values[j]
                            * T.rsqrt(total_sq[0] / dim + eps)
                            * (1 + T.cast(k_weight[j], "float32"))
                        )
                        if j < 64:
                            angle = first * T.exp(
                                T.cast(-2 * (j % 32), "float32")
                                / 64
                                * T.log(T.float32(theta))
                            )
                            pair = (
                                values[(j + 32) % 64]
                                * T.rsqrt(total_sq[0] / dim + eps)
                                * (1 + T.cast(k_weight[(j + 32) % 64], "float32"))
                            )
                            value = value * T.cos(angle) + T.if_then_else(
                                j < 32, -pair, pair
                            ) * T.sin(angle)
                        compressed[request, group, j] = T.cast(value, "bfloat16")
        return compressed

    return compute


def qsa_tail(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool, ratio, dim = (
        p[n] for n in ("slots", "chunk", "pool", "ratio", "dim")
    )
    rows = slots * chunk

    @kernel
    def compute(
        key: Tensor((rows, dim), "bfloat16"),
        positions: Tensor((pool,), "int32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
        tail: Tensor((pool, 3, dim), "bfloat16"),
    ) -> Tensor((pool, 3, dim), "bfloat16"):
        with T.Kernel(slots, threads=128) as slot:
            request = mapping[slot]
            if request >= 0:
                start = positions[request]
                total = start + lengths[slot]
                count = total % ratio
                if count != 0:
                    old_start = start - start % ratio
                    first = total - count
                    for j in T.Parallel(dim):
                        v0 = T.alloc_var("bfloat16")
                        v1 = T.alloc_var("bfloat16")
                        v2 = T.alloc_var("bfloat16")
                        v0 = 0
                        v1 = 0
                        v2 = 0
                        for part in T.serial(ratio - 1):
                            if part < count:
                                absolute = first + part
                                value = T.alloc_var("bfloat16")
                                if absolute >= start:
                                    value = key[slot * chunk + absolute - start, j]
                                else:
                                    value = tail[request, absolute - old_start, j]
                                if part == 0:
                                    v0 = value
                                elif part == 1:
                                    v1 = value
                                else:
                                    v2 = value
                        tail[request, 0, j] = v0
                        tail[request, 1, j] = v1
                        tail[request, 2, j] = v2
        return tail

    return compute


def qsa_select(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool, groups, ratio, budget, dim = (
        p[n] for n in ("slots", "chunk", "pool", "groups", "ratio", "budget", "dim")
    )
    rows = slots * chunk
    group_budget = budget // ratio

    @kernel
    def compute(
        query: Tensor((rows, 4, dim), "bfloat16"),
        compressed: Tensor((pool, groups, dim), "bfloat16"),
        positions: Tensor((rows,), "int32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
    ) -> Tensor((rows, budget + ratio - 1), "int32"):
        indices = output((rows, budget + ratio - 1), "int32")
        with T.Kernel(rows, threads=1024) as row:
            tx = T.get_thread_binding()
            slot = row // chunk
            request = mapping[slot]
            local = row % chunk
            if (request >= 0) & (local < lengths[slot]):
                position = positions[row]
                complete = (position + 1) // ratio
                tail = position + 1 - complete * ratio
                if complete <= group_budget:
                    for group in T.Parallel(group_budget):
                        for part in T.serial(ratio):
                            indices[row, group * ratio + part] = (
                                group * ratio + part if group < complete else -1
                            )
                    for part in T.Parallel(ratio - 1):
                        indices[row, budget + part] = (
                            complete * ratio + part if part < tail else -1
                        )
                else:
                    # The canonical workload only exceeds the budget by a few
                    # groups. Exclude the lowest-scoring groups, preserving the
                    # exact top-k set without a full vocabulary sort.
                    scores = T.alloc_shared((1024,), "float32")
                    # Four threads cooperate on one group: each owns one
                    # indexer head, then a two-step shuffle sums the heads.
                    for wave in T.serial(T.ceildiv(complete, 256)):
                        group = wave * 256 + tx // 4
                        head = tx % 4
                        value = T.alloc_var("float32")
                        value = 0
                        if group < complete:
                            for j in T.serial(dim):
                                value += T.max(
                                    T.cast(query[row, head, j], "float32")
                                    * T.cast(
                                        compressed[request, group, j],
                                        "float32",
                                    ),
                                    0,
                                )
                        value += T.shfl_down(value, 2)
                        value += T.shfl_down(value, 1)
                        if (group < complete) & (head == 0):
                            scores[group] = value / T.sqrt(T.float32(dim))
                    for group in T.Parallel(group_budget):
                        for part in T.serial(ratio):
                            indices[row, group * ratio + part] = -1
                    T.sync_threads()
                    if tx == 0:
                        excluded = complete - group_budget
                        for _ in T.serial(excluded):
                            best = T.alloc_var("int32")
                            best = -1
                            best_score = T.alloc_var("float32")
                            best_score = T.float32(1e30)
                            for group in T.serial(complete):
                                if (scores[group] < best_score) & (scores[group] >= 0):
                                    best = group
                                    best_score = scores[group]
                            if best >= 0:
                                scores[best] = -1
                        written = T.alloc_var("int32")
                        written = 0
                        for group in T.serial(complete):
                            if scores[group] >= 0:
                                for part in T.serial(ratio):
                                    indices[row, written * ratio + part] = (
                                        group * ratio + part
                                    )
                                written += 1
                        for part in T.serial(ratio - 1):
                            indices[row, budget + part] = (
                                complete * ratio + part if part < tail else -1
                            )
            else:
                for part in T.Parallel(budget + ratio - 1):
                    indices[row, part] = -1
        return indices

    return compute


def qsa_attention(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool, capacity, selected = (
        p["slots"],
        p["chunk"],
        p["pool"],
        p["capacity"],
        p["selected"],
    )
    rows = slots * chunk
    d, group = 256, 8
    tile_tokens = p.get("tile_tokens", 64)
    qrows = p.get("qrows", 16)
    threads = p.get("threads", 256)
    policy = T.GemmWarpPolicy.Square

    @kernel
    def compute(
        q: Tensor((rows, 16, d), "bfloat16"),
        kc: Tensor((pool, 2, capacity, d), "bfloat16"),
        vc: Tensor((pool, 2, capacity, d), "bfloat16"),
        indices: Tensor((rows, selected), "int32"),
        projection: Tensor((rows, 8192), "float32"),
        mapping: Tensor((slots,), "int32"),
    ) -> Tensor((rows, 4096), "bfloat16"):
        out = output((rows, 4096), "bfloat16")
        with T.Kernel(rows, 2, threads=threads) as (row, head):
            request = mapping[row // chunk]
            query = T.alloc_shared((qrows, d), "bfloat16")
            key = T.alloc_shared((tile_tokens, d), "bfloat16")
            value = T.alloc_shared((tile_tokens, d), "bfloat16")
            prob = T.alloc_shared((qrows, tile_tokens), "bfloat16")
            scores = T.alloc_fragment((qrows, tile_tokens), "float32")
            result = T.alloc_fragment((qrows, d), "float32")
            maximum = T.alloc_fragment((qrows,), "float32")
            previous = T.alloc_fragment((qrows,), "float32")
            factor = T.alloc_fragment((qrows,), "float32")
            normalizer = T.alloc_fragment((qrows,), "float32")
            total = T.alloc_fragment((qrows,), "float32")
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            for i, j in T.Parallel(qrows, d):
                query[i, j] = T.if_then_else(
                    i < group,
                    q[row, head * group + T.min(i, group - 1), j],
                    0,
                )
            for tile in T.serial(T.ceildiv(selected, tile_tokens)):
                for i, j in T.Parallel(tile_tokens, d):
                    index = T.if_then_else(
                        tile * tile_tokens + i < selected,
                        indices[row, T.min(tile * tile_tokens + i, selected - 1)],
                        -1,
                    )
                    valid = (index >= 0) & (index < capacity) & (request >= 0)
                    key[i, j] = T.if_then_else(
                        valid, kc[T.max(request, 0), head, T.max(index, 0), j], 0
                    )
                    value[i, j] = T.if_then_else(
                        valid, vc[T.max(request, 0), head, T.max(index, 0), j], 0
                    )
                T.gemm(
                    query,
                    key,
                    scores,
                    transpose_B=True,
                    clear_accum=True,
                    policy=policy,
                )
                T.copy(maximum, previous)
                for i, j in T.Parallel(qrows, tile_tokens):
                    index = T.if_then_else(
                        tile * tile_tokens + j < selected,
                        indices[row, T.min(tile * tile_tokens + j, selected - 1)],
                        -1,
                    )
                    valid = (index >= 0) & (index < capacity) & (request >= 0)
                    scores[i, j] = T.if_then_else(
                        valid, scores[i, j] / 16, -T.infinity("float32")
                    )
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(qrows):
                    factor[i] = T.if_then_else(
                        T.isfinite(previous[i]),
                        T.exp(previous[i] - maximum[i]),
                        0,
                    )
                    normalizer[i] = normalizer[i] * factor[i]
                for i, j in T.Parallel(qrows, tile_tokens):
                    scores[i, j] = T.if_then_else(
                        T.isfinite(maximum[i]),
                        T.exp(scores[i, j] - maximum[i]),
                        0,
                    )
                T.reduce_sum(scores, total, dim=1)
                for i in T.Parallel(qrows):
                    normalizer[i] = normalizer[i] + total[i]
                for i, j in T.Parallel(qrows, d):
                    result[i, j] = result[i, j] * factor[i]
                T.copy(scores, prob)
                T.gemm(prob, value, result, policy=policy)
            for i, j in T.Parallel(qrows, d):
                if i < group:
                    gate = T.cast(
                        T.cast(
                            projection[row, (head * group + i) * 512 + d + j],
                            "bfloat16",
                        ),
                        "float32",
                    )
                    value_out = T.cast(
                        T.cast(
                            T.if_then_else(
                                normalizer[i] > 0,
                                result[i, j] / normalizer[i],
                                0,
                            ),
                            "bfloat16",
                        ),
                        "float32",
                    )
                    out[row, (head * group + i) * d + j] = T.cast(
                        value_out / (1 + T.exp(-gate)), "bfloat16"
                    )
        return out

    return compute


def qsa_attention_nvfp4(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    from akas.quantization.kv import get

    slots, chunk, pool, capacity, selected = (
        p["slots"],
        p["chunk"],
        p["pool"],
        p["capacity"],
        p["selected"],
    )
    rows = slots * chunk
    d, group = 256, 8
    tile_tokens = p.get("tile_tokens", 64)
    qrows = p.get("qrows", 16)
    threads = p.get("threads", 256)
    policy = T.GemmWarpPolicy.Square
    codec = get("nvfp4").bind((pool, 2, capacity, d), provider="cuda")
    from akas.quantization.kv.nvfp4.kernel import macros

    _, e2m1_decode, _ = macros()
    payload, scales = codec.storage.buffers

    @kernel
    def compute(
        q: Tensor((rows, 16, d), "bfloat16"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(scales.shape, scales.dtype),
        vs: Tensor(scales.shape, scales.dtype),
        indices: Tensor((rows, selected), "int32"),
        projection: Tensor((rows, 8192), "float32"),
        mapping: Tensor((slots,), "int32"),
    ) -> Tensor((rows, 4096), "bfloat16"):
        out = output((rows, 4096), "bfloat16")
        with T.Kernel(rows, 2, threads=threads) as (row, head):
            request = mapping[row // chunk]
            query = T.alloc_shared((qrows, d), "bfloat16")
            key = T.alloc_shared((tile_tokens, d), "bfloat16")
            value = T.alloc_shared((tile_tokens, d), "bfloat16")
            key_scales = T.alloc_shared((tile_tokens, d // 16), "float32")
            value_scales = T.alloc_shared((tile_tokens, d // 16), "float32")
            valid_indices = T.alloc_shared((tile_tokens,), "int32")
            prob = T.alloc_shared((qrows, tile_tokens), "bfloat16")
            scores = T.alloc_fragment((qrows, tile_tokens), "float32")
            result = T.alloc_fragment((qrows, d), "float32")
            maximum = T.alloc_fragment((qrows,), "float32")
            previous = T.alloc_fragment((qrows,), "float32")
            factor = T.alloc_fragment((qrows,), "float32")
            normalizer = T.alloc_fragment((qrows,), "float32")
            total = T.alloc_fragment((qrows,), "float32")
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            for i, j in T.Parallel(qrows, d):
                query[i, j] = T.if_then_else(
                    i < group,
                    q[row, head * group + T.min(i, group - 1), j],
                    0,
                )
            for tile in T.serial(T.ceildiv(selected, tile_tokens)):
                for i, block in T.Parallel(tile_tokens, d // 16):
                    index = T.if_then_else(
                        tile * tile_tokens + i < selected,
                        indices[row, T.min(tile * tile_tokens + i, selected - 1)],
                        -1,
                    )
                    valid = (index >= 0) & (index < capacity) & (request >= 0)
                    if block == 0:
                        valid_indices[i] = T.if_then_else(valid, index, -1)
                    key_scales[i, block] = T.if_then_else(
                        valid,
                        T.call_extern(
                            "float32",
                            "tensor_decode_e4m3",
                            T.cast(
                                ks[
                                    T.max(request, 0),
                                    head,
                                    T.max(index, 0),
                                    block,
                                ],
                                "uint32",
                            ),
                        ),
                        0,
                    )
                    value_scales[i, block] = T.if_then_else(
                        valid,
                        T.call_extern(
                            "float32",
                            "tensor_decode_e4m3",
                            T.cast(
                                vs[
                                    T.max(request, 0),
                                    head,
                                    T.max(index, 0),
                                    block,
                                ],
                                "uint32",
                            ),
                        ),
                        0,
                    )
                T.sync_threads()
                for i, block, pair in T.Parallel(tile_tokens, d // 16, 8):
                    index = valid_indices[i]
                    key_byte = T.cast(
                        kc[
                            T.max(request, 0),
                            head,
                            T.max(index, 0),
                            block * 8 + pair,
                        ],
                        "int32",
                    )
                    value_byte = T.cast(
                        vc[
                            T.max(request, 0),
                            head,
                            T.max(index, 0),
                            block * 8 + pair,
                        ],
                        "int32",
                    )
                    key[i, block * 16 + pair * 2] = T.if_then_else(
                        index >= 0,
                        e2m1_decode(key_byte & 15) * key_scales[i, block],
                        0,
                    )
                    key[i, block * 16 + pair * 2 + 1] = T.if_then_else(
                        index >= 0,
                        e2m1_decode((key_byte >> 4) & 15) * key_scales[i, block],
                        0,
                    )
                    value[i, block * 16 + pair * 2] = T.if_then_else(
                        index >= 0,
                        e2m1_decode(value_byte & 15) * value_scales[i, block],
                        0,
                    )
                    value[i, block * 16 + pair * 2 + 1] = T.if_then_else(
                        index >= 0,
                        e2m1_decode((value_byte >> 4) & 15) * value_scales[i, block],
                        0,
                    )
                T.sync_threads()
                T.gemm(
                    query,
                    key,
                    scores,
                    transpose_B=True,
                    clear_accum=True,
                    policy=policy,
                )
                T.copy(maximum, previous)
                for i, j in T.Parallel(qrows, tile_tokens):
                    index = T.if_then_else(
                        tile * tile_tokens + j < selected,
                        indices[row, T.min(tile * tile_tokens + j, selected - 1)],
                        -1,
                    )
                    valid = (index >= 0) & (index < capacity) & (request >= 0)
                    scores[i, j] = T.if_then_else(
                        valid, scores[i, j] / 16, -T.infinity("float32")
                    )
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(qrows):
                    factor[i] = T.if_then_else(
                        T.isfinite(previous[i]),
                        T.exp(previous[i] - maximum[i]),
                        0,
                    )
                    normalizer[i] = normalizer[i] * factor[i]
                for i, j in T.Parallel(qrows, tile_tokens):
                    scores[i, j] = T.if_then_else(
                        T.isfinite(maximum[i]),
                        T.exp(scores[i, j] - maximum[i]),
                        0,
                    )
                T.reduce_sum(scores, total, dim=1)
                for i in T.Parallel(qrows):
                    normalizer[i] = normalizer[i] + total[i]
                for i, j in T.Parallel(qrows, d):
                    result[i, j] = result[i, j] * factor[i]
                T.copy(scores, prob)
                T.gemm(prob, value, result, policy=policy)
            for i, j in T.Parallel(qrows, d):
                if i < group:
                    gate = T.cast(
                        T.cast(
                            projection[row, (head * group + i) * 512 + d + j],
                            "bfloat16",
                        ),
                        "float32",
                    )
                    value_out = T.cast(
                        T.cast(
                            T.if_then_else(
                                normalizer[i] > 0,
                                result[i, j] / normalizer[i],
                                0,
                            ),
                            "bfloat16",
                        ),
                        "float32",
                    )
                    out[row, (head * group + i) * d + j] = T.cast(
                        value_out / (1 + T.exp(-gate)), "bfloat16"
                    )
        return out

    return compute


def gather_position(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, pool = (p[n] for n in ("r", "pool"))

    @kernel
    def compute(
        positions: Tensor((pool,), "int32"),
        mapping: Tensor((rows,), "int32"),
    ) -> Tensor((rows,), "int32"):
        out = output((rows,), "int32")
        with T.Kernel(rows, threads=1) as row:
            request = mapping[row]
            out[row] = T.if_then_else(request >= 0, positions[request], 0)
        return out

    return compute


def silu_scale(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, width, scale = (p[n] for n in ("r", "width", "scale"))
    input_width = p.get("input_width", width)
    input_offset = p.get("input_offset", 0)

    @kernel
    def compute(
        x: Tensor((rows, input_width), "float32"),
    ) -> Tensor((rows, width), "bfloat16"):
        out = output((rows, width), "bfloat16")
        with T.Kernel(rows, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < width:
                    value = (
                        T.cast(
                            T.cast(x[row, input_offset + column], "bfloat16"),
                            "float32",
                        )
                        * scale
                    )
                    out[row, column] = T.cast(value / (1 + T.exp(-value)), "bfloat16")
        return out

    return compute


def hyper_repeat(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, width, count = (p[n] for n in ("r", "width", "count"))

    @kernel
    def compute(
        x: Tensor((rows, width), "bfloat16"),
    ) -> Tensor((rows, count * width), "bfloat16"):
        out = output((rows, count * width), "bfloat16")
        with T.Kernel(rows, T.ceildiv(count * width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < count * width:
                    out[row, column] = x[row, column % width]
        return out

    return compute


def qwen4_gdn_scan(spec: KernelSpec, schedule: Mapping[str, object]):
    """Prefill GDN scan with explicit request mapping for Blackwell codegen."""
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk, pool = (p[n] for n in ("slots", "chunk", "pool"))
    heads, key, value = (p[n] for n in ("heads", "key", "value"))
    rows = slots * chunk
    tile = p.get("value_tile", 32)
    state_dtype = p.get("state_dtype", "float32")

    @kernel
    def compute(
        q: Tensor((rows, heads, key), "float32"),
        k: Tensor((rows, heads, key), "float32"),
        v: Tensor((rows, heads, value), "float32"),
        g: Tensor((rows, heads), "float32"),
        beta: Tensor((rows, heads), "float32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
        state: Tensor((pool, heads, value, key), state_dtype),
    ) -> tuple[
        Tensor((pool, heads, value, key), state_dtype),
        Tensor((rows, heads, value), "float32"),
    ]:
        out = output((rows, heads, value), "float32")
        with T.Kernel(slots, heads, value // tile, threads=128) as (slot, head, part):
            request = mapping[slot]
            if (request >= 0) & (request < pool):
                matrix = T.alloc_fragment((tile, key), "float32")
                prediction = T.alloc_fragment((tile, key), "float32")
                inner = T.alloc_fragment((tile,), "float32")
                result = T.alloc_fragment((tile,), "float32")
                qq = T.alloc_shared((key,), "float32")
                kk = T.alloc_shared((key,), "float32")
                T.copy(
                    state[request, head, part * tile : (part + 1) * tile, :],
                    matrix,
                )
                for t in T.serial(chunk):
                    row = slot * chunk + t
                    if t < lengths[slot]:
                        for j in T.Parallel(key):
                            qq[j] = q[row, head, j]
                            kk[j] = k[row, head, j]
                        for i, j in T.Parallel(tile, key):
                            matrix[i, j] *= T.exp(g[row, head])
                            prediction[i, j] = matrix[i, j] * kk[j]
                        T.reduce_sum(prediction, inner, dim=1)
                        for i, j in T.Parallel(tile, key):
                            matrix[i, j] += (
                                kk[j]
                                * beta[row, head]
                                * (v[row, head, part * tile + i] - inner[i])
                            )
                            prediction[i, j] = matrix[i, j] * qq[j]
                        T.reduce_sum(prediction, result, dim=1)
                        for i in T.Parallel(tile):
                            out[row, head, part * tile + i] = result[i]
                    else:
                        for i in T.Parallel(tile):
                            out[row, head, part * tile + i] = 0
                T.copy(
                    matrix,
                    state[request, head, part * tile : (part + 1) * tile, :],
                )
            else:
                for t in T.serial(chunk):
                    row = slot * chunk + t
                    for i in T.Parallel(tile):
                        out[row, head, part * tile + i] = 0
        return state, out

    return compute


def qwen4_gdn_norm(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, heads, dim, eps = (p[n] for n in ("r", "heads", "d", "eps"))

    @kernel
    def compute(
        x: Tensor((rows, heads, dim), "float32"),
        z: Tensor((rows, heads * dim), "float32"),
        w: Tensor((dim,), "float32"),
    ) -> Tensor((rows, heads * dim), "bfloat16"):
        out = output((rows, heads * dim), "bfloat16")
        with T.Kernel(rows, heads, threads=128) as (row, head):
            values = T.alloc_fragment((dim,), "float32")
            squares = T.alloc_fragment((dim,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(dim):
                values[j] = T.cast(T.cast(x[row, head, j], "bfloat16"), "float32")
                squares[j] = values[j] * values[j]
            T.reduce_sum(squares, total, dim=0)
            for j in T.Parallel(dim):
                gate = T.cast(T.cast(z[row, head * dim + j], "bfloat16"), "float32")
                weighted = T.cast(
                    T.cast(
                        values[j] * T.rsqrt(total[0] / dim + eps),
                        "bfloat16",
                    )
                    * w[j],
                    "bfloat16",
                )
                out[row, head * dim + j] = T.cast(weighted, "float32") / (
                    1 + T.exp(-gate)
                )
        return out

    return compute


def round_bf16(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, width = (p[n] for n in ("r", "width"))

    @kernel
    def compute(
        x: Tensor((rows, width), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < width:
                    out[row, column] = T.cast(
                        T.cast(x[row, column], "bfloat16"), "float32"
                    )
        return out

    return compute
