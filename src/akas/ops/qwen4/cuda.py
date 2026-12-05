"""CUDA specializations and shared bindings for Qwen4 operations."""

from akas.kernels.kernel import Tensor, kernel, output

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "cuda")


def hyper_project_mix(spec, schedule):
    """Keep the low-rank up-projection and its sigmoid reduction in one CTA."""
    import tilelang.language as T

    rows, width, branches, depth = (
        spec.parameters[name] for name in ("r", "width", "count", "k")
    )
    m, n, k = schedule.get("tile", (32, 32, 64))
    stages = schedule.get("stages", 2)
    if width % n or depth % k:
        raise ValueError("hyper-connection projection requires full channel tiles")

    @kernel
    def compute(
        normed: Tensor((rows, branches * width), "bfloat16"),
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((branches * width, depth), "bfloat16"),
    ) -> Tensor((rows, width), "bfloat16"):
        out = output((rows, width), "bfloat16")
        with T.Kernel(width // n, T.ceildiv(rows, m), threads=128) as (column, row):
            T.use_swizzle(8)
            lhs = T.alloc_shared((m, k), "bfloat16")
            rhs = T.alloc_shared((branches * n, k), "bfloat16")
            accum = T.alloc_fragment((m, branches * n), "float32")
            T.clear(accum)
            for block in T.Pipelined(depth // k, num_stages=stages):
                T.copy(x[row * m : row * m + m, block * k : block * k + k], lhs)
                for branch in T.unroll(branches):
                    first = branch * width + column * n
                    T.copy(
                        w[first : first + n, block * k : block * k + k],
                        rhs[branch * n : (branch + 1) * n, :],
                    )
                T.gemm(lhs, rhs, accum, transpose_B=True)
            gate = T.alloc_shared((m, branches * n), "float32")
            T.copy(accum, gate)
            for i, j in T.Parallel(m, n):
                if row * m + i < rows:
                    total = T.alloc_var("float32")
                    total = 0
                    for branch in T.unroll(branches):
                        rounded = T.cast(
                            T.cast(gate[i, branch * n + j], "bfloat16"), "float32"
                        )
                        value = T.cast(
                            normed[row * m + i, branch * width + column * n + j],
                            "float32",
                        )
                        branch_gate = T.cast(1 / (1 + T.exp(-rounded)), "bfloat16")
                        total += T.cast(
                            T.cast(
                                value * T.cast(branch_gate, "float32"),
                                "bfloat16",
                            ),
                            "float32",
                        )
                    out[row * m + i, column * n + j] = total / branches
        return out

    return compute


def hyper_project_mix_gemv(spec, schedule):
    """Reuse each input vector across the four branches in small decode batches."""
    import tilelang.language as T

    rows, width, branches, depth = (
        spec.parameters[name] for name in ("r", "width", "count", "k")
    )
    threads = schedule.get("threads", 128)
    vector = schedule.get("vector", 4)
    if threads not in (64, 128, 256) or vector not in (4, 8) or depth % (32 * vector):
        raise ValueError("unsupported small-batch hyper-projection schedule")
    warps = threads // 32
    panel = 32 * vector

    @kernel
    def compute(
        normed: Tensor((rows, branches * width), "bfloat16"),
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((branches * width, depth), "bfloat16"),
    ) -> Tensor((rows, width), "bfloat16"):
        out = output((rows, width), "bfloat16")
        with T.Kernel(T.ceildiv(width, warps), threads=threads) as tile:
            thread = T.get_thread_binding()
            lane = thread % 32
            column = tile * warps + thread // 32
            if column < width:
                accum = T.alloc_local((branches, rows, vector), "float32")
                activations = T.alloc_local((rows, vector), "bfloat16")
                weights = T.alloc_local((vector,), "bfloat16")
                T.clear(accum)
                for block in T.serial(depth // panel):
                    offset = block * panel + lane * vector
                    for row in T.unroll(rows):
                        for j in T.vectorized(vector):
                            activations[row, j] = x[row, offset + j]
                    for branch in T.unroll(branches):
                        for j in T.vectorized(vector):
                            weights[j] = w[branch * width + column, offset + j]
                        for row in T.unroll(rows):
                            for j in T.unroll(vector):
                                accum[branch, row, j] = T.ieee_fmaf(
                                    T.cast(activations[row, j], "float32"),
                                    T.cast(weights[j], "float32"),
                                    accum[branch, row, j],
                                )
                for row in T.unroll(rows):
                    mixed = T.alloc_var("float32")
                    mixed = 0
                    for branch in T.unroll(branches):
                        dot = T.alloc_var("float32")
                        dot = 0
                        for j in T.unroll(vector):
                            dot += accum[branch, row, j]
                        for shift in T.unroll(5):
                            dot += T.shfl_down(dot, 16 >> shift)
                        if lane == 0:
                            rounded = T.cast(T.cast(dot, "bfloat16"), "float32")
                            value = T.cast(
                                normed[row, branch * width + column], "float32"
                            )
                            gate = T.cast(1 / (1 + T.exp(-rounded)), "bfloat16")
                            mixed += T.cast(
                                T.cast(value * T.cast(gate, "float32"), "bfloat16"),
                                "float32",
                            )
                    if lane == 0:
                        out[row, column] = mixed / branches
        return out

    return compute


def hyper_update_norm(spec, schedule):
    """Normalize the updated BF16 residual before storing it to global memory."""
    import tilelang.language as T

    p = spec.parameters
    rows, width, branches, injection_width, offset, eps = (
        p[name]
        for name in (
            "r",
            "width",
            "count",
            "injection_width",
            "injection_offset",
            "eps",
        )
    )
    threads = schedule.get("threads", 128)

    @kernel
    def compute(
        hyper: Tensor((rows, branches * width), "bfloat16"),
        block: Tensor((rows, width), "float32"),
        injection: Tensor((rows, injection_width), "float32"),
        w: Tensor((branches * width,), "bfloat16"),
    ) -> tuple[
        Tensor((rows, branches * width), "bfloat16"),
        Tensor((rows, branches * width), "bfloat16"),
    ]:
        out = output((rows, branches * width), "bfloat16")
        normed = output((rows, branches * width), "bfloat16")
        with T.Kernel(rows, branches, threads=threads) as (row, branch):
            values = T.alloc_fragment((width,), "float32")
            squares = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            gate = T.alloc_shared((1,), "bfloat16")
            if T.get_thread_binding() == 0:
                rounded = T.cast(
                    T.cast(injection[row, offset + branch], "bfloat16"), "float32"
                )
                gate[0] = T.cast(2 / (1 + T.exp(-rounded / 4)), "bfloat16")
            T.sync_threads()
            for j in T.Parallel(width):
                col = branch * width + j
                value = T.cast(T.cast(block[row, j], "bfloat16"), "float32")
                product = T.cast(value * T.cast(gate[0], "float32"), "bfloat16")
                residual = T.cast(hyper[row, col], "float32") + T.cast(
                    product, "float32"
                )
                rounded = T.cast(residual, "bfloat16")
                out[row, col] = rounded
                values[j] = rounded
                squares[j] = values[j] * values[j]
            T.reduce_sum(squares, total, dim=0)
            for j in T.Parallel(width):
                col = branch * width + j
                normed[row, col] = (
                    values[j]
                    * T.rsqrt(total[0] / width + eps)
                    * (1 + T.cast(w[col], "float32"))
                )
        return out, normed

    return compute


def parallel_ple_gate(spec, schedule):
    """Reduce one PLE group per CTA and preserve the gate's BF16 roundings."""
    import tilelang.language as T

    rows, groups, width, eps = (
        spec.parameters[name] for name in ("r", "groups", "width", "eps")
    )
    threads = schedule.get("threads", 128)
    if threads not in (64, 128, 256):
        raise ValueError("unsupported PLE thread count")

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
        with T.Kernel(groups, rows, threads=threads) as (group, row):
            keys = T.alloc_fragment((width,), "float32")
            queries = T.alloc_fragment((width,), "float32")
            key_terms = T.alloc_fragment((width,), "float32")
            query_terms = T.alloc_fragment((width,), "float32")
            key_norm = T.alloc_fragment((1,), "float32")
            query_norm = T.alloc_fragment((1,), "float32")
            product = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(width):
                col = group * width + j
                keys[j] = T.cast(key[row, col], "bfloat16")
                queries[j] = hyper[row, col]
                key_terms[j] = keys[j] * keys[j]
                query_terms[j] = queries[j] * queries[j]
            T.reduce_sum(key_terms, key_norm, dim=0)
            T.reduce_sum(query_terms, query_norm, dim=0)
            for j in T.Parallel(width):
                col = group * width + j
                normalized_key = T.cast(
                    keys[j]
                    * T.rsqrt(key_norm[0] / width + eps)
                    * (1 + T.cast(key_weight[col], "float32")),
                    "bfloat16",
                )
                normalized_query = T.cast(
                    queries[j]
                    * T.rsqrt(query_norm[0] / width + eps)
                    * (1 + T.cast(query_weight[col], "float32")),
                    "bfloat16",
                )
                product[j] = T.cast(
                    T.cast(normalized_key, "float32")
                    * T.cast(normalized_query, "float32"),
                    "bfloat16",
                )
            T.reduce_sum(product, total, dim=0)
            gate = T.cast(T.cast(total[0], "bfloat16"), "float32")
            scaled = T.cast(
                T.cast(gate / T.sqrt(T.float32(width)), "bfloat16"), "float32"
            )
            signed_root = (
                scaled
                / T.max(T.abs(scaled), T.float32(1e-30))
                * T.cast(
                    T.cast(T.sqrt(T.max(T.abs(scaled), T.float32(1e-6))), "bfloat16"),
                    "float32",
                )
            )
            scale = T.alloc_var("float32")
            scale = T.cast(T.cast(1 / (1 + T.exp(-signed_root)), "bfloat16"), "float32")
            for j in T.Parallel(width):
                rounded = T.cast(T.cast(value[row, j], "bfloat16"), "float32")
                keys[j] = T.cast(
                    T.call_extern("float32", "__fmul_rn", scale, rounded), "bfloat16"
                )
                gated[row, group * width + j] = keys[j]
                product[j] = keys[j] * keys[j]
            T.reduce_sum(product, total, dim=0)
            for j in T.Parallel(width):
                col = group * width + j
                conv_input[row, col] = T.cast(
                    keys[j]
                    * T.rsqrt(total[0] / width + eps)
                    * (1 + T.cast(conv_weight[col], "float32")),
                    "bfloat16",
                )
        return gated, conv_input

    return compute


def warp_gdn_scan(spec, schedule):
    """Keep each warp's GDN state rows in registers throughout prefill."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool = (p[name] for name in ("slots", "chunk", "pool"))
    heads, key, value = (p[name] for name in ("heads", "key", "value"))
    rows = slots * chunk
    rows_per_warp = schedule.get("rows_per_warp", 2)
    state_dtype = p.get("state_dtype", "float32")
    warps = 4
    if rows_per_warp not in (1, 2, 4):
        raise ValueError("unsupported GDN rows per warp")
    value_tile = rows_per_warp * warps
    if key % 32 or value % value_tile:
        raise ValueError("GDN scan requires complete warp tiles")
    keys_per_lane = key // 32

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
        with T.Kernel(value // value_tile, heads, slots, threads=warps * 32) as (
            tile,
            head,
            slot,
        ):
            thread = T.get_thread_binding()
            lane = thread % 32
            first_value = tile * value_tile + thread // 32 * rows_per_warp
            request = mapping[slot]
            length = T.if_then_else(
                (request >= 0) & (request < pool), T.min(lengths[slot], chunk), 0
            )
            if length > 0:
                matrix = T.alloc_local((rows_per_warp, keys_per_lane), "float32")
                queries = T.alloc_local((keys_per_lane,), "float32")
                keys = T.alloc_local((keys_per_lane,), "float32")
                for i in T.unroll(rows_per_warp):
                    for j in T.unroll(keys_per_lane):
                        matrix[i, j] = state[
                            request, head, first_value + i, j * 32 + lane
                        ]
                for t in T.serial(length):
                    row = slot * chunk + t
                    decay = T.exp(g[row, head])
                    update = beta[row, head]
                    for j in T.unroll(keys_per_lane):
                        queries[j] = q[row, head, j * 32 + lane]
                        keys[j] = k[row, head, j * 32 + lane]
                    for i in T.unroll(rows_per_warp):
                        prediction = T.alloc_var("float32")
                        prediction = 0
                        for j in T.unroll(keys_per_lane):
                            matrix[i, j] *= decay
                            prediction += matrix[i, j] * keys[j]
                        for step in T.unroll(5):
                            prediction += T.shfl_down(prediction, 16 >> step)
                        error = v[row, head, first_value + i] - T.shfl_sync(
                            prediction, 0
                        )
                        result = T.alloc_var("float32")
                        result = 0
                        for j in T.unroll(keys_per_lane):
                            matrix[i, j] += (keys[j] * update) * error
                            result += matrix[i, j] * queries[j]
                        for step in T.unroll(5):
                            result += T.shfl_down(result, 16 >> step)
                        if lane == 0:
                            out[row, head, first_value + i] = result
                for i in T.unroll(rows_per_warp):
                    for j in T.unroll(keys_per_lane):
                        state[request, head, first_value + i, j * 32 + lane] = matrix[
                            i, j
                        ]
            if lane == 0:
                for t in T.serial(T.max(length, 0), chunk):
                    for i in T.unroll(rows_per_warp):
                        out[slot * chunk + t, head, first_value + i] = 0
        return state, out

    return compute


def warp_gdn_scan_int8(spec, schedule):
    """Prefill GDN with INT8 state and one FP32 scale per value row."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool = (p[name] for name in ("slots", "chunk", "pool"))
    heads, key, value = (p[name] for name in ("heads", "key", "value"))
    rows = slots * chunk
    rows_per_warp = schedule.get("rows_per_warp", 2)
    warps = 4
    if rows_per_warp not in (1, 2, 4):
        raise ValueError("unsupported GDN rows per warp")
    value_tile = rows_per_warp * warps
    if key % 32 or value % value_tile:
        raise ValueError("GDN scan requires complete warp tiles")
    keys_per_lane = key // 32

    @kernel
    def compute(
        q: Tensor((rows, heads, key), "float32"),
        k: Tensor((rows, heads, key), "float32"),
        v: Tensor((rows, heads, value), "float32"),
        g: Tensor((rows, heads), "float32"),
        beta: Tensor((rows, heads), "float32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
        state: Tensor((pool, heads, value, key), "uint8"),
        state_scales: Tensor((pool, heads, value), "float32"),
    ) -> tuple[
        Tensor((pool, heads, value, key), "uint8"),
        Tensor((pool, heads, value), "float32"),
        Tensor((rows, heads, value), "float32"),
    ]:
        out = output((rows, heads, value), "float32")
        with T.Kernel(value // value_tile, heads, slots, threads=warps * 32) as (
            tile,
            head,
            slot,
        ):
            thread = T.get_thread_binding()
            lane = thread % 32
            first_value = tile * value_tile + thread // 32 * rows_per_warp
            request = mapping[slot]
            length = T.if_then_else(
                (request >= 0) & (request < pool), T.min(lengths[slot], chunk), 0
            )
            if length > 0:
                matrix = T.alloc_local((rows_per_warp, keys_per_lane), "float32")
                queries = T.alloc_local((keys_per_lane,), "float32")
                keys = T.alloc_local((keys_per_lane,), "float32")
                for i in T.unroll(rows_per_warp):
                    scale = state_scales[request, head, first_value + i]
                    for j in T.unroll(keys_per_lane):
                        matrix[i, j] = (
                            T.cast(
                                state[
                                    request,
                                    head,
                                    first_value + i,
                                    j * 32 + lane,
                                ],
                                "float32",
                            )
                            - 127.0
                        ) * scale
                for t in T.serial(length):
                    row = slot * chunk + t
                    decay = T.exp(g[row, head])
                    update = beta[row, head]
                    for j in T.unroll(keys_per_lane):
                        queries[j] = q[row, head, j * 32 + lane]
                        keys[j] = k[row, head, j * 32 + lane]
                    for i in T.unroll(rows_per_warp):
                        prediction = T.alloc_var("float32")
                        prediction = 0
                        for j in T.unroll(keys_per_lane):
                            matrix[i, j] *= decay
                            prediction += matrix[i, j] * keys[j]
                        for step in T.unroll(5):
                            prediction += T.shfl_down(prediction, 16 >> step)
                        error = v[row, head, first_value + i] - T.shfl_sync(
                            prediction, 0
                        )
                        result = T.alloc_var("float32")
                        result = 0
                        for j in T.unroll(keys_per_lane):
                            matrix[i, j] += (keys[j] * update) * error
                            result += matrix[i, j] * queries[j]
                        for step in T.unroll(5):
                            result += T.shfl_down(result, 16 >> step)
                        if lane == 0:
                            out[row, head, first_value + i] = result
                for i in T.unroll(rows_per_warp):
                    absmax = T.alloc_var("float32")
                    absmax = 0
                    for j in T.unroll(keys_per_lane):
                        absmax = T.max(absmax, T.abs(matrix[i, j]))
                    for step in T.unroll(5):
                        absmax = T.max(absmax, T.shfl_xor(absmax, 16 >> step))
                    scale = T.max(absmax, T.float32(1e-12)) / 127.0
                    if lane == 0:
                        state_scales[request, head, first_value + i] = scale
                    for j in T.unroll(keys_per_lane):
                        code = T.min(
                            T.max(T.round(matrix[i, j] / scale), -127.0), 127.0
                        )
                        state[
                            request,
                            head,
                            first_value + i,
                            j * 32 + lane,
                        ] = T.cast(code + 127.0, "uint8")
            if lane == 0:
                for t in T.serial(T.max(length, 0), chunk):
                    for i in T.unroll(rows_per_warp):
                        out[slot * chunk + t, head, first_value + i] = 0
        return state, state_scales, out

    return compute


def qsa_score(spec, schedule):
    """Score each compressed key with the sum of positive query-head dots."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool, groups, ratio, budget, dim = (
        p[n] for n in ("slots", "chunk", "pool", "groups", "ratio", "budget", "dim")
    )
    rows = slots * chunk
    tile = schedule.get("groups_per_block", 32)
    threads = schedule.get("threads", 128)
    query_tile = 16

    @kernel
    def compute(
        query: Tensor((rows, 4, dim), "bfloat16"),
        compressed: Tensor((pool, groups, dim), "bfloat16"),
        positions: Tensor((rows,), "int32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
    ) -> Tensor((rows, groups), "float32"):
        scores = output((rows, groups), "float32")
        with T.Kernel(T.ceildiv(groups, tile), rows, threads=threads) as (block, row):
            slot = row // chunk
            request = mapping[slot]
            complete = (positions[row] + 1) // ratio
            if (
                (request >= 0)
                & (request < pool)
                & (row % chunk < lengths[slot])
                & (complete > budget // ratio)
                & (block * tile < complete)
            ):
                q = T.alloc_shared((query_tile, dim), "bfloat16")
                k = T.alloc_shared((tile, dim), "bfloat16")
                dots = T.alloc_fragment((tile, query_tile), "float32")
                total = T.alloc_fragment((tile,), "float32")
                for i, j in T.Parallel(query_tile, dim):
                    q[i, j] = T.if_then_else(i < 4, query[row, i, j], 0)
                for i, j in T.Parallel(tile, dim):
                    group = block * tile + i
                    k[i, j] = T.if_then_else(
                        group < T.min(complete, groups),
                        compressed[request, group, j],
                        0,
                    )
                T.gemm(k, q, dots, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(tile, query_tile):
                    dots[i, j] = T.if_then_else(j < 4, T.max(dots[i, j], 0), 0)
                T.reduce_sum(dots, total, dim=1)
                for i in T.Parallel(tile):
                    group = block * tile + i
                    if group < groups:
                        scores[row, group] = total[i] / T.sqrt(T.float32(dim))
            else:
                for i in T.Parallel(tile):
                    group = block * tile + i
                    if group < groups:
                        scores[row, group] = 0
        return scores

    return compute


def qsa_select_scores(spec, schedule):
    """Radix-select the score threshold and compact groups in context order."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool, groups, ratio, budget = (
        p[n] for n in ("slots", "chunk", "pool", "groups", "ratio", "budget")
    )
    rows, kept = slots * chunk, budget // ratio
    threads = schedule.get("threads", 128)
    scan_width = min(1024, 1 << (groups - 1).bit_length())

    @kernel
    def compute(
        scores: Tensor((rows, groups), "float32"),
        positions: Tensor((rows,), "int32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
    ) -> Tensor((rows, budget + ratio - 1), "int32"):
        indices = output((rows, budget + ratio - 1), "int32")
        with T.Kernel(rows, threads=threads) as row:
            slot = row // chunk
            live = (
                (mapping[slot] >= 0)
                & (mapping[slot] < pool)
                & (row % chunk < lengths[slot])
            )
            complete = T.if_then_else(
                live, T.min((positions[row] + 1) // ratio, groups), 0
            )
            tail = T.if_then_else(live, (positions[row] + 1) % ratio, 0)
            if complete <= kept:
                for index in T.Parallel(budget):
                    indices[row, index] = T.if_then_else(
                        index < complete * ratio, index, -1
                    )
            else:
                histogram = T.alloc_shared((16,), "int32")
                threshold = T.alloc_shared((1,), "uint32")
                # The remaining rank is zero-based among scores with this prefix.
                rank = T.alloc_shared((1,), "int32")
                ties_to_keep = T.alloc_shared((1,), "int32")
                ties_before = T.alloc_shared((1,), "int32")
                kept_before = T.alloc_shared((1,), "int32")
                tied = T.alloc_shared((scan_width,), "int32")
                retained = T.alloc_shared((scan_width,), "int32")
                thread = T.get_thread_binding()
                if thread == 0:
                    threshold[0] = 0
                    rank[0] = complete - kept
                    ties_before[0] = 0
                    kept_before[0] = 0
                mask = T.alloc_var("uint32")
                mask = 0
                for digit in T.serial(8):
                    shift = 28 - digit * 4
                    for bucket in T.Parallel(16):
                        histogram[bucket] = 0
                    T.sync_threads()
                    for group in T.Parallel(groups):
                        if group < complete:
                            bits = T.reinterpret(scores[row, group], "uint32")
                            if (bits & mask) == threshold[0]:
                                T.atomic_add(histogram[(bits >> shift) & 15], 1)
                    T.sync_threads()
                    if thread == 0:
                        bucket = T.alloc_var("int32")
                        bucket = 0
                        for i in T.serial(16):
                            if (bucket == i) & (rank[0] >= histogram[i]):
                                rank[0] -= histogram[i]
                                bucket += 1
                        threshold[0] |= T.cast(bucket, "uint32") << shift
                        ties_to_keep[0] = histogram[bucket] - rank[0]
                    mask |= T.uint32(15) << shift
                    T.sync_threads()
                # Keep smaller group IDs when scores tie at the threshold.
                for block in T.serial(T.ceildiv(complete, scan_width)):
                    for i in T.Parallel(scan_width):
                        group = block * scan_width + i
                        tied[i] = T.if_then_else(
                            group < complete,
                            T.cast(
                                T.reinterpret(scores[row, group], "uint32")
                                == threshold[0],
                                "int32",
                            ),
                            0,
                        )
                    T.cumsum(tied)
                    for i in T.Parallel(scan_width):
                        group = block * scan_width + i
                        retained[i] = 0
                        if group < complete:
                            bits = T.reinterpret(scores[row, group], "uint32")
                            retained[i] = T.cast(
                                (bits > threshold[0])
                                | (
                                    (bits == threshold[0])
                                    & (ties_before[0] + tied[i] <= ties_to_keep[0])
                                ),
                                "int32",
                            )
                    T.cumsum(retained)
                    for i in T.Parallel(scan_width):
                        previous = T.if_then_else(i > 0, retained[i - 1], 0)
                        if retained[i] > previous:
                            offset = kept_before[0] + retained[i] - 1
                            for part in T.serial(ratio):
                                indices[row, offset * ratio + part] = (
                                    block * scan_width + i
                                ) * ratio + part
                    T.sync_threads()
                    if thread == 0:
                        ties_before[0] += tied[scan_width - 1]
                        kept_before[0] += retained[scan_width - 1]
                    T.sync_threads()
            for part in T.Parallel(ratio - 1):
                indices[row, budget + part] = T.if_then_else(
                    part < tail, complete * ratio + part, -1
                )
        return indices

    return compute


def qsa_partial(spec, schedule):
    """Process independent ranges of selected tokens with eight live heads."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool, capacity, selected, splits = (
        p[n] for n in ("slots", "chunk", "pool", "capacity", "selected", "splits")
    )
    rows, depth, group = slots * chunk, 256, 8
    tokens = schedule.get("tokens", 32)
    threads = tokens * 2
    span = (selected + splits - 1) // splits
    partial_shape = rows, 2, splits, group, depth
    stat_shape = rows, 2, splits, group, 2

    @kernel
    def compute(
        q: Tensor((rows, 16, depth), "bfloat16"),
        kc: Tensor((pool, 2, capacity, depth), "bfloat16"),
        vc: Tensor((pool, 2, capacity, depth), "bfloat16"),
        indices: Tensor((rows, selected), "int32"),
        mapping: Tensor((slots,), "int32"),
    ) -> tuple[Tensor(partial_shape, "float32"), Tensor(stat_shape, "float32")]:
        partial = output(partial_shape, "float32")
        stats = output(stat_shape, "float32")
        with T.Kernel(rows, 2, splits, threads=threads) as (row, head, split):
            request = mapping[row // chunk]
            query = T.alloc_shared((group, depth), "bfloat16")
            key = T.alloc_shared((tokens, depth), "bfloat16")
            value = T.alloc_shared((tokens, depth), "bfloat16")
            valid = T.alloc_shared((tokens,), "int32")
            probability = T.alloc_shared((tokens, group), "bfloat16")
            score = T.alloc_fragment((tokens, group), "float32")
            result = T.alloc_fragment((depth, group), "float32")
            maximum = T.alloc_fragment((group,), "float32")
            previous = T.alloc_fragment((group,), "float32")
            correction = T.alloc_fragment((group,), "float32")
            total = T.alloc_fragment((group,), "float32")
            normalizer = T.alloc_fragment((group,), "float32")
            T.fill(maximum, -T.infinity("float32"))
            T.clear(normalizer)
            T.clear(result)
            T.copy(q[row, head * group : (head + 1) * group, :], query)
            for tile in T.serial(T.ceildiv(span, tokens)):
                begin = split * span + tile * tokens
                end = T.min((split + 1) * span, selected)
                live = (request >= 0) & (request < pool)
                for i in T.Parallel(tokens):
                    index = T.if_then_else(
                        live & (begin + i < end), indices[row, begin + i], -1
                    )
                    valid[i] = T.if_then_else(index < capacity, index, -1)
                for i, j in T.Parallel(tokens, depth):
                    index = valid[i]
                    key[i, j] = T.if_then_else(
                        index >= 0, kc[T.max(request, 0), head, T.max(index, 0), j], 0
                    )
                    value[i, j] = T.if_then_else(
                        index >= 0, vc[T.max(request, 0), head, T.max(index, 0), j], 0
                    )
                T.gemm(key, query, score, transpose_B=True, clear_accum=True)
                T.copy(maximum, previous)
                for i, j in T.Parallel(tokens, group):
                    score[i, j] = T.if_then_else(
                        valid[i] >= 0, score[i, j] / 16, -T.infinity("float32")
                    )
                T.reduce_max(score, maximum, dim=0, clear=False)
                for j in T.Parallel(group):
                    correction[j] = T.if_then_else(
                        T.isfinite(previous[j]), T.exp(previous[j] - maximum[j]), 0
                    )
                    normalizer[j] *= correction[j]
                for i, j in T.Parallel(tokens, group):
                    score[i, j] = T.if_then_else(
                        T.isfinite(maximum[j]), T.exp(score[i, j] - maximum[j]), 0
                    )
                T.reduce_sum(score, total, dim=0)
                for j in T.Parallel(group):
                    normalizer[j] += total[j]
                for i, j in T.Parallel(depth, group):
                    result[i, j] = T.call_extern(
                        "float32", "__fmul_rn", result[i, j], correction[j]
                    )
                T.copy(score, probability)
                T.gemm(value, probability, result, transpose_A=True)
            for j, i in T.Parallel(group, depth):
                partial[row, head, split, j, i] = result[i, j]
            for j in T.Parallel(group):
                stats[row, head, split, j, 0] = T.if_then_else(
                    normalizer[j] > 0, maximum[j], 0
                )
                stats[row, head, split, j, 1] = normalizer[j]
        return partial, stats

    return compute


def qsa_partial_nvfp4(spec, schedule):
    """Split QSA decode over packed NVFP4 K/V caches."""
    import tilelang.language as T

    from akas.quantization.kv import get

    p = spec.parameters
    slots, chunk, pool, capacity, selected, splits = (
        p[n] for n in ("slots", "chunk", "pool", "capacity", "selected", "splits")
    )
    rows, depth, group = slots * chunk, 256, 8
    tokens = schedule.get("tokens", 32)
    threads = tokens * 2
    span = (selected + splits - 1) // splits
    partial_shape = rows, 2, splits, group, depth
    stat_shape = rows, 2, splits, group, 2
    codec = get("nvfp4").bind((pool, 2, capacity, depth), provider="cuda")
    from akas.quantization.kv.nvfp4.kernel import macros

    _, e2m1_decode, _ = macros()
    payload, scales = codec.storage.buffers

    @kernel
    def compute(
        q: Tensor((rows, 16, depth), "bfloat16"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(scales.shape, scales.dtype),
        vs: Tensor(scales.shape, scales.dtype),
        indices: Tensor((rows, selected), "int32"),
        mapping: Tensor((slots,), "int32"),
    ) -> tuple[Tensor(partial_shape, "float32"), Tensor(stat_shape, "float32")]:
        partial = output(partial_shape, "float32")
        stats = output(stat_shape, "float32")
        with T.Kernel(rows, 2, splits, threads=threads) as (row, head, split):
            request = mapping[row // chunk]
            query = T.alloc_shared((group, depth), "bfloat16")
            key = T.alloc_shared((tokens, depth), "bfloat16")
            value = T.alloc_shared((tokens, depth), "bfloat16")
            key_scales = T.alloc_shared((tokens, depth // 16), "float32")
            value_scales = T.alloc_shared((tokens, depth // 16), "float32")
            valid = T.alloc_shared((tokens,), "int32")
            probability = T.alloc_shared((tokens, group), "bfloat16")
            score = T.alloc_fragment((tokens, group), "float32")
            result = T.alloc_fragment((depth, group), "float32")
            maximum = T.alloc_fragment((group,), "float32")
            previous = T.alloc_fragment((group,), "float32")
            correction = T.alloc_fragment((group,), "float32")
            total = T.alloc_fragment((group,), "float32")
            normalizer = T.alloc_fragment((group,), "float32")
            T.fill(maximum, -T.infinity("float32"))
            T.clear(normalizer)
            T.clear(result)
            T.copy(q[row, head * group : (head + 1) * group, :], query)
            for tile in T.serial(T.ceildiv(span, tokens)):
                begin = split * span + tile * tokens
                end = T.min((split + 1) * span, selected)
                live = (request >= 0) & (request < pool)
                for i, block in T.Parallel(tokens, depth // 16):
                    index = T.if_then_else(
                        live & (begin + i < end), indices[row, begin + i], -1
                    )
                    index = T.if_then_else(index < capacity, index, -1)
                    if block == 0:
                        valid[i] = index
                    key_scales[i, block] = T.if_then_else(
                        index >= 0,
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
                        index >= 0,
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
                for i, block, pair in T.Parallel(tokens, depth // 16, 8):
                    index = valid[i]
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
                T.gemm(key, query, score, transpose_B=True, clear_accum=True)
                T.copy(maximum, previous)
                for i, j in T.Parallel(tokens, group):
                    score[i, j] = T.if_then_else(
                        valid[i] >= 0, score[i, j] / 16, -T.infinity("float32")
                    )
                T.reduce_max(score, maximum, dim=0, clear=False)
                for j in T.Parallel(group):
                    correction[j] = T.if_then_else(
                        T.isfinite(previous[j]), T.exp(previous[j] - maximum[j]), 0
                    )
                    normalizer[j] *= correction[j]
                for i, j in T.Parallel(tokens, group):
                    score[i, j] = T.if_then_else(
                        T.isfinite(maximum[j]), T.exp(score[i, j] - maximum[j]), 0
                    )
                T.reduce_sum(score, total, dim=0)
                for j in T.Parallel(group):
                    normalizer[j] += total[j]
                for i, j in T.Parallel(depth, group):
                    result[i, j] = T.call_extern(
                        "float32", "__fmul_rn", result[i, j], correction[j]
                    )
                T.copy(score, probability)
                T.gemm(value, probability, result, transpose_A=True)
            for j, i in T.Parallel(group, depth):
                partial[row, head, split, j, i] = result[i, j]
            for j in T.Parallel(group):
                stats[row, head, split, j, 0] = T.if_then_else(
                    normalizer[j] > 0, maximum[j], 0
                )
                stats[row, head, split, j, 1] = normalizer[j]
        return partial, stats

    return compute


def qsa_merge(spec, schedule):
    """Merge split softmax states before applying the BF16 sigmoid gate."""
    import tilelang.language as T

    p = spec.parameters
    rows, splits = p["slots"] * p["chunk"], p["splits"]
    depth, group = 256, 8
    partial_shape = rows, 2, splits, group, depth
    stat_shape = rows, 2, splits, group, 2

    @kernel
    def compute(
        partial: Tensor(partial_shape, "float32"),
        stats: Tensor(stat_shape, "float32"),
        projection: Tensor((rows, 8192), "float32"),
    ) -> Tensor((rows, 4096), "bfloat16"):
        out = output((rows, 4096), "bfloat16")
        with T.Kernel(rows, 16, threads=128) as (row, head):
            factors = T.alloc_shared((splits,), "float32")
            denominator = T.alloc_shared((1,), "float32")
            if T.get_thread_binding() == 0:
                maximum = T.alloc_var("float32")
                maximum = -T.infinity("float32")
                denominator[0] = 0
                for split in T.serial(splits):
                    if stats[row, head // group, split, head % group, 1] > 0:
                        maximum = T.max(
                            maximum, stats[row, head // group, split, head % group, 0]
                        )
                for split in T.serial(splits):
                    norm = stats[row, head // group, split, head % group, 1]
                    factors[split] = T.if_then_else(
                        norm > 0,
                        T.exp(
                            stats[row, head // group, split, head % group, 0] - maximum
                        ),
                        0,
                    )
                    denominator[0] += norm * factors[split]
            T.sync_threads()
            for j in T.Parallel(depth):
                total = T.alloc_var("float32")
                total = 0
                for split in T.serial(splits):
                    total += (
                        factors[split]
                        * partial[row, head // group, split, head % group, j]
                    )
                rounded = T.cast(
                    T.cast(
                        T.if_then_else(denominator[0] > 0, total / denominator[0], 0),
                        "bfloat16",
                    ),
                    "float32",
                )
                gate = T.cast(
                    T.cast(projection[row, head * depth * 2 + depth + j], "bfloat16"),
                    "float32",
                )
                out[row, head * depth + j] = T.cast(
                    rounded / (1 + T.exp(-gate)), "bfloat16"
                )
        return out

    return compute
