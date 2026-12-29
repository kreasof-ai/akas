"""CUDA specializations and shared bindings for gdn."""

from collections.abc import Mapping

from akas.kernels.kernel import Tensor, kernel, output
from akas.kernels.spec import KernelSpec

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple((choice for choice in _CHOICES if choice.provider == "cuda"))


def tiled_prefill_conv(spec, schedule):
    """Run independent causal convolution tiles with a single history writer."""
    import tilelang.language as T

    slots, chunk = (spec.parameters[name] for name in ("slots", "chunk"))
    commit = spec.parameters.get("commit", True)
    rows, channels = slots * chunk, 8192
    tokens = schedule.get("tokens", 16)
    columns = 128
    if type(tokens) is not int or tokens < 3:
        raise ValueError("prefill convolution tiles must span at least three tokens")

    @kernel
    def compute(
        x: Tensor((rows, channels), "float32"),
        w: Tensor((channels, 1, 4), "bfloat16"),
        lengths: Tensor((slots,), "int32"),
        state: Tensor((slots, channels, 3), "float32"),
    ) -> tuple[
        Tensor((slots, channels, 3), "float32"), Tensor((rows, channels), "float32")
    ]:
        out = output((rows, channels), "float32")
        with T.Kernel(
            channels // columns, T.ceildiv(chunk, tokens), slots, threads=columns
        ) as (
            column_tile,
            time_tile,
            slot,
        ):
            for lane in T.Parallel(columns):
                col = column_tile * columns + lane
                base = slot * chunk
                start = time_tile * tokens
                h0 = T.alloc_var("float32")
                h1 = T.alloc_var("float32")
                h2 = T.alloc_var("float32")
                if start < lengths[slot]:
                    if time_tile == 0:
                        h0 = state[slot, col, 0]
                        h1 = state[slot, col, 1]
                        h2 = state[slot, col, 2]
                    else:
                        h0 = T.cast(
                            T.cast(x[base + start - 3, col], "bfloat16"), "float32"
                        )
                        h1 = T.cast(
                            T.cast(x[base + start - 2, col], "bfloat16"), "float32"
                        )
                        h2 = T.cast(
                            T.cast(x[base + start - 1, col], "bfloat16"), "float32"
                        )
                else:
                    h0 = 0
                    h1 = 0
                    h2 = 0
                for t in T.serial(tokens):
                    token = start + t
                    if token < chunk:
                        if token < lengths[slot]:
                            current = T.cast(
                                T.cast(x[base + token, col], "bfloat16"), "float32"
                            )
                            value = T.alloc_var("float32")
                            value = current * T.cast(w[col, 0, 3], "float32")
                            value += h0 * T.cast(w[col, 0, 0], "float32")
                            value += h1 * T.cast(w[col, 0, 1], "float32")
                            value += h2 * T.cast(w[col, 0, 2], "float32")
                            out[base + token, col] = T.cast(
                                value / (1 + T.exp(-value)), "bfloat16"
                            )
                            h0 = h1
                            h1 = h2
                            h2 = current
                        else:
                            out[base + token, col] = 0
                # Only the first tile touches the history. For long inputs,
                # the final history is directly available in the projection.
                if commit and (time_tile == 0) and (lengths[slot] > 0):
                    if lengths[slot] > tokens:
                        end = base + T.min(lengths[slot], chunk)
                        h0 = T.cast(T.cast(x[end - 3, col], "bfloat16"), "float32")
                        h1 = T.cast(T.cast(x[end - 2, col], "bfloat16"), "float32")
                        h2 = T.cast(T.cast(x[end - 1, col], "bfloat16"), "float32")
                    state[slot, col, 0] = h0
                    state[slot, col, 1] = h1
                    state[slot, col, 2] = h2
        return state, out

    return compute


def conv_prepare(spec, schedule):
    """Four-tap convolution into the half-precision panels used by chunk_factors."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, heads, kh, d = (
        p[k] for k in ("slots", "chunk", "heads", "key_heads", "d")
    )
    rows, channels = slots * chunk, (heads + 2 * kh) * d
    tile = schedule.get("tokens", 8)
    dtype = "bfloat16" if p.get("compact") else "float32"
    if heads != 2 * kh or d != 128 or chunk % tile or tile < 4:
        raise ValueError("requires paired heads and whole convolution tiles")

    @kernel
    def compute(
        x: Tensor((rows, channels), dtype),
        w: Tensor((channels, 1, 4), "bfloat16"),
        lengths: Tensor((slots,), "int32"),
        a: Tensor((rows, heads), "float32"),
        b: Tensor((rows, heads), "float32"),
        dt: Tensor((heads,), "bfloat16"),
        A: Tensor((heads,), "float32"),
        state: Tensor((slots, channels, 3), "float32"),
    ) -> tuple[
        Tensor((slots, channels, 3), "float32"),
        Tensor((rows, heads, d), "float16"),
        Tensor((rows, heads, d), "float16"),
        Tensor((rows, heads, d), "float16"),
        Tensor((rows, heads), "float32"),
        Tensor((rows, heads), "float32"),
    ]:
        q = output((rows, heads, d), "float16")
        k = output((rows, heads, d), "float16")
        v = output((rows, heads, d), "float16")
        g = output((rows, heads), "float32")
        beta = output((rows, heads), "float32")
        with T.Kernel(channels // d, chunk // tile, slots, threads=128) as (
            h,
            block,
            slot,
        ):
            start = slot * chunk + block * tile
            conv = T.alloc_fragment((tile, d), "float32")
            squares = T.alloc_fragment((tile, d), "float32")
            norm = T.alloc_fragment((tile,), "float32")
            for j in T.Parallel(d):
                col = h * d + j
                past = T.alloc_local((3,), "float32")
                for i in T.unroll(3):
                    if block == 0:
                        past[i] = state[slot, col, i]
                    else:
                        past[i] = T.cast(x[start + i - 3, col], "bfloat16")
                for t in T.unroll(tile):
                    current = T.cast(T.cast(x[start + t, col], "bfloat16"), "float32")
                    value = T.alloc_var("float32")
                    value = current * T.cast(w[col, 0, 3], "float32")
                    for i in T.unroll(3):
                        value += past[i] * T.cast(w[col, 0, i], "float32")
                    conv[t, j] = T.if_then_else(
                        block * tile + t < lengths[slot],
                        T.cast(
                            T.cast(value / (1 + T.exp(-value)), "bfloat16"), "float32"
                        ),
                        0,
                    )
                    if block * tile + t < lengths[slot]:
                        past[0] = past[1]
                        past[1] = past[2]
                        past[2] = current
                if block == 0:
                    for i in T.unroll(3):
                        if lengths[slot] > tile:
                            state[slot, col, i] = T.cast(
                                x[
                                    slot * chunk + T.min(lengths[slot], chunk) - 3 + i,
                                    col,
                                ],
                                "bfloat16",
                            )
                        else:
                            state[slot, col, i] = past[i]
            if h < 2 * kh:
                for i, j in T.Parallel(tile, d):
                    squares[i, j] = conv[i, j] * conv[i, j]
                T.reduce_sum(squares, norm, dim=1)
                for i, j in T.Parallel(tile, d):
                    scaled = conv[i, j] * T.rsqrt(norm[i] + T.float32(1e-6))
                    for pair in T.unroll(2):
                        if h < kh:
                            q[start + i, h * 2 + pair, j] = scaled * d ** (-0.5)
                        else:
                            k[start + i, (h - kh) * 2 + pair, j] = scaled
            else:
                for i, j in T.Parallel(tile, d):
                    v[start + i, h - 2 * kh, j] = conv[i, j]
                for i in T.Parallel(tile):
                    head = h - 2 * kh
                    x0 = T.cast(
                        T.cast(a[start + i, head], "bfloat16"), "float32"
                    ) + T.cast(dt[head], "float32")
                    x1 = T.cast(T.cast(b[start + i, head], "bfloat16"), "float32")
                    g[start + i, head] = -T.exp(A[head]) * (
                        T.max(x0, 0) + T.log(1 + T.exp(-T.abs(x0)))
                    )
                    beta[start + i, head] = T.cast(1 / (1 + T.exp(-x1)), "bfloat16")
        return state, q, k, v, g, beta

    return compute


def warp_norm(spec, schedule):
    """Reduce one 128-channel BF16 head per warp, with adjacent heads per CTA."""
    import tilelang.language as T

    r, eps = spec.parameters["r"], spec.parameters["eps"]
    warps = schedule.get("warps", 4)
    if warps not in (2, 4, 8):
        raise ValueError("Expected 2, 4 or 8 warps")

    @kernel
    def compute(
        x: Tensor((r, 32, 128), "bfloat16"),
        z: Tensor((r, 4096), "bfloat16"),
        w: Tensor((128,), "float32"),
    ) -> Tensor((r, 4096), "bfloat16"):
        out = output((r, 4096), "bfloat16")
        with T.Kernel(32 // warps, r, threads=warps * 32) as (block, row):
            tx = T.get_thread_binding()
            head = block * warps + tx // 32
            lane = tx % 32
            vals = T.alloc_local((4,), "float32")
            gates = T.alloc_local((4,), "float32")
            total = T.alloc_var("float32")
            total = 0
            for i in T.unroll(4):
                j = lane + 32 * i
                vals[i] = T.cast(x[row, head, j], "float32")
                gates[i] = T.cast(z[row, head * 128 + j], "float32")
                total += vals[i] * vals[i]
            for shift in T.unroll(5):
                total += T.shfl_down(total, 16 >> shift)
            inv = T.rsqrt(T.shfl_sync(total, 0) / 128 + eps)
            for i in T.unroll(4):
                j = lane + 32 * i
                out[row, head * 128 + j] = (
                    vals[i] * inv * w[j] * gates[i] / (1 + T.exp(-gates[i]))
                )
        return out

    return compute


def chunk_factors(spec, schedule):
    """Form independent tile solves using the FlashQLA block factorization."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, heads, key, value, tile = (
        p[name] for name in ("slots", "chunk", "heads", "key", "value", "tile")
    )
    threads = schedule.get("threads", 128)
    blocked = tile == 32 and schedule.get("blocked_inverse", True)
    panel_dtype = p.get("panel_dtype", "float32")
    rows, tiles = slots * chunk, T.ceildiv(chunk, tile)
    blocks = slots, heads, tiles
    keys, values, square = (
        (*blocks, tile, key),
        (*blocks, tile, value),
        (*blocks, tile, tile),
    )

    @kernel
    def compute(
        q: Tensor((rows, heads, key), panel_dtype),
        k: Tensor((rows, heads, key), panel_dtype),
        v: Tensor((rows, heads, value), panel_dtype),
        g: Tensor((rows, heads), "float32"),
        beta: Tensor((rows, heads), "float32"),
        lengths: Tensor((slots,), "int32"),
    ) -> tuple[
        Tensor(keys, "float16"),
        Tensor(values, "float16"),
        Tensor(keys, "float16"),
        Tensor(keys, "float16"),
        Tensor(square, "float16"),
        Tensor(blocks, "float32"),
    ]:
        incoming_key = output(keys, "float16")
        delta_value = output(values, "float16")
        incoming_query = output(keys, "float16")
        outgoing_key = output(keys, "float16")
        causal = output(square, "float16")
        decay = output(blocks, "float32")
        with T.Kernel(tiles, heads, slots, threads=threads) as (block, head, slot):
            first = slot * chunk + block * tile
            length = T.max(0, T.min(T.min(lengths[slot], chunk) - block * tile, tile))
            query = T.alloc_shared((tile, key), "float16")
            keys_shared = T.alloc_shared((tile, key), "float16")
            weighted_key = T.alloc_shared((tile, key), "float16")
            weighted_value = T.alloc_shared((tile, value), "float16")
            prefix = T.alloc_shared((tile,), "float32")
            gate = T.alloc_shared((tile,), "float32")
            gram = T.alloc_fragment((tile, tile), "float32")
            qk = T.alloc_fragment((tile, tile), "float32")
            lower = T.alloc_shared((tile, tile), "float32")
            inv = T.alloc_shared((tile, tile), "float32")
            inv_half = T.alloc_shared((tile, tile), "float16")
            key_result = T.alloc_fragment((tile, key), "float32")
            value_result = T.alloc_fragment((tile, value), "float32")
            for i in T.Parallel(tile):
                prefix[i] = T.if_then_else(i < length, g[first + i, head], 0)
                gate[i] = T.if_then_else(i < length, beta[first + i, head], 0)
            T.cumsum(prefix)
            for i, j in T.Parallel(tile, key):
                query[i, j] = T.if_then_else(i < length, q[first + i, head, j], 0)
                keys_shared[i, j] = T.if_then_else(i < length, k[first + i, head, j], 0)
                weighted_key[i, j] = keys_shared[i, j] * gate[i] * T.exp(prefix[i])
                incoming_query[slot, head, block, i, j] = query[i, j] * T.exp(prefix[i])
                outgoing_key[slot, head, block, i, j] = keys_shared[i, j] * T.exp(
                    prefix[tile - 1] - prefix[i]
                )
            for i, j in T.Parallel(tile, value):
                weighted_value[i, j] = T.if_then_else(
                    i < length, v[first + i, head, j] * gate[i], 0
                )
            T.gemm(keys_shared, keys_shared, gram, transpose_B=True, clear_accum=True)
            T.gemm(query, keys_shared, qk, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(tile, tile):
                lower[i, j] = T.if_then_else(j < i, -gate[i] * gram[i, j], 0)
                causal[slot, head, block, i, j] = T.if_then_else(
                    j <= i, T.exp(prefix[i] - prefix[j]) * qk[i, j], 0
                )
            if blocked:
                # Invert the diagonal 16-token systems together. Only their
                # lower-left coupling remains: L11^-1 (-L10) L00^-1.
                coupling = T.alloc_shared((16, 16), "float32")
                product = T.alloc_fragment((16, 16), "float32")
                for i in T.unroll(16):
                    for block_part, j in T.Parallel(2, 16):
                        base = block_part * 16
                        entry = T.alloc_var("float32")
                        entry = T.if_then_else(i == j, 1.0, 0.0)
                        for previous in T.unroll(i):
                            entry += (
                                lower[base + i, base + previous]
                                * inv[base + previous, base + j]
                            )
                        inv[base + i, base + j] = entry
                T.clear(product)
                for inner in T.unroll(16):
                    for i, j in T.Parallel(16, 16):
                        product[i, j] += inv[16 + i, 16 + inner] * lower[16 + inner, j]
                T.copy(product, coupling)
                T.clear(product)
                for inner in T.unroll(16):
                    for i, j in T.Parallel(16, 16):
                        product[i, j] += coupling[i, inner] * inv[inner, j]
                for i, j in T.Parallel(16, 16):
                    inv[16 + i, j] = product[i, j]
                    inv[i, 16 + j] = 0
            else:
                for i in T.serial(tile):
                    for j in T.Parallel(tile):
                        entry = T.alloc_var("float32")
                        entry = T.if_then_else(i == j, 1.0, 0.0)
                        for previous in T.serial(i):
                            entry += lower[i, previous] * inv[previous, j]
                        inv[i, j] = entry
            # The decay-scaled system is a diagonal similarity transform of
            # the unscaled one. Only nonpositive log-decay differences enter.
            for i, j in T.Parallel(tile, tile):
                inv_half[i, j] = T.if_then_else(
                    j <= i, inv[i, j] * T.exp(prefix[i] - prefix[j]), 0
                )
            T.gemm(inv_half, weighted_key, key_result, clear_accum=True)
            T.gemm(inv_half, weighted_value, value_result, clear_accum=True)
            T.copy(key_result, incoming_key[slot, head, block, :, :])
            T.copy(value_result, delta_value[slot, head, block, :, :])
            if T.get_thread_binding() == 0:
                decay[slot, head, block] = T.exp(prefix[tile - 1])
        return incoming_key, delta_value, incoming_query, outgoing_key, causal, decay

    return compute


def chunk_recurrent(spec, schedule):
    """Carry FP32 state between token tiles and emit their causal results."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool, heads, key, value, tile = (
        p[name] for name in ("slots", "chunk", "pool", "heads", "key", "value", "tile")
    )
    threads = schedule.get("threads", 128)
    value_tile = schedule.get("value_tile", 32)
    stages = schedule.get("stages", 1)
    state_dtype = p.get("state_dtype", "float32")
    result_dtype = "bfloat16" if p.get("compact") else "float32"
    if value % value_tile:
        raise ValueError("GDN recurrent tile must divide the value dimension")
    rows, tiles = slots * chunk, T.ceildiv(chunk, tile)
    blocks = slots, heads, tiles
    keys, values, square = (
        (*blocks, tile, key),
        (*blocks, tile, value),
        (*blocks, tile, tile),
    )

    @kernel
    def compute(
        incoming_key: Tensor(keys, "float16"),
        delta_value: Tensor(values, "float16"),
        incoming_query: Tensor(keys, "float16"),
        outgoing_key: Tensor(keys, "float16"),
        causal: Tensor(square, "float16"),
        decay: Tensor(blocks, "float32"),
        mapping: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
        state: Tensor((pool, heads, value, key), state_dtype),
    ) -> tuple[
        Tensor((pool, heads, value, key), state_dtype),
        Tensor((rows, heads, value), result_dtype),
    ]:
        out = output((rows, heads, value), result_dtype)
        with T.Kernel(value // value_tile, heads, slots, threads=threads) as (
            part,
            head,
            slot,
        ):
            request = mapping[slot]
            offset = part * value_tile
            length = T.if_then_else(
                (request >= 0) & (request < pool),
                T.max(0, T.min(chunk, lengths[slot])),
                0,
            )
            if length > 0:
                matrix = T.alloc_fragment((value_tile, key), "float32")
                state_half = T.alloc_shared((value_tile, key), "float16")
                key_shared = T.alloc_shared((tile, key), "float16")
                query_shared = T.alloc_shared((tile, key), "float16")
                update_keys = T.alloc_shared((tile, key), "float16")
                delta = T.alloc_shared((tile, value_tile), "float16")
                scores = T.alloc_shared((tile, tile), "float16")
                error = T.alloc_fragment((tile, value_tile), "float32")
                result = T.alloc_fragment((tile, value_tile), "float32")
                T.copy(state[request, head, offset : offset + value_tile, :], matrix)
                for block in T.Pipelined(T.ceildiv(length, tile), num_stages=stages):
                    T.copy(matrix, state_half)
                    T.copy(incoming_key[slot, head, block, :, :], key_shared)
                    T.copy(incoming_query[slot, head, block, :, :], query_shared)
                    T.copy(outgoing_key[slot, head, block, :, :], update_keys)
                    T.copy(causal[slot, head, block, :, :], scores)
                    T.gemm(
                        key_shared,
                        state_half,
                        error,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.gemm(
                        query_shared,
                        state_half,
                        result,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    for i, j in T.Parallel(tile, value_tile):
                        delta[i, j] = (
                            delta_value[slot, head, block, i, offset + j] - error[i, j]
                        )
                    T.gemm(scores, delta, result)
                    for i, j in T.Parallel(tile, value_tile):
                        token = block * tile + i
                        if token < length:
                            out[slot * chunk + token, head, offset + j] = result[i, j]
                    for i, j in T.Parallel(value_tile, key):
                        matrix[i, j] = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            matrix[i, j],
                            decay[slot, head, block],
                        )
                    T.gemm(delta, update_keys, matrix, transpose_A=True)
                T.copy(matrix, state[request, head, offset : offset + value_tile, :])
            thread = T.get_thread_binding()
            for stripe in T.serial(T.ceildiv((chunk - length) * value_tile, threads)):
                index = stripe * threads + thread
                token = length + index // value_tile
                if token < chunk:
                    out[slot * chunk + token, head, offset + index % value_tile] = 0
        return state, out

    return compute


def vector_recurrent(spec, schedule):
    """Keep a warp's key lanes contiguous for mapped state reads and writes."""
    import tilelang.language as T

    p = spec.parameters
    slots, pool, heads, key, value = (
        p[name] for name in ("slots", "pool", "heads", "key", "value")
    )
    state_dtype = p.get("state_dtype", "float32")
    warps = schedule.get("warps", 4)
    rows_per_warp = schedule.get("rows_per_warp", 4)
    tile = warps * rows_per_warp
    vector = key // 32
    if key != 128 or value % tile:
        raise ValueError("unsupported recurrent warp tile")

    @kernel
    def compute(
        q: Tensor((slots, heads, key), "float32"),
        k: Tensor((slots, heads, key), "float32"),
        v: Tensor((slots, heads, value), "float32"),
        log_decay: Tensor((slots, heads), "float32"),
        beta: Tensor((slots, heads), "float32"),
        active: Tensor((slots,), "int32"),
        state: Tensor((pool, heads, value, key), state_dtype),
        mapping: Tensor((slots,), "int32"),
    ) -> tuple[
        Tensor((pool, heads, value, key), state_dtype),
        Tensor((slots, heads, value), "float32"),
    ]:
        out = output((slots, heads, value), "float32")
        with T.Kernel(value // tile, heads, slots, threads=warps * 32) as (
            part,
            head,
            slot,
        ):
            tx = T.get_thread_binding()
            lane = tx % 32
            first_value = part * tile + tx // 32 * rows_per_warp
            request = mapping[slot]
            if (active[slot] != 0) & (request >= 0) & (request < pool):
                query = T.alloc_local((vector,), "float32")
                keys = T.alloc_local((vector,), "float32")
                storage = T.alloc_local((vector,), state_dtype)
                matrix = T.alloc_local((vector,), "float32")
                decay = T.exp(log_decay[slot, head])
                gain = beta[slot, head]
                for j in T.vectorized(vector):
                    query[j] = q[slot, head, lane * vector + j]
                    keys[j] = k[slot, head, lane * vector + j]
                for i in T.unroll(rows_per_warp):
                    row = first_value + i
                    for j in T.vectorized(vector):
                        storage[j] = state[request, head, row, lane * vector + j]
                    prediction = T.alloc_var("float32")
                    prediction = 0
                    for j in T.unroll(vector):
                        matrix[j] = T.cast(storage[j], "float32") * decay
                        prediction += matrix[j] * keys[j]
                    for shift in T.unroll(5):
                        prediction += T.shfl_down(prediction, 16 >> shift)
                    residual = v[slot, head, row] - T.shfl_sync(prediction, 0)
                    result = T.alloc_var("float32")
                    result = 0
                    for j in T.unroll(vector):
                        matrix[j] += (keys[j] * gain) * residual
                        result += matrix[j] * query[j]
                        storage[j] = T.cast(matrix[j], state_dtype)
                    for j in T.vectorized(vector):
                        state[request, head, row, lane * vector + j] = storage[j]
                    for shift in T.unroll(5):
                        result += T.shfl_down(result, 16 >> shift)
                    if lane == 0:
                        out[slot, head, row] = result
            elif lane == 0:
                for i in T.unroll(rows_per_warp):
                    out[slot, head, first_value + i] = 0
        return state, out

    return compute


def vector_recurrent_int8(spec, schedule):
    """Decode GDN state stored as INT8 with one FP32 scale per value row."""
    import tilelang.language as T

    p = spec.parameters
    slots, pool, heads, key, value = (
        p[name] for name in ("slots", "pool", "heads", "key", "value")
    )
    warps = schedule.get("warps", 4)
    rows_per_warp = schedule.get("rows_per_warp", 4)
    tile = warps * rows_per_warp
    vector = key // 32
    if key != 128 or value % tile:
        raise ValueError("unsupported recurrent warp tile")

    @kernel
    def compute(
        q: Tensor((slots, heads, key), "float32"),
        k: Tensor((slots, heads, key), "float32"),
        v: Tensor((slots, heads, value), "float32"),
        log_decay: Tensor((slots, heads), "float32"),
        beta: Tensor((slots, heads), "float32"),
        active: Tensor((slots,), "int32"),
        state: Tensor((pool, heads, value, key), "uint8"),
        state_scales: Tensor((pool, heads, value), "float32"),
        mapping: Tensor((slots,), "int32"),
    ) -> tuple[
        Tensor((pool, heads, value, key), "uint8"),
        Tensor((pool, heads, value), "float32"),
        Tensor((slots, heads, value), "float32"),
    ]:
        out = output((slots, heads, value), "float32")
        with T.Kernel(value // tile, heads, slots, threads=warps * 32) as (
            part,
            head,
            slot,
        ):
            tx = T.get_thread_binding()
            lane = tx % 32
            first_value = part * tile + tx // 32 * rows_per_warp
            request = mapping[slot]
            if (active[slot] != 0) & (request >= 0) & (request < pool):
                query = T.alloc_local((vector,), "float32")
                keys = T.alloc_local((vector,), "float32")
                matrix = T.alloc_local((vector,), "float32")
                decay = T.exp(log_decay[slot, head])
                gain = beta[slot, head]
                for j in T.vectorized(vector):
                    query[j] = q[slot, head, lane * vector + j]
                    keys[j] = k[slot, head, lane * vector + j]
                for i in T.unroll(rows_per_warp):
                    row = first_value + i
                    scale = state_scales[request, head, row]
                    for j in T.vectorized(vector):
                        matrix[j] = (
                            T.cast(
                                state[request, head, row, lane * vector + j],
                                "float32",
                            )
                            - 127.0
                        ) * scale
                    prediction = T.alloc_var("float32")
                    prediction = 0
                    for j in T.unroll(vector):
                        matrix[j] = matrix[j] * decay
                        prediction += matrix[j] * keys[j]
                    for shift in T.unroll(5):
                        prediction += T.shfl_down(prediction, 16 >> shift)
                    residual = v[slot, head, row] - T.shfl_sync(prediction, 0)
                    result = T.alloc_var("float32")
                    result = 0
                    for j in T.unroll(vector):
                        matrix[j] += (keys[j] * gain) * residual
                        result += matrix[j] * query[j]
                    absmax = T.alloc_var("float32")
                    absmax = 0
                    for j in T.unroll(vector):
                        absmax = T.max(absmax, T.abs(matrix[j]))
                    for shift in T.unroll(5):
                        absmax = T.max(absmax, T.shfl_xor(absmax, 16 >> shift))
                    scale = T.max(absmax, T.float32(1e-12)) / 127.0
                    if lane == 0:
                        state_scales[request, head, row] = scale
                    for j in T.vectorized(vector):
                        code = T.min(T.max(T.round(matrix[j] / scale), -127.0), 127.0)
                        state[request, head, row, lane * vector + j] = T.cast(
                            code + 127.0, "uint8"
                        )
                    for shift in T.unroll(5):
                        result += T.shfl_down(result, 16 >> shift)
                    if lane == 0:
                        out[slot, head, row] = result
            elif lane == 0:
                for i in T.unroll(rows_per_warp):
                    out[slot, head, first_value + i] = 0
        return state, state_scales, out

    return compute


def chunk_recurrent_int8(spec, schedule):
    """Chunked GDN prefill with INT8 state and per-value-row scales."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool, heads, key, value, tile = (
        p[name] for name in ("slots", "chunk", "pool", "heads", "key", "value", "tile")
    )
    threads = schedule.get("threads", 128)
    value_tile = schedule.get("value_tile", 32)
    stages = schedule.get("stages", 1)
    if value % value_tile:
        raise ValueError("GDN recurrent tile must divide the value dimension")
    rows, tiles = slots * chunk, T.ceildiv(chunk, tile)
    blocks = slots, heads, tiles
    keys, values, square = (
        (*blocks, tile, key),
        (*blocks, tile, value),
        (*blocks, tile, tile),
    )

    @kernel
    def compute(
        incoming_key: Tensor(keys, "float16"),
        delta_value: Tensor(values, "float16"),
        incoming_query: Tensor(keys, "float16"),
        outgoing_key: Tensor(keys, "float16"),
        causal: Tensor(square, "float16"),
        decay: Tensor(blocks, "float32"),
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
        with T.Kernel(value // value_tile, heads, slots, threads=threads) as (
            part,
            head,
            slot,
        ):
            request = mapping[slot]
            offset = part * value_tile
            length = T.if_then_else(
                (request >= 0) & (request < pool),
                T.max(0, T.min(chunk, lengths[slot])),
                0,
            )
            if length > 0:
                matrix = T.alloc_fragment((value_tile, key), "float32")
                absolute = T.alloc_fragment((value_tile, key), "float32")
                maximum = T.alloc_fragment((value_tile,), "float32")
                scales = T.alloc_fragment((value_tile,), "float32")
                state_half = T.alloc_shared((value_tile, key), "float16")
                key_shared = T.alloc_shared((tile, key), "float16")
                query_shared = T.alloc_shared((tile, key), "float16")
                update_keys = T.alloc_shared((tile, key), "float16")
                delta = T.alloc_shared((tile, value_tile), "float16")
                scores = T.alloc_shared((tile, tile), "float16")
                error = T.alloc_fragment((tile, value_tile), "float32")
                result = T.alloc_fragment((tile, value_tile), "float32")
                for i, j in T.Parallel(value_tile, key):
                    matrix[i, j] = (
                        T.cast(state[request, head, offset + i, j], "float32") - 127.0
                    ) * state_scales[request, head, offset + i]
                for block in T.Pipelined(T.ceildiv(length, tile), num_stages=stages):
                    T.copy(matrix, state_half)
                    T.copy(incoming_key[slot, head, block, :, :], key_shared)
                    T.copy(incoming_query[slot, head, block, :, :], query_shared)
                    T.copy(outgoing_key[slot, head, block, :, :], update_keys)
                    T.copy(causal[slot, head, block, :, :], scores)
                    T.gemm(
                        key_shared,
                        state_half,
                        error,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.gemm(
                        query_shared,
                        state_half,
                        result,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    for i, j in T.Parallel(tile, value_tile):
                        delta[i, j] = (
                            delta_value[slot, head, block, i, offset + j] - error[i, j]
                        )
                    T.gemm(scores, delta, result)
                    for i, j in T.Parallel(tile, value_tile):
                        token = block * tile + i
                        if token < length:
                            out[slot * chunk + token, head, offset + j] = result[i, j]
                    for i, j in T.Parallel(value_tile, key):
                        matrix[i, j] = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            matrix[i, j],
                            decay[slot, head, block],
                        )
                    T.gemm(delta, update_keys, matrix, transpose_A=True)
                for i, j in T.Parallel(value_tile, key):
                    absolute[i, j] = T.abs(matrix[i, j])
                T.reduce_max(absolute, maximum, dim=1)
                for i in T.Parallel(value_tile):
                    scales[i] = T.max(maximum[i], T.float32(1e-12)) / 127.0
                    state_scales[request, head, offset + i] = scales[i]
                for i, j in T.Parallel(value_tile, key):
                    code = T.min(
                        T.max(T.round(matrix[i, j] / scales[i]), -127.0), 127.0
                    )
                    state[request, head, offset + i, j] = T.cast(code + 127.0, "uint8")
            thread = T.get_thread_binding()
            for stripe in T.serial(T.ceildiv((chunk - length) * value_tile, threads)):
                index = stripe * threads + thread
                token = length + index // value_tile
                if token < chunk:
                    out[slot * chunk + token, head, offset + index % value_tile] = 0
        return state, state_scales, out

    return compute


def decode_prepare_bf16(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, heads, d = (p["r"], 32, 128)

    @kernel
    def compute(
        qkv: Tensor((r, 8192), "float32"),
        a: Tensor((r, heads), "float32"),
        b: Tensor((r, heads), "float32"),
        dt: Tensor((heads,), "bfloat16"),
        A: Tensor((heads,), "float32"),
    ) -> tuple[
        Tensor((r, heads, d), "float32"),
        Tensor((r, heads, d), "float32"),
        Tensor((r, heads, d), "float32"),
        Tensor((r, heads), "float32"),
        Tensor((r, heads), "float32"),
    ]:
        q = output((r, heads, d), "float32")
        k = output((r, heads, d), "float32")
        v = output((r, heads, d), "float32")
        g = output((r, heads), "float32")
        beta = output((r, heads), "float32")
        with T.Kernel(r, heads, threads=128) as (slot, head):
            qs = T.alloc_fragment((d,), "float32")
            ks = T.alloc_fragment((d,), "float32")
            qq = T.alloc_fragment((d,), "float32")
            kk = T.alloc_fragment((d,), "float32")
            qtotal = T.alloc_fragment((1,), "float32")
            ktotal = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(d):
                qq[j] = qkv[slot, head // 2 * d + j]
                kk[j] = qkv[slot, 2048 + head // 2 * d + j]
                qs[j] = qq[j] * qq[j]
                ks[j] = kk[j] * kk[j]
            T.reduce_sum(qs, qtotal, dim=0)
            T.reduce_sum(ks, ktotal, dim=0)
            for j in T.Parallel(d):
                q[slot, head, j] = (
                    qq[j] * T.rsqrt(qtotal[0] + T.float32(1e-06)) * d ** (-0.5)
                )
                k[slot, head, j] = kk[j] * T.rsqrt(ktotal[0] + T.float32(1e-06))
                v[slot, head, j] = qkv[slot, 4096 + head * d + j]
            for j in T.Parallel(1):
                value = T.cast(T.cast(a[slot, head], "bfloat16"), "float32") + T.cast(
                    dt[head], "float32"
                )
                softplus = T.max(value, 0) + T.log(1 + T.exp(-T.abs(value)))
                g[slot, head] = -T.exp(A[head]) * softplus
                beta[slot, head] = T.cast(
                    T.cast(
                        1
                        / (
                            1
                            + T.exp(
                                -T.cast(T.cast(b[slot, head], "bfloat16"), "float32")
                            )
                        ),
                        "bfloat16",
                    ),
                    "float32",
                )
        return (q, k, v, g, beta)

    return compute
