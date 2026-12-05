"""Shared TileLang computations for diffusion models."""

from collections.abc import Mapping

from akas.kernels.kernel import Tensor, kernel, output
from akas.kernels.spec import KernelSpec


def conv2d(spec: KernelSpec, schedule: Mapping[str, object]):
    """NHWC implicit-GEMM convolution with OIHW filters."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    h, w, c, oc = (p[k] for k in ("h", "w", "c", "oc"))
    kh, kw = p.get("kh", 3), p.get("kw", 3)
    stride, padding = p.get("stride", 1), p.get("padding", kh // 2)
    conv_scale = p.get("scale", 1.0)
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    bm, bn, bk = p.get("block_m", 64), p.get("block_n", 64), p.get("block_k", 64)
    threads = p.get("threads", 128)
    K = c * kh * kw

    @kernel
    def compute(
        x: Tensor((h, w, c), "float32"),
        weight: Tensor((oc, c, kh, kw), "float32"),
        bias: Tensor((oc,), "float32"),
    ) -> Tensor((oh, ow, oc), "float32"):
        out = output((oh, ow, oc), "float32")
        with T.Kernel(T.ceildiv(oh * ow, bm), T.ceildiv(oc, bn), threads=threads) as (
            block_m,
            block_n,
        ):
            lhs = T.alloc_shared((bm, bk), "float16")
            rhs = T.alloc_shared((bn, bk), "float16")
            accum = T.alloc_fragment((bm, bn), "float32")
            T.clear(accum)
            for kt in T.Pipelined(T.ceildiv(K, bk), num_stages=2):
                for i, j in T.Parallel(bm, bk):
                    m, k = block_m * bm + i, kt * bk + j
                    pixel, tap = m // ow, m % ow
                    channel, rem = k // (kh * kw), k % (kh * kw)
                    iy = pixel * stride + rem // kw - padding
                    ix = tap * stride + rem % kw - padding
                    valid = (
                        m < oh * ow
                    ) & (
                        k < K
                    ) & (
                        iy >= 0
                    ) & (
                        iy < h
                    ) & (
                        ix >= 0
                    ) & (
                        ix < w
                    )
                    lhs[i, j] = T.if_then_else(
                        valid, T.cast(x[iy, ix, channel] * conv_scale, "float16"), 0
                    )
                for i, j in T.Parallel(bn, bk):
                    n, k = block_n * bn + i, kt * bk + j
                    channel, rem = k // (kh * kw), k % (kh * kw)
                    lhs_value = T.if_then_else(
                        (n < oc) & (k < K),
                        T.cast(
                            weight[n, channel, rem // kw, rem % kw], "float16"
                        ),
                        0,
                    )
                    rhs[i, j] = lhs_value
                T.gemm(lhs, rhs, accum, transpose_B=True)
            for i, j in T.Parallel(bm, bn):
                m, n = block_m * bm + i, block_n * bn + j
                if (m < oh * ow) & (n < oc):
                    value = accum[i, j] * (1.0 / conv_scale) + bias[n]
                    if p.get("activation") == "silu":
                        value = value / (1 + T.exp(-value))
                    elif p.get("activation") == "gelu":
                        value = value * 0.5 * (
                            1
                            + T.erf(value * 0.7071067811865476)
                        )
                    out[m // ow, m % ow, n] = value
        return out

    return compute


def group_norm(spec: KernelSpec, schedule: Mapping[str, object]):
    """NHWC GroupNorm with per-channel affine parameters."""
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    p = {**spec.parameters, **schedule}
    h, w, c, groups = (p[k] for k in ("h", "w", "c", "groups"))
    eps = p.get("eps", 1e-6)
    per_group = c // groups
    count = h * w * per_group
    threads = p.get("threads", 256)
    reduce_sum = tree_reduce(threads)
    reduce_sq = tree_reduce(threads)

    @kernel
    def compute(
        x: Tensor((h, w, c), "float32"),
        scale: Tensor((c,), "float32"),
        bias: Tensor((c,), "float32"),
    ) -> Tensor((h, w, c), "float32"):
        out = output((h, w, c), "float32")
        with T.Kernel(groups, threads=threads) as group:
            tx = T.get_thread_binding()
            total = T.alloc_var("float32")
            squared = T.alloc_var("float32")
            total, squared = 0, 0
            for i in T.serial(T.ceildiv(count, threads)):
                index = i * threads + tx
                if index < count:
                    pixel, channel = index // per_group, index % per_group
                    value = x[pixel // w, pixel % w, group * per_group + channel]
                    total += value
                    squared += value * value
            scratch = T.alloc_shared((threads,), "float32")
            scratch[tx] = total
            T.sync_threads()
            reduce_sum(scratch, tx)
            mean = scratch[0] / count
            T.sync_threads()
            scratch[tx] = squared
            T.sync_threads()
            reduce_sq(scratch, tx)
            variance = scratch[0] / count - mean * mean
            inverse = T.rsqrt(T.max(variance, 0) + eps)
            T.sync_threads()
            for i in T.serial(T.ceildiv(count, threads)):
                index = i * threads + tx
                if index < count:
                    pixel, channel = index // per_group, index % per_group
                    c_index = group * per_group + channel
                    value = x[pixel // w, pixel % w, c_index]
                    out[pixel // w, pixel % w, c_index] = (
                        (value - mean) * inverse * scale[c_index] + bias[c_index]
                    )
        return out

    return compute


def diffusion_attention(spec: KernelSpec, schedule: Mapping[str, object]):
    """Flash attention over independent non-causal or causal sequences."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, kh, d = (p[k] for k in ("r", "h", "kh", "d"))
    kr = p.get("kr", r)
    causal = p.get("causal", False)
    scale = p.get("scale", d**-0.5)
    bm, bk = p.get("block_m", 32), p.get("block_k", 32)
    if d > 128:
        bm, bk = min(bm, 16), min(bk, 32 if d <= 384 else 16)
    threads = p.get("threads", 32 if d > 128 else 128)
    group = h // kh

    if d > 128:
        bm, bk, dc = 16, 16, 64
        threads = 32

        @kernel
        def compute(
            q: Tensor((r, h * d), "float32"),
            k: Tensor((kr, kh * d), "float32"),
            v: Tensor((kr, kh * d), "float32"),
        ) -> Tensor((r, h * d), "float32"):
            out = output((r, h * d), "float32")
            with T.Kernel(T.ceildiv(r, bm), h, threads=threads) as (
                query_tile,
                head,
            ):
                kv_head = head // group
                query = T.alloc_shared((bm, dc), "float16")
                key = T.alloc_shared((bk, dc), "float16")
                value = T.alloc_shared((bk, dc), "float16")
                probabilities = T.alloc_shared((bm, bk), "float16")
                scores = T.alloc_fragment((bm, bk), "float32")
                result = T.alloc_fragment((bm, dc), "float32")
                maximum = T.alloc_fragment((bm,), "float32")
                previous = T.alloc_fragment((bm,), "float32")
                total = T.alloc_fragment((bm,), "float32")
                tile_sum = T.alloc_fragment((bm,), "float32")
                for i in T.Parallel(bm):
                    maximum[i] = -1e30
                    total[i] = 0
                for i, j in T.Parallel(bm, d):
                    row = query_tile * bm + i
                    if row < r:
                        out[row, head * d + j] = 0
                for key_tile in T.serial(T.ceildiv(kr, bk)):
                    key_start = key_tile * bk
                    T.clear(scores)
                    for depth in T.serial(T.ceildiv(d, dc)):
                        for i, j in T.Parallel(bm, dc):
                            row = query_tile * bm + i
                            column = depth * dc + j
                            query[i, j] = T.if_then_else(
                                (row < r) & (column < d),
                                T.cast(q[row, head * d + column], "float16"),
                                0,
                            )
                        for i, j in T.Parallel(bk, dc):
                            row = key_start + i
                            column = depth * dc + j
                            key[i, j] = T.if_then_else(
                                (row < kr) & (column < d),
                                T.cast(k[row, kv_head * d + column], "float16"),
                                0,
                            )
                        T.sync_threads()
                        T.gemm(
                            query,
                            key,
                            scores,
                            transpose_B=True,
                            clear_accum=False,
                        )
                        T.sync_threads()
                    for i, j in T.Parallel(bm, bk):
                        row = query_tile * bm + i
                        column = key_start + j
                        visible = (row < r) & (column < kr)
                        if causal:
                            visible = visible & (column <= row)
                        scores[i, j] = T.if_then_else(
                            visible,
                            scores[i, j] * scale,
                            -1e30,
                        )
                    T.copy(maximum, previous)
                    T.reduce_max(scores, maximum, dim=1, clear=False)
                    for i in T.Parallel(bm):
                        previous[i] = T.exp(previous[i] - maximum[i])
                        total[i] = total[i] * previous[i]
                    for i, j in T.Parallel(bm, bk):
                        scores[i, j] = T.exp(scores[i, j] - maximum[i])
                        probabilities[i, j] = T.cast(scores[i, j], "float16")
                    T.reduce_sum(scores, tile_sum, dim=1)
                    for i in T.Parallel(bm):
                        total[i] = total[i] + tile_sum[i]
                    for depth in T.serial(T.ceildiv(d, dc)):
                        for i, j in T.Parallel(bk, dc):
                            row = key_start + i
                            column = depth * dc + j
                            value[i, j] = T.if_then_else(
                                (row < kr) & (column < d),
                                T.cast(v[row, kv_head * d + column], "float16"),
                                0,
                            )
                        T.sync_threads()
                        T.gemm(
                            probabilities,
                            value,
                            result,
                            clear_accum=True,
                        )
                        T.sync_threads()
                        for i, j in T.Parallel(bm, dc):
                            row = query_tile * bm + i
                            column = depth * dc + j
                            if (row < r) & (column < d):
                                out[row, head * d + column] = (
                                    out[row, head * d + column] * previous[i]
                                    + result[i, j]
                                )
                        T.sync_threads()
                for i, j in T.Parallel(bm, d):
                    row = query_tile * bm + i
                    if row < r:
                        out[row, head * d + j] = (
                            out[row, head * d + j] / total[i]
                        )
            return out

        return compute

    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        k: Tensor((kr, kh * d), "float32"),
        v: Tensor((kr, kh * d), "float32"),
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32")
        with T.Kernel(T.ceildiv(r, bm), h, threads=threads) as (query_tile, head):
            query = T.alloc_shared((bm, d), "float16")
            keys = T.alloc_shared((bk, d), "float16")
            values = T.alloc_shared((bk, d), "float16")
            probabilities = T.alloc_shared((bm, bk), "float16")
            scores = T.alloc_fragment((bm, bk), "float32")
            result = T.alloc_fragment((bm, d), "float32")
            maximum = T.alloc_fragment((bm,), "float32")
            total = T.alloc_fragment((bm,), "float32")
            tile_max = T.alloc_fragment((bm,), "float32")
            tile_sum = T.alloc_fragment((bm,), "float32")
            T.fill(maximum, -1e30)
            T.clear(total)
            T.clear(result)
            kv_head = head // group
            for i, j in T.Parallel(bm, d):
                row = query_tile * bm + i
                query[i, j] = T.if_then_else(
                    row < r, T.cast(q[row, head * d + j], "float16"), 0
                )
            T.sync_threads()
            for tile in T.serial(T.ceildiv(kr, bk)):
                key_start = tile * bk
                for i, j in T.Parallel(bk, d):
                    row = key_start + i
                    keys[i, j] = T.if_then_else(
                        row < r, T.cast(k[row, kv_head * d + j], "float16"), 0
                    )
                    values[i, j] = T.if_then_else(
                        row < r, T.cast(v[row, kv_head * d + j], "float16"), 0
                    )
                T.sync_threads()
                T.gemm(query, keys, scores, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(bm, bk):
                    query_row, key_row = query_tile * bm + i, key_start + j
                    value = scores[i, j] * scale
                    if causal:
                        value = T.if_then_else(
                            (key_row <= query_row) & (query_row < r) & (key_row < kr),
                            value,
                            -1e30,
                        )
                    else:
                        value = T.if_then_else(
                            (query_row < r) & (key_row < kr), value, -1e30
                        )
                    scores[i, j] = value
                T.copy(maximum, tile_max)
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(bm):
                    tile_max[i] = T.exp(tile_max[i] - maximum[i])
                    total[i] = total[i] * tile_max[i]
                for i, j in T.Parallel(bm, bk):
                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                    probabilities[i, j] = T.cast(scores[i, j], "float16")
                T.reduce_sum(scores, tile_sum, dim=1)
                for i in T.Parallel(bm):
                    total[i] = total[i] + tile_sum[i]
                for i, j in T.Parallel(bm, d):
                    result[i, j] = result[i, j] * tile_max[i]
                T.gemm(probabilities, values, result)
                T.sync_threads()
            for i, j in T.Parallel(bm, d):
                row = query_tile * bm + i
                if row < r:
                    out[row, head * d + j] = result[i, j] / total[i]
        return out

    return compute


def diffusion_rope(spec: KernelSpec, schedule: Mapping[str, object]):
    """Apply precomputed half-split or interleaved rotary frequencies."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d = (p[k] for k in ("r", "h", "d"))
    interleaved = p.get("interleaved", False)
    rotary = p.get("rotary", d)
    half, pairs = d // 2, rotary // 2

    if interleaved:

        @kernel
        def compute(
            x: Tensor((r, h, d), "float32"),
            cosine: Tensor((r, pairs), "float32"),
            sine: Tensor((r, pairs), "float32"),
        ) -> Tensor((r, h, d), "float32"):
            out = output((r, h, d), "float32")
            with T.Kernel(
                r, h, T.ceildiv(half, 128), threads=128
            ) as (row, head, tile):
                for lane in T.Parallel(128):
                    j = tile * 128 + lane
                    if j < half:
                        left = x[row, head, 2 * j]
                        right = x[row, head, 2 * j + 1]
                        if j < pairs:
                            out[row, head, 2 * j] = (
                                left * cosine[row, j] - right * sine[row, j]
                            )
                            out[row, head, 2 * j + 1] = (
                                left * sine[row, j] + right * cosine[row, j]
                            )
                        else:
                            out[row, head, 2 * j] = left
                            out[row, head, 2 * j + 1] = right
            return out

    else:

        @kernel
        def compute(
            x: Tensor((r, h, d), "float32"),
            cosine: Tensor((r, pairs), "float32"),
            sine: Tensor((r, pairs), "float32"),
        ) -> Tensor((r, h, d), "float32"):
            out = output((r, h, d), "float32")
            with T.Kernel(
                r, h, T.ceildiv(d, 128), threads=128
            ) as (row, head, tile):
                for lane in T.Parallel(128):
                    j = tile * 128 + lane
                    if j < d:
                        if j < pairs:
                            left = x[row, head, j]
                            right = x[row, head, j + pairs]
                            out[row, head, j] = (
                                left * cosine[row, j] - right * sine[row, j]
                            )
                            out[row, head, j + pairs] = (
                                left * sine[row, j] + right * cosine[row, j]
                            )
                        elif j >= 2 * pairs:
                            out[row, head, j] = x[row, head, j]
            return out

    return compute


def modulate_indexed(spec: KernelSpec, schedule: Mapping[str, object]):
    """Apply per-token scale/shift rows selected by an integer index."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c, rows = (p[k] for k in ("r", "c", "rows"))

    @kernel
    def compute(
        x: Tensor((r, c), "float32"),
        scale: Tensor((rows, c), "float32"),
        shift: Tensor((rows, c), "float32"),
        index: Tensor((r,), "int32"),
    ) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < c:
                    selected = index[row]
                    out[row, col] = (
                        x[row, col] * (1 + scale[selected, col]) + shift[selected, col]
                    )
        return out

    return compute


def gated_add_indexed(spec: KernelSpec, schedule: Mapping[str, object]):
    """Add an update multiplied by a per-token gate row."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c, rows = (p[k] for k in ("r", "c", "rows"))

    @kernel
    def compute(
        x: Tensor((r, c), "float32"),
        update: Tensor((r, c), "float32"),
        gate: Tensor((rows, c), "float32"),
        index: Tensor((r,), "int32"),
    ) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < c:
                    selected = index[row]
                    value = gate[selected, col]
                    if p.get("tanh_gate", False):
                        value = T.tanh(value)
                    out[row, col] = x[row, col] + update[row, col] * value
        return out

    return compute


def timestep_embedding(spec: KernelSpec, schedule: Mapping[str, object]):
    """Sinusoidal timestep features followed by two SiLU/linear layers."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    dim, hidden, max_period = p["dim"], p["hidden"], p.get("max_period", 10000)
    time_scale = p.get("scale", 1.0)
    half = dim // 2

    @kernel
    def compute(
        timestep: Tensor((1,), "float32"),
        weight1: Tensor((hidden, dim), "float32"),
        bias1: Tensor((hidden,), "float32"),
        weight2: Tensor((hidden, hidden), "float32"),
        bias2: Tensor((hidden,), "float32"),
    ) -> Tensor((hidden,), "float32"):
        out = output((hidden,), "float32")
        with T.Kernel(1, threads=256) as _:
            tx = T.get_thread_binding()
            features = T.alloc_shared((dim,), "float32")
            hidden_values = T.alloc_shared((hidden,), "float32")
            for j in T.Parallel(dim):
                if j < half:
                    frequency = T.exp(
                        -T.log(T.float32(max_period)) * j / half
                    )
                    features[j] = T.cos(timestep[0] * time_scale * frequency)
                else:
                    frequency = T.exp(
                        -T.log(T.float32(max_period)) * (j - half) / half
                    )
                    features[j] = T.sin(timestep[0] * time_scale * frequency)
            T.sync_threads()
            for j in T.Parallel(hidden):
                acc = T.alloc_var("float32")
                acc = bias1[j]
                for k in T.serial(dim):
                    acc += features[k] * weight1[j, k]
                hidden_values[j] = acc / (1 + T.exp(-acc))
            T.sync_threads()
            for j in T.Parallel(hidden):
                acc = T.alloc_var("float32")
                acc = bias2[j]
                for k in T.serial(hidden):
                    acc += hidden_values[k] * weight2[j, k]
                out[j] = acc
        return out

    return compute

def gelu_tanh(spec: KernelSpec, schedule: Mapping[str, object]):
    """Elementwise tanh-approximation GELU."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c = p["r"], p["c"]

    @kernel
    def compute(x: Tensor((r, c), "float32")) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < c:
                    value = x[row, col]
                    out[row, col] = (
                        0.5
                        * value
                        * (
                            1
                            + T.tanh(
                                0.7978845608028654
                                * (value + 0.044715 * value * value * value)
                            )
                        )
                    )
        return out

    return compute


def situ(spec: KernelSpec, schedule: Mapping[str, object]):
    """MOSS SiTU activation: a(gate) * b(hidden)."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c = p["r"], p["c"]

    @kernel
    def compute(
        hidden: Tensor((r, c), "float32"), gate: Tensor((r, c), "float32")
    ) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < c:
                    g = gate[row, col]
                    h = hidden[row, col]
                    a = 4 * T.tanh(g * 0.25) * (1 / (1 + T.exp(-g)))
                    b = 25 * T.tanh(h / 25)
                    out[row, col] = a * b
        return out

    return compute


def pixel_shuffle(spec: KernelSpec, schedule: Mapping[str, object]):
    """Map (H, W, 4*C) latents to (2H, 2W, C) decoder inputs."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    h, w, c = p["h"], p["w"], p["c"]

    @kernel
    def compute(x: Tensor((h, w, 4 * c), "float32")) -> Tensor(
        (2 * h, 2 * w, c), "float32"
    ):
        out = output((2 * h, 2 * w, c), "float32")
        with T.Kernel(h, w, T.ceildiv(c, 128), threads=128) as (row, col, tile):
            for lane in T.Parallel(128):
                channel = tile * 128 + lane
                if channel < c:
                    for dy in T.unroll(2):
                        for dx in T.unroll(2):
                            out[row * 2 + dy, col * 2 + dx, channel] = x[
                                row, col, channel * 4 + dy * 2 + dx
                            ]
        return out

    return compute


def dup_up(spec: KernelSpec, schedule: Mapping[str, object]):
    """Wan 2.2 single-frame DupUp3D from a precomputed channel map."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    h, w, cin, cout = (p[k] for k in ("h", "w", "cin", "cout"))

    @kernel
    def compute(
        x: Tensor((h, w, cin), "float32"),
        channels: Tensor((cout, 4), "int32"),
    ) -> Tensor((2 * h, 2 * w, cout), "float32"):
        out = output((2 * h, 2 * w, cout), "float32")
        with T.Kernel(
            T.ceildiv(2 * h, 16), T.ceildiv(2 * w, 16), cout, threads=256
        ) as (row_tile, col_tile, channel):
            for lane in T.Parallel(256):
                pixel = lane // 16
                col_in_tile = lane % 16
                row = row_tile * 16 + pixel
                col = col_tile * 16 + col_in_tile
                if (row < 2 * h) & (col < 2 * w):
                    phase = (row % 2) * 2 + (col % 2)
                    source = channels[channel, phase]
                    out[row, col, channel] = x[row // 2, col // 2, source]
        return out

    return compute
