# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Shared TileLang computations for attention."""


def cache_pad(spec, schedule):
    """Zero only the unused native F16 tail read by four async key tiles."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel

    p = {**spec.parameters, **schedule}
    slots, heads, capacity, depth = (p[n] for n in ("slots", "heads", "capacity", "d"))
    shape = (slots, heads, capacity, depth)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        lengths: Tensor((slots,), "int32"),
    ) -> tuple[Tensor(shape, "float16"), Tensor(shape, "float16")]:
        with T.Kernel(heads, slots, threads=128) as (head, slot):
            live = T.min(T.max(lengths[slot], 0), capacity)
            for index in T.Parallel(256 * depth):
                position = live + index // depth
                if position < T.ceildiv(live, 256) * 256 and position < capacity:
                    kc[slot, head, position, index % depth] = 0
                    vc[slot, head, position, index % depth] = 0
        return kc, vc

    return compute


def cache_extent(spec, schedule):
    """Return each request's live cache prefix from its enabled query rows."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce

    p = {**spec.parameters, **schedule}
    slots, chunk, capacity = (p[name] for name in ("slots", "chunk", "capacity"))
    rows = slots * chunk
    maximum = tree_reduce(128, "max")

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((slots,), "int32"):
        lengths = output((slots,), "int32")
        with T.Kernel(slots, threads=128) as slot:
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((128,), "int32")
            value = T.alloc_var("int32")
            value = 0
            for tile in T.serial(T.ceildiv(chunk, 128)):
                index = tile * 128 + tx
                row = slot * chunk + T.min(index, chunk - 1)
                if index < chunk and enabled[row] != 0:
                    value = T.max(value, positions[row] + 1)
            scratch[tx] = value
            T.sync_threads()
            maximum(scratch, tx)
            if tx == 0:
                lengths[slot] = T.min(T.max(scratch[0], 0), capacity)
        return lengths

    return compute


from collections.abc import Mapping
from akas.kernels.spec import KernelSpec
from akas.kernels.kernel import Tensor, kernel, output


def cache_reader(p):
    """Bind the cache layout and codec without coupling them to a backend kernel."""
    import tilelang.language as T
    from akas.ops.attention.definition import cache_storage

    storage = cache_storage(p)
    if p["kv_dtype"] not in ("float16", "float32"):
        from akas.quantization.kv import get

        from akas.quantization.storage.access import bind_arguments

        shape = (p["r"] // p.get("chunk", 1), p["kh"], p["capacity"], p["d"])
        codec = get(p["kv_dtype"]).bind(shape, provider=p["provider"])
        read = bind_arguments(codec, "read")
    elif p.get("unit_scales", False):

        @T.macro
        def read(cache, metadata, slot, head, position, channel):
            return (
                T.cast(cache[slot, head, position, channel], "float32")
                * metadata[slot, head, 0, 0]
            )
    else:

        @T.macro
        def read(cache, metadata, slot, head, position, channel):
            return (
                T.cast(cache[slot, head, position, channel], "float32")
                * metadata[slot, head, position, 0]
            )

    if len(storage.metadata) != 1:
        raise ValueError("floating attention requires one metadata buffer per cache")
    return (storage, read)


def cache_arguments(p, storage):
    r, h, d = (p["r"], p["h"], p["d"])
    return [
        ("q", (r, h * d), "float32"),
        ("kc", storage.values.shape, storage.values.dtype),
        ("vc", storage.values.shape, storage.values.dtype),
        ("ks", storage.metadata[0].shape, "float32"),
        ("vs", storage.metadata[0].shape, "float32"),
    ]


def merge_floating(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    if d != 64:
        return merge_floating_wide(spec, schedule)
    splits = p.get("splits", 16)
    storage, read = cache_reader(p)
    controls = [("positions", r, "int32"), ("enabled", r, "int32")]

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        parts: Tensor(r * h * splits * 66, "float32"), enabled: Tensor(r, "int32")
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32", position=1)
        with T.Kernel(h * r, threads=128) as index:
            maxima = T.alloc_fragment((splits,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            sums = T.alloc_fragment((splits,), "float32")
            normalizer = T.alloc_fragment((1,), "float32")
            products = T.alloc_fragment((splits, d), "float32")
            result = T.alloc_fragment((d,), "float32")
            for i in T.Parallel(splits):
                maxima[i] = parts[(index * splits + i) * 66 + d]
            T.reduce_max(maxima, maximum, dim=0)
            for i in T.Parallel(splits):
                sums[i] = parts[(index * splits + i) * 66 + d + 1] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(sums, normalizer, dim=0)
            for i, j in T.Parallel(splits, d):
                products[i, j] = parts[(index * splits + i) * 66 + j] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(products, result, dim=0)
            for j in T.Parallel(d):
                out[index * d + j] = T.if_then_else(
                    enabled[index // h] != 0, result[j] / normalizer[0], 0
                )
        return out

    return compute


def merge_floating_wide(spec: KernelSpec, schedule: Mapping[str, object]):
    """Merge 128-channel floating attention partials."""
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    if d != 128:
        raise ValueError("wide floating attention requires 128-channel heads")
    splits = p.get("splits", 16)
    storage, read = cache_reader(p)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        parts: Tensor(r * h * splits * (d + 2), "float32"),
        enabled: Tensor(r, "int32"),
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32", position=1)
        with T.Kernel(h * r, threads=128) as index:
            maxima = T.alloc_fragment((splits,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            sums = T.alloc_fragment((splits,), "float32")
            normalizer = T.alloc_fragment((1,), "float32")
            products = T.alloc_fragment((splits, d), "float32")
            result = T.alloc_fragment((d,), "float32")
            for i in T.Parallel(splits):
                maxima[i] = parts[(index * splits + i) * (d + 2) + d]
            T.reduce_max(maxima, maximum, dim=0)
            for i in T.Parallel(splits):
                sums[i] = parts[(index * splits + i) * (d + 2) + d + 1] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(sums, normalizer, dim=0)
            for i, j in T.Parallel(splits, d):
                products[i, j] = parts[(index * splits + i) * (d + 2) + j] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(products, result, dim=0)
            for j in T.Parallel(d):
                out[index * d + j] = T.if_then_else(
                    enabled[index // h] != 0, result[j] / normalizer[0], 0
                )
        return out

    return compute


def tiled_partial_floating(spec: KernelSpec, schedule: Mapping[str, object]):
    """Reuse a KV tile across grouped heads and normalize once per key tile."""
    import tilelang.language as T
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group, splits = heads // kh, p.get("splits", 16)
    if d != 64 or heads % kh or group not in (1, 2, 4, 8):
        raise ValueError("unsupported grouped floating decode geometry")
    storage, read = cache_reader(p)
    webgpu = p["provider"] == "webgpu"
    shared_dtype = p.get("shared_dtype", "float32")
    dot_width = p.get("dot_width", 1)
    if shared_dtype not in ("float16", "float32") or dot_width not in (1, 4):
        raise ValueError("unsupported grouped decode staging")
    if shared_dtype == "float16" and p["kv_dtype"] != "float16":
        raise ValueError("half staging requires native half KV")

    def dot_terms(queries, keys, head, channel, lane):
        from tensor.compiler.webgpu.schedules.registers import vector

        left = vector([queries[head, channel * 4 + j] for j in range(4)])
        right = vector(
            [T.cast(keys[channel * 4 + j, lane], "float32") for j in range(4)]
        )
        return T.call_extern("float32", "dot", left, right)

    @T.macro
    def exchange(value, offset):
        if webgpu:
            return T.call_extern(
                "float32", "subgroupShuffleXor", value, T.uint32(offset)
            )
        else:
            return T.shfl_xor(value, offset)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((rows, heads * d), "float32"),
        kc: Tensor(storage.values.shape, storage.values.dtype),
        vc: Tensor(storage.values.shape, storage.values.dtype),
        ks: Tensor(storage.metadata[0].shape, "float32"),
        vs: Tensor(storage.metadata[0].shape, "float32"),
        positions: Tensor(rows, "int32"),
        enabled: Tensor(rows, "int32"),
    ) -> Tensor(rows * heads * splits * 66, "float32"):
        out = output(rows * heads * splits * 66, "float32", position=5)
        with T.Kernel(kh, rows, splits, threads=group * 32) as (kv_head, slot, split):
            tx = T.get_thread_binding()
            head, lane = tx // 32, tx % 32
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, cap), 0
            )
            span = T.truncdiv(length + splits - 1, splits)
            begin, end = split * span, T.min((split + 1) * span, length)
            queries = T.alloc_shared((group, d), "float32")
            keys = T.alloc_shared((d, 33), shared_dtype)
            values = T.alloc_shared((32, d), shared_dtype)
            probabilities = T.alloc_shared((group, 32), "float32")
            maximum, normalizer = T.alloc_var("float32"), T.alloc_var("float32")
            acc0, acc1 = T.alloc_var("float32"), T.alloc_var("float32")
            maximum, normalizer, acc0, acc1 = -T.infinity("float32"), 0, 0, 0
            queries[head, lane] = q[slot, (kv_head * group + head) * d + lane]
            queries[head, lane + 32] = q[slot, (kv_head * group + head) * d + lane + 32]
            T.sync_threads()
            for tile in T.serial(T.truncdiv(T.max(end - begin, 0) + 31, 32)):
                base = begin + tile * 32
                for key, channel in T.Parallel(32, d):
                    keys[channel, key] = T.if_then_else(
                        base + key < end,
                        read(kc, ks, slot, kv_head, base + key, channel),
                        0,
                    )
                    values[key, channel] = T.if_then_else(
                        base + key < end,
                        read(vc, vs, slot, kv_head, base + key, channel),
                        0,
                    )
                T.sync_threads()
                score = T.alloc_var("float32")
                score = 0
                for channel in T.serial(d // 4):
                    if dot_width == 4:
                        score += dot_terms(queries, keys, head, channel, lane)
                    else:
                        for j in T.unroll(4):
                            score += queries[head, channel * 4 + j] * T.cast(
                                keys[channel * 4 + j, lane], "float32"
                            )
                score = T.if_then_else(
                    base + lane < end, score * 0.125, -T.infinity("float32")
                )
                peak = T.alloc_var("float32")
                peak = score
                for step in T.unroll(5):
                    peak = T.max(peak, exchange(peak, 16 >> step))
                next_max = T.max(maximum, peak)
                correction = T.exp(maximum - next_max)
                probability = T.if_then_else(
                    base + lane < end, T.exp(score - next_max), 0
                )
                norm = T.alloc_var("float32")
                norm = probability
                for step in T.unroll(5):
                    norm += exchange(norm, 16 >> step)
                normalizer = normalizer * correction + norm
                maximum = next_max
                probabilities[head, lane] = probability
                acc0, acc1 = acc0 * correction, acc1 * correction
                T.sync_threads()
                for key in T.serial(32):
                    acc0 += probabilities[head, key] * T.cast(
                        values[key, lane], "float32"
                    )
                    acc1 += probabilities[head, key] * T.cast(
                        values[key, lane + 32], "float32"
                    )
                T.sync_threads()
            offset = ((slot * heads + kv_head * group + head) * splits + split) * 66
            out[offset + lane] = acc0
            out[offset + lane + 32] = acc1
            if lane == 0:
                out[offset + 64] = maximum
                out[offset + 65] = normalizer
        return out

    return compute.with_attr("tirx.noalias", True)


def partial_floating_wide(spec: KernelSpec, schedule: Mapping[str, object]):
    """Four-channel-per-lane decode partials for 128-wide attention heads."""
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    splits = p.get("splits", 16)
    storage, read = cache_reader(p)
    if p["provider"] == "webgpu":

        @T.macro
        def shuffle(value, offset):
            return T.call_extern(
                "float32", "subgroupShuffleXor", value, T.uint32(offset)
            )

        @T.macro
        def broadcast(value):
            tx = T.get_thread_binding()
            size = T.call_extern("uint32", "tensor_subgroup_size")
            return T.call_extern(
                "float32",
                "subgroupShuffle",
                value,
                T.cast(tx % size // 32 * 32, "uint32"),
            )
    else:

        @T.macro
        def shuffle(value, offset):
            return T.shfl_down(value, offset)

        @T.macro
        def broadcast(value):
            return T.shfl_sync(value, 0)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor(storage.values.shape, storage.values.dtype),
        vc: Tensor(storage.values.shape, storage.values.dtype),
        ks: Tensor(storage.metadata[0].shape, "float32"),
        vs: Tensor(storage.metadata[0].shape, "float32"),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> Tensor(r * h * splits * (d + 2), "float32"):
        out = output(r * h * splits * (d + 2), "float32", position=5)
        with T.Kernel(h * r, splits, threads=128) as (index, split):
            head, slot = (index % h, index // h)
            tx = T.get_thread_binding()
            lane, warp = (tx % 32, tx // 32)
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, cap), 0
            )
            span = T.ceildiv(length, splits)
            begin, end = (split * span, T.min((split + 1) * span, length))
            maxima = T.alloc_shared((4,), "float32")
            sums = T.alloc_shared((4,), "float32")
            values = T.alloc_shared((4, d), "float32")
            maximum = T.alloc_var("float32")
            normalizer = T.alloc_var("float32")
            a0 = T.alloc_var("float32")
            a1 = T.alloc_var("float32")
            a2 = T.alloc_var("float32")
            a3 = T.alloc_var("float32")
            maximum, normalizer, a0, a1, a2, a3 = (
                -T.infinity("float32"),
                0,
                0,
                0,
                0,
                0,
            )
            q0 = q[slot, head * d + lane]
            q1 = q[slot, head * d + lane + 32]
            q2 = q[slot, head * d + lane + 64]
            q3 = q[slot, head * d + lane + 96]
            for offset in T.serial(T.ceildiv(T.max(end - begin - warp, 0), 4)):
                token = begin + warp + offset * 4
                score = T.alloc_var("float32")
                score = (
                    q0 * read(kc, ks, slot, head // (h // kh), token, lane)
                    + q1 * read(kc, ks, slot, head // (h // kh), token, lane + 32)
                    + q2 * read(kc, ks, slot, head // (h // kh), token, lane + 64)
                    + q3 * read(kc, ks, slot, head // (h // kh), token, lane + 96)
                )
                for step in T.unroll(5):
                    score = score + shuffle(score, 16 >> step)
                score = broadcast(score) * (d ** (-0.5))
                next_max = T.max(maximum, score)
                correction, probability = (
                    T.exp(maximum - next_max),
                    T.exp(score - next_max),
                )
                a0 = a0 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane
                )
                a1 = a1 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 32
                )
                a2 = a2 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 64
                )
                a3 = a3 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 96
                )
                normalizer = normalizer * correction + probability
                maximum = next_max
            values[warp, lane], values[warp, lane + 32] = (a0, a1)
            values[warp, lane + 64], values[warp, lane + 96] = (a2, a3)
            if lane == 0:
                maxima[warp], sums[warp] = (maximum, normalizer)
            T.sync_threads()
            if warp == 0:
                merged_max = T.max(
                    T.max(maxima[0], maxima[1]), T.max(maxima[2], maxima[3])
                )
                total = T.alloc_var("float32")
                result0 = T.alloc_var("float32")
                result1 = T.alloc_var("float32")
                result2 = T.alloc_var("float32")
                result3 = T.alloc_var("float32")
                total, result0, result1, result2, result3 = (0, 0, 0, 0, 0)
                for other in T.unroll(4):
                    factor = T.if_then_else(
                        end > begin, T.exp(maxima[other] - merged_max), 0
                    )
                    total = total + sums[other] * factor
                    result0 = result0 + values[other, lane] * factor
                    result1 = result1 + values[other, lane + 32] * factor
                    result2 = result2 + values[other, lane + 64] * factor
                    result3 = result3 + values[other, lane + 96] * factor
                base = (index * splits + split) * (d + 2)
                out[base + lane], out[base + lane + 32] = (result0, result1)
                out[base + lane + 64], out[base + lane + 96] = (result2, result3)
                if lane == 0:
                    out[base + d], out[base + d + 1] = (merged_max, total)
        return out

    return compute


def partial_floating(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    if d == 128:
        return partial_floating_wide(spec, schedule)
    if d != 64:
        raise ValueError("floating attention requires 64-channel heads")
    splits = p.get("splits", 16)
    storage, read = cache_reader(p)
    controls = [("positions", r, "int32"), ("enabled", r, "int32")]
    if p["provider"] == "webgpu":

        @T.macro
        def shuffle(value, offset):
            return T.call_extern(
                "float32", "subgroupShuffleXor", value, T.uint32(offset)
            )

        @T.macro
        def broadcast(value):
            tx = T.get_thread_binding()
            size = T.call_extern("uint32", "tensor_subgroup_size")
            return T.call_extern(
                "float32",
                "subgroupShuffle",
                value,
                T.cast(tx % size // 32 * 32, "uint32"),
            )
    else:

        @T.macro
        def shuffle(value, offset):
            return T.shfl_down(value, offset)

        @T.macro
        def broadcast(value):
            return T.shfl_sync(value, 0)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor(storage.values.shape, storage.values.dtype),
        vc: Tensor(storage.values.shape, storage.values.dtype),
        ks: Tensor(storage.metadata[0].shape, "float32"),
        vs: Tensor(storage.metadata[0].shape, "float32"),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> Tensor(r * h * splits * 66, "float32"):
        out = output(r * h * splits * 66, "float32", position=5)
        with T.Kernel(h * r, splits, threads=128) as (index, split):
            head, slot = (index % h, index // h)
            tx = T.get_thread_binding()
            lane, warp = (tx % 32, tx // 32)
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, cap), 0
            )
            span = T.ceildiv(length, splits)
            begin, end = (split * span, T.min((split + 1) * span, length))
            maxima = T.alloc_shared((4,), "float32")
            sums = T.alloc_shared((4,), "float32")
            values = T.alloc_shared((4, 64), "float32")
            maximum = T.alloc_var("float32")
            normalizer = T.alloc_var("float32")
            a0 = T.alloc_var("float32")
            a1 = T.alloc_var("float32")
            maximum, normalizer, a0, a1 = (-T.infinity("float32"), 0, 0, 0)
            q0, q1 = (q[slot, head * d + lane], q[slot, head * d + lane + 32])
            for offset in T.serial(T.ceildiv(T.max(end - begin - warp, 0), 4)):
                token = begin + warp + offset * 4
                score = T.alloc_var("float32")
                score = q0 * read(
                    kc, ks, slot, head // (h // kh), token, lane
                ) + q1 * read(kc, ks, slot, head // (h // kh), token, lane + 32)
                for step in T.unroll(5):
                    score = score + shuffle(score, 16 >> step)
                score = broadcast(score) * 0.125
                next_max = T.max(maximum, score)
                correction, probability = (
                    T.exp(maximum - next_max),
                    T.exp(score - next_max),
                )
                a0 = a0 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane
                )
                a1 = a1 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 32
                )
                normalizer = normalizer * correction + probability
                maximum = next_max
            values[warp, lane], values[warp, lane + 32] = (a0, a1)
            if lane == 0:
                maxima[warp], sums[warp] = (maximum, normalizer)
            T.sync_threads()
            if warp == 0:
                merged_max = T.max(
                    T.max(maxima[0], maxima[1]), T.max(maxima[2], maxima[3])
                )
                total = T.alloc_var("float32")
                result0 = T.alloc_var("float32")
                result1 = T.alloc_var("float32")
                total, result0, result1 = (0, 0, 0)
                for other in T.unroll(4):
                    factor = T.if_then_else(
                        end > begin, T.exp(maxima[other] - merged_max), 0
                    )
                    total = total + sums[other] * factor
                    result0 = result0 + values[other, lane] * factor
                    result1 = result1 + values[other, lane + 32] * factor
                base = (index * splits + split) * 66
                out[base + lane], out[base + lane + 32] = (result0, result1)
                if lane == 0:
                    out[base + 64], out[base + 65] = (merged_max, total)
        return out

    return compute


def online_attention(p, read):
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    r, h, kh, d, cap = (p[k] for k in ("r", "h", "kh", "d", "capacity"))
    chunk = p.get("chunk", 1)
    if p.get("optimized") and p.get("provider") == "webgpu" and d == 64:

        @T.macro
        def shuffle(value, offset):
            return T.call_extern(
                "float32", "subgroupShuffleXor", value, T.uint32(offset)
            )

        @T.macro
        def broadcast(value):
            tx = T.get_thread_binding()
            size = T.call_extern("uint32", "tensor_subgroup_size")
            return T.call_extern(
                "float32",
                "subgroupShuffle",
                value,
                T.cast(tx % size // 32 * 32, "uint32"),
            )

        @T.macro
        def attend_fast(q, kc, vc, ks, vs, out, positions, enabled):
            with T.Kernel(h * r, threads=128) as flat_block:
                head = flat_block % h
                row = flat_block // h
                tx = T.get_thread_binding()
                lane, warp = (tx % 32, tx // 32)
                length = T.if_then_else(
                    enabled[row] != 0, T.min(positions[row] + 1, cap), 0
                )
                maxima = T.alloc_shared((4,), "float32")
                sums = T.alloc_shared((4,), "float32")
                values = T.alloc_shared((4, 64), "float32")
                maximum = T.alloc_var("float32")
                normalizer = T.alloc_var("float32")
                a0 = T.alloc_var("float32")
                a1 = T.alloc_var("float32")
                maximum, normalizer, a0, a1 = (-T.infinity("float32"), 0, 0, 0)
                q0, q1 = (
                    q[row, head * d + lane],
                    q[row, head * d + lane + 32],
                )
                for offset in T.serial(T.ceildiv(T.max(length - warp, 0), 4)):
                    token = warp + offset * 4
                    score = T.alloc_var("float32")
                    score = q0 * read(
                        kc, ks, row // chunk, head // (h // kh), token, lane
                    ) + q1 * read(
                        kc, ks, row // chunk, head // (h // kh), token, lane + 32
                    )
                    for step in T.unroll(5):
                        score = score + shuffle(score, 16 >> step)
                    score = broadcast(score) * 0.125
                    next_max = T.max(maximum, score)
                    correction, probability = (
                        T.exp(maximum - next_max),
                        T.exp(score - next_max),
                    )
                    a0 = a0 * correction + probability * read(
                        vc, vs, row // chunk, head // (h // kh), token, lane
                    )
                    a1 = a1 * correction + probability * read(
                        vc, vs, row // chunk, head // (h // kh), token, lane + 32
                    )
                    normalizer = normalizer * correction + probability
                    maximum = next_max
                values[warp, lane], values[warp, lane + 32] = (a0, a1)
                if lane == 0:
                    maxima[warp], sums[warp] = (maximum, normalizer)
                T.sync_threads()
                if warp == 0:
                    merged_max = T.max(
                        T.max(maxima[0], maxima[1]), T.max(maxima[2], maxima[3])
                    )
                    total = T.alloc_var("float32")
                    result0 = T.alloc_var("float32")
                    result1 = T.alloc_var("float32")
                    total, result0, result1 = (0, 0, 0)
                    for other in T.unroll(4):
                        factor = T.if_then_else(
                            length > 0, T.exp(maxima[other] - merged_max), 0
                        )
                        total = total + sums[other] * factor
                        result0 = result0 + values[other, lane] * factor
                        result1 = result1 + values[other, lane + 32] * factor
                    base = row * h * d + head * d
                    out[base + lane] = T.if_then_else(
                        enabled[row] != 0, result0 / total, 0
                    )
                    out[base + lane + 32] = T.if_then_else(
                        enabled[row] != 0, result1 / total, 0
                    )

        return attend_fast

    maximum = tree_reduce(64, "max")
    total = tree_reduce(64)

    @T.macro
    def attend(q, kc, vc, ks, vs, out, positions, enabled):
        with T.Kernel(h * r, threads=64) as flat_block:
            head = flat_block % h
            row = flat_block // h
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((64,), "float32")
            probabilities = T.alloc_shared((64,), "float32")
            running_max = T.alloc_shared((1,), "float32")
            normalizer = T.alloc_shared((1,), "float32")
            factor = T.alloc_shared((1,), "float32")
            accum = T.alloc_var("float32")
            score = T.alloc_var("float32")
            contribution = T.alloc_var("float32")
            accum = 0
            if tx == 0:
                running_max[0] = -T.infinity("float32")
                normalizer[0] = 0
            T.sync_threads()
            for tile in T.serial(
                T.ceildiv(T.min(positions[row] + 1, cap), 64)
                if p.get("optimized")
                else T.ceildiv(cap, 64)
            ):
                position = tile * 64 + tx
                score = 0
                if position < cap:
                    for channel in T.serial(d):
                        score += q[row, head * d + channel] * read(
                            kc, ks, row // chunk, head // (h // kh), position, channel
                        )
                score = T.if_then_else(
                    position < cap and position <= positions[row],
                    score * d ** (-0.5),
                    T.float32(-1e30),
                )
                scratch[tx] = score
                T.sync_threads()
                maximum(scratch, tx)
                if tx == 0:
                    next_max = T.max(running_max[0], scratch[0])
                    factor[0] = T.exp(running_max[0] - next_max)
                    running_max[0] = next_max
                T.sync_threads()
                probabilities[tx] = T.if_then_else(
                    position < cap and position <= positions[row],
                    T.exp(score - running_max[0]),
                    0,
                )
                scratch[tx] = probabilities[tx]
                T.sync_threads()
                total(scratch, tx)
                if tx == 0:
                    normalizer[0] = normalizer[0] * factor[0] + scratch[0]
                T.sync_threads()
                contribution = 0
                for i in T.serial(64):
                    if tile * 64 + i < cap:
                        contribution += probabilities[i] * read(
                            vc, vs, row // chunk, head // (h // kh), tile * 64 + i, tx
                        )
                accum = accum * factor[0] + contribution
                T.sync_threads()
            out[row * h * d + head * d + tx] = T.if_then_else(
                enabled[row] != 0, accum / normalizer[0], 0
            )

    return attend


def attention(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.definition import cache_storage

    p = {**spec.parameters, **schedule}
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    r, d = (p["r"], p["d"])
    if d % 2:
        raise ValueError("portable reference attention requires even head channels")
    h, kh, cap = (p["h"], p["kh"], p["capacity"])
    chunk = p.get("chunk", 1)
    storage = cache_storage(p)
    shape, dtype = (storage.values.shape, storage.values.dtype)
    if len(storage.metadata) != 1:
        raise ValueError("reference attention requires one metadata buffer per cache")
    scale_shape = storage.metadata[0].shape
    quantized = p["kv_dtype"] not in ("float16", "float32")
    if quantized:
        from akas.quantization.kv import get

        from akas.quantization.storage.access import bind_arguments

        codec = get(p["kv_dtype"]).bind(
            (r // chunk, kh, cap, d), provider=p["provider"], access={"chunk": chunk}
        )
        encode = bind_arguments(codec, "write")
        read = bind_arguments(codec, "read")
    else:
        from akas.quantization.storage.rounding import round_values

        rounded = round_values("float16")

        @T.macro
        def read(cache, metadata, slot, head, position, channel):
            return (
                T.cast(cache[slot, head, position, channel], "float32")
                * metadata[slot, head, position, 0]
            )

    total = tree_reduce(d)

    @T.macro
    def attend(q, kc, vc, ks, vs, out, positions, enabled):
        with T.Kernel(h * r, threads=d) as flat_block:
            head = flat_block % h
            row = flat_block // h
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((d,), "float32")
            maximum = T.alloc_shared((1,), "float32")
            normalizer = T.alloc_shared((1,), "float32")
            factor = T.alloc_shared((1,), "float32")
            probability = T.alloc_shared((1,), "float32")
            accum = T.alloc_var("float32")
            accum = 0
            if tx == 0:
                maximum[0] = -T.infinity("float32")
                normalizer[0] = 0
            T.sync_threads()
            for position in T.serial(
                cap if p["provider"] == "webgpu" else T.min(positions[row] + 1, cap)
            ):
                scratch[tx] = q[row, head * d + tx] * read(
                    kc, ks, row // chunk, head // (h // kh), position, tx
                )
                T.sync_threads()
                total(scratch, tx)
                if tx == 0:
                    score = T.if_then_else(
                        position <= positions[row],
                        scratch[0] * d ** (-0.5),
                        T.float32(-1e30),
                    )
                    next_max = T.max(maximum[0], score)
                    factor[0] = T.exp(maximum[0] - next_max)
                    probability[0] = T.if_then_else(
                        position <= positions[row], T.exp(score - next_max), 0
                    )
                    normalizer[0] = normalizer[0] * factor[0] + probability[0]
                    maximum[0] = next_max
                T.sync_threads()
                accum = accum * factor[0] + probability[0] * read(
                    vc, vs, row // chunk, head // (h // kh), position, tx
                )
                T.sync_threads()
            if enabled[row] != 0:
                out[row * h * d + head * d + tx] = accum / normalizer[0]
            else:
                out[row * h * d + head * d + tx] = 0

    if p["provider"] == "webgpu":
        from akas.ops.attention.kernel import online_attention as attention

        attend = attention(p, read)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor(shape, dtype),
        vc: Tensor(shape, dtype),
        ks: Tensor(scale_shape, "float32"),
        vs: Tensor(scale_shape, "float32"),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32", position=5)
        attend(q, kc, vc, ks, vs, out, positions, enabled)
        return out

    compiled = compute
    return compiled.with_attr("tirx.noalias", True) if p.get("optimized") else compiled


def cache_write_single(spec: KernelSpec, schedule: Mapping[str, object]):
    """Write one key or value cache with at most six storage bindings."""
    from akas.ops.attention.definition import cache_storage

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, d = (p["r"], p["d"])
    kh, cap, chunk = (p["kh"], p["capacity"], p["chunk"])
    storage = cache_storage(p)
    shape, dtype = (storage.values.shape, storage.values.dtype)
    scale_shape = storage.metadata[0].shape
    quantized = p["kv_dtype"] not in ("float16", "float32")
    quant = p.get("kv_quant", "e4m3")
    if quantized:
        if p["kv_dtype"] != "fp8" or p["provider"] != "webgpu":
            raise ValueError("single-cache writing supports WebGPU FP8")
        if quant not in ("e4m3", "q8"):
            raise ValueError("unsupported single-cache quantization")
        from akas.kernels.reductions import tree_reduce
        from akas.quantization.storage.e4m3 import portable_scaling

        portable_scale, encode_scaled = portable_scaling()
        maximum = tree_reduce(128, "max")
        blocks = (d + 127) // 128
    elif p.get("provider") == "webgpu":
        from akas.quantization.storage.rounding import round_values

        rounded = round_values("float16")

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        values: Tensor((r, kh * d), "float32"),
        cache: Tensor(shape, dtype),
        scales: Tensor(scale_shape, "float32"),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> tuple[Tensor(shape, dtype), Tensor(scale_shape, "float32")]:
        with T.Kernel(kh * r, threads=128) as flat_block:
            head = flat_block % kh
            row = flat_block // kh
            tx = T.get_thread_binding()
            if quantized:
                scratch = T.alloc_shared((128,), "float32")
                scale = T.alloc_shared((1,), "float32")
                for block in T.serial(blocks):
                    scratch[tx] = T.if_then_else(
                        block * 128 + tx < d,
                        T.abs(values[row, head * d + block * 128 + tx]),
                        0,
                    )
                    T.sync_threads()
                    maximum(scratch, tx)
                    if tx == 0:
                        if quant == "q8":
                            scale[0] = T.max(scratch[0], T.float32(1e-12)) / 127.0
                        else:
                            scale[0] = portable_scale(scratch[0])
                        if enabled[row] != 0:
                            scales[row // chunk, head, positions[row], block] = scale[0]
                    T.sync_threads()
                    if tx < 32 and block * 128 + tx * 4 < d and enabled[row] != 0:
                        word = T.alloc_var("uint32")
                        word = 0
                        for i in T.serial(4):
                            if block * 128 + tx * 4 + i < d:
                                value = values[row, head * d + block * 128 + tx * 4 + i]
                                if quant == "q8":
                                    code = T.max(
                                        -127,
                                        T.min(
                                            127,
                                            T.cast(T.round(value / scale[0]), "int32"),
                                        ),
                                    )
                                    word = word | (
                                        T.cast(code & 255, "uint32") << (i * 8)
                                    )
                                else:
                                    word = word | (
                                        encode_scaled(value, scale[0]) << i * 8
                                    )
                        cache[row // chunk, head, positions[row], block * 32 + tx] = (
                            word
                        )
                    T.sync_threads()
            elif enabled[row] != 0:
                if tx == 0:
                    scales[row // chunk, head, positions[row], 0] = 1
                if tx < d:
                    value = values[row, head * d + tx]
                    cache[row // chunk, head, positions[row], tx] = (
                        rounded(value) if p.get("provider") == "webgpu" else value
                    )
        return cache, scales

    return compute


def cache_write_pair(spec: KernelSpec, schedule: Mapping[str, object]):
    """Write Q8 key/value caches in one dispatch with at most eight bindings."""
    from akas.ops.attention.definition import cache_storage

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, d = (p["r"], p["d"])
    kh, cap, chunk = (p["kh"], p["capacity"], p["chunk"])
    if p["kv_dtype"] != "fp8" or p.get("kv_quant") != "q8":
        raise ValueError("paired cache writing requires the Q8 cache layout")
    from akas.kernels.reductions import tree_reduce

    storage = cache_storage(p)
    shape, dtype = storage.values.shape, storage.values.dtype
    scale_shape = storage.metadata[0].shape
    maximum = tree_reduce(128, "max")
    blocks = (d + 127) // 128

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        keys: Tensor((r, kh * d), "float32"),
        values: Tensor((r, kh * d), "float32"),
        kc: Tensor(shape, dtype),
        vc: Tensor(shape, dtype),
        ks: Tensor(scale_shape, "float32"),
        vs: Tensor(scale_shape, "float32"),
        controls: Tensor(r, "float32"),
    ) -> tuple[
        Tensor(shape, dtype),
        Tensor(shape, dtype),
        Tensor(scale_shape, "float32"),
        Tensor(scale_shape, "float32"),
    ]:
        with T.Kernel(kh * r, threads=128) as flat_block:
            head = flat_block % kh
            row = flat_block // kh
            tx = T.get_thread_binding()
            control = controls[row]
            position = T.cast(control * 0.5, "int32")
            active = T.cast(control, "int32") - 2 * position
            key_scratch = T.alloc_shared((128,), "float32")
            value_scratch = T.alloc_shared((128,), "float32")
            scales = T.alloc_shared((2,), "float32")
            for block in T.serial(blocks):
                key_scratch[tx] = T.if_then_else(
                    block * 128 + tx < d,
                    T.abs(keys[row, head * d + block * 128 + tx]),
                    0,
                )
                value_scratch[tx] = T.if_then_else(
                    block * 128 + tx < d,
                    T.abs(values[row, head * d + block * 128 + tx]),
                    0,
                )
                T.sync_threads()
                maximum(key_scratch, tx)
                maximum(value_scratch, tx)
                if tx == 0:
                    scales[0] = T.max(key_scratch[0], T.float32(1e-12)) / 127.0
                    scales[1] = T.max(value_scratch[0], T.float32(1e-12)) / 127.0
                    if active != 0:
                        ks[row // chunk, head, position, block] = scales[0]
                        vs[row // chunk, head, position, block] = scales[1]
                T.sync_threads()
                if tx < 32 and block * 128 + tx * 4 < d and active != 0:
                    key_word = T.alloc_var("uint32")
                    value_word = T.alloc_var("uint32")
                    key_word = 0
                    value_word = 0
                    for i in T.serial(4):
                        if block * 128 + tx * 4 + i < d:
                            key_code = T.max(
                                -127,
                                T.min(
                                    127,
                                    T.cast(
                                        T.round(
                                            keys[
                                                row,
                                                head * d + block * 128 + tx * 4 + i,
                                            ]
                                            / scales[0]
                                        ),
                                        "int32",
                                    ),
                                ),
                            )
                            value_code = T.max(
                                -127,
                                T.min(
                                    127,
                                    T.cast(
                                        T.round(
                                            values[
                                                row,
                                                head * d + block * 128 + tx * 4 + i,
                                            ]
                                            / scales[1]
                                        ),
                                        "int32",
                                    ),
                                ),
                            )
                            key_word = key_word | (
                                T.cast(key_code & 255, "uint32") << (i * 8)
                            )
                            value_word = value_word | (
                                T.cast(value_code & 255, "uint32") << (i * 8)
                            )
                    kc[row // chunk, head, position, block * 32 + tx] = key_word
                    vc[row // chunk, head, position, block * 32 + tx] = value_word
                T.sync_threads()
        return kc, vc, ks, vs

    return compute


def rotary_cache_q8(spec: KernelSpec, schedule: Mapping[str, object]):
    """Rotate Q in place and write Q8 K/V caches from a fused QKV projection."""
    from akas.ops.attention.definition import cache_storage

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, hq, hk, d = (p[n] for n in ("r", "hq", "hk", "d"))
    rot, cap, stride, blocks = (
        p[n] for n in ("rotary", "capacity", "stride", "blocks")
    )
    chunk = p["chunk"]
    if d != 128 or hq % hk:
        raise ValueError("fused Q8 cache writing requires 128-wide grouped heads")
    storage = cache_storage(p)
    shape, dtype = storage.values.shape, storage.values.dtype
    scale_shape = storage.metadata[0].shape
    from akas.kernels.reductions import tree_reduce

    maximum = tree_reduce(128, "max")
    half = rot // 2
    pair = d // 2 if p.get("full_head_pairs", False) else half
    width = (hq + 2 * hk) * d

    @T.macro
    def rotate(source, row, base, dim, pos, rope):
        frequency = dim % pair
        c0, s0 = (
            rope[pos % stride, frequency],
            rope[pos % stride, frequency + half],
        )
        c1, s1 = (
            rope[stride + pos // stride, frequency],
            rope[stride + pos // stride, frequency + half],
        )
        cosine, sine = c0 * c1 - s0 * s1, s0 * c1 + c0 * s1
        left, right = (
            source[row * width + base + frequency],
            source[row * width + base + frequency + pair],
        )
        return T.if_then_else(
            dim % pair < half and dim < 2 * pair,
            T.if_then_else(
                dim < pair,
                left * cosine - right * sine,
                left * sine + right * cosine,
            ),
            source[row * width + base + dim],
        )

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        qkv: Tensor((r * width,), "float32"),
        kc: Tensor(shape, dtype),
        vc: Tensor(shape, dtype),
        ks: Tensor(scale_shape, "float32"),
        vs: Tensor(scale_shape, "float32"),
        controls: Tensor(r, "float32"),
        rope: Tensor((stride + blocks, rot), "float32"),
    ) -> tuple[
        Tensor((r * width,), "float32"),
        Tensor(shape, dtype),
        Tensor(shape, dtype),
        Tensor(scale_shape, "float32"),
        Tensor(scale_shape, "float32"),
    ]:
        with T.Kernel(T.max(hq, hk) * r, threads=128) as flat:
            head = flat % T.max(hq, hk)
            row = flat // T.max(hq, hk)
            tx = T.get_thread_binding()
            control = controls[row]
            position = T.cast(control * 0.5, "int32")
            active = T.cast(control, "int32") - 2 * position
            pos = T.min(T.max(position, 0), cap - 1)
            q_stage = T.alloc_shared((128,), "float32")
            if head < hk:
                k_base = hq * d + head * d
                v_base = (hq + hk) * d + head * d
                k_value = rotate(qkv, row, k_base, tx, pos, rope)
                v_value = qkv[row * width + v_base + tx]
                key_scratch = T.alloc_shared((128,), "float32")
                value_scratch = T.alloc_shared((128,), "float32")
                rotated_k = T.alloc_shared((128,), "float32")
                rotated_v = T.alloc_shared((128,), "float32")
                scales = T.alloc_shared((2,), "float32")
                rotated_k[tx] = k_value
                rotated_v[tx] = v_value
                key_scratch[tx] = T.abs(k_value)
                value_scratch[tx] = T.abs(v_value)
                T.sync_threads()
                maximum(key_scratch, tx)
                maximum(value_scratch, tx)
                if tx == 0:
                    scales[0] = T.max(key_scratch[0], T.float32(1e-12)) / 127.0
                    scales[1] = T.max(value_scratch[0], T.float32(1e-12)) / 127.0
                    if active != 0:
                        ks[row // chunk, head, position, 0] = scales[0]
                        vs[row // chunk, head, position, 0] = scales[1]
                T.sync_threads()
                if tx < 32 and active != 0:
                    key_word = T.alloc_var("uint32")
                    value_word = T.alloc_var("uint32")
                    key_word = 0
                    value_word = 0
                    for i in T.serial(4):
                        k_code = T.max(
                            -127,
                            T.min(
                                127,
                                T.cast(
                                    T.round(rotated_k[tx * 4 + i] / scales[0]),
                                    "int32",
                                ),
                            ),
                        )
                        v_code = T.max(
                            -127,
                            T.min(
                                127,
                                T.cast(
                                    T.round(rotated_v[tx * 4 + i] / scales[1]),
                                    "int32",
                                ),
                            ),
                        )
                        key_word = key_word | (
                            T.cast(k_code & 255, "uint32") << (i * 8)
                        )
                        value_word = value_word | (
                            T.cast(v_code & 255, "uint32") << (i * 8)
                        )
                    kc[row // chunk, head, position, tx] = key_word
                    vc[row // chunk, head, position, tx] = value_word
            if head < hq:
                q_stage[tx] = qkv[row * width + head * d + tx]
                T.sync_threads()
                frequency = tx % pair
                c0, s0 = (
                    rope[pos % stride, frequency],
                    rope[pos % stride, frequency + half],
                )
                c1, s1 = (
                    rope[stride + pos // stride, frequency],
                    rope[stride + pos // stride, frequency + half],
                )
                cosine, sine = c0 * c1 - s0 * s1, s0 * c1 + c0 * s1
                left, right = q_stage[frequency], q_stage[frequency + pair]
                qkv[row * width + head * d + tx] = T.if_then_else(
                    tx % pair < half and tx < 2 * pair,
                    T.if_then_else(
                        tx < pair,
                        left * cosine - right * sine,
                        left * sine + right * cosine,
                    ),
                    q_stage[tx],
                )
        return qkv, kc, vc, ks, vs

    return compute


def cache_write(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.definition import cache_storage

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, d = (p["r"], p["d"])
    if d % 2:
        raise ValueError("portable reference attention requires even head channels")
    h, kh, cap = (p["h"], p["kh"], p["capacity"])
    chunk = p.get("chunk", 1)
    storage = cache_storage(p)
    shape, dtype = (storage.values.shape, storage.values.dtype)
    if len(storage.metadata) != 1:
        raise ValueError("reference attention requires one metadata buffer per cache")
    scale_shape = storage.metadata[0].shape
    quantized = p["kv_dtype"] not in ("float16", "float32")
    if quantized:
        from akas.quantization.kv import get

        from akas.quantization.storage.access import bind_arguments

        codec = get(p["kv_dtype"]).bind(
            (r // chunk, kh, cap, d), provider=p["provider"], access={"chunk": chunk}
        )
        encode = bind_arguments(codec, "write")
        read = bind_arguments(codec, "read")
    else:
        from akas.quantization.storage.rounding import round_values

        rounded = round_values("float16")

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        keys: Tensor((r, kh * d), "float32"),
        values: Tensor((r, kh * d), "float32"),
        kc: Tensor(shape, dtype),
        vc: Tensor(shape, dtype),
        ks: Tensor(scale_shape, "float32"),
        vs: Tensor(scale_shape, "float32"),
        positions: Tensor(r, "int32"),
        enabled: Tensor(r, "int32"),
    ) -> tuple[
        Tensor(shape, dtype),
        Tensor(shape, dtype),
        Tensor(scale_shape, "float32"),
        Tensor(scale_shape, "float32"),
    ]:
        with T.Kernel(kh * r, threads=128) as flat_block:
            head = flat_block % kh
            row = flat_block // kh
            tx = T.get_thread_binding()
            if quantized:
                encode(
                    keys, values, row, head, positions[row], kc, vc, ks, vs, tx, enabled
                )
            elif enabled[row] != 0:
                if tx == 0:
                    ks[row // chunk, head, positions[row], 0] = 1
                    vs[row // chunk, head, positions[row], 0] = 1
                if tx < d:
                    if p["kv_dtype"] == "float16" and p["provider"] == "webgpu":
                        kc[row // chunk, head, positions[row], tx] = rounded(
                            keys[row, head * d + tx]
                        )
                        vc[row // chunk, head, positions[row], tx] = rounded(
                            values[row, head * d + tx]
                        )
                    else:
                        kc[row // chunk, head, positions[row], tx] = keys[
                            row, head * d + tx
                        ]
                        vc[row // chunk, head, positions[row], tx] = values[
                            row, head * d + tx
                        ]
        return (kc, vc, ks, vs)

    return compute


def rotary_pair(spec: KernelSpec, schedule: Mapping[str, object]):
    """Apply compact rotary reconstruction to query and key projections."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, d, rot, cap, stride, blocks = (
        p[n] for n in ("r", "d", "rotary", "capacity", "stride", "blocks")
    )
    hq, hk = p["hq"], p["hk"]
    half = rot // 2
    pair = d // 2 if p.get("full_head_pairs", False) else half
    width = (hq + hk) * d

    @T.macro
    def rotate(source, row, head_width, column, pos, fine, coarse):
        dim = column % d
        frequency = dim % pair
        c0, s0 = (
            fine[pos % stride, frequency],
            fine[pos % stride, frequency + half],
        )
        c1, s1 = (
            coarse[pos // stride, frequency],
            coarse[pos // stride, frequency + half],
        )
        cosine, sine = c0 * c1 - s0 * s1, s0 * c1 + c0 * s1
        base = column - dim
        left, right = (
            source[row * head_width + base + frequency],
            source[row * head_width + base + frequency + pair],
        )
        return T.if_then_else(
            dim % pair < half and dim < 2 * pair,
            T.if_then_else(
                dim < pair,
                left * cosine - right * sine,
                left * sine + right * cosine,
            ),
            source[row * head_width + column],
        )

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r * hq * d,), "float32"),
        k: Tensor((r * hk * d,), "float32"),
        qr: Tensor((r, hq * d), "float32"),
        kr: Tensor((r, hk * d), "float32"),
        positions: Tensor((r,), "int32"),
        fine: Tensor((stride, rot), "float32"),
        coarse: Tensor((blocks, rot), "float32"),
    ) -> tuple[Tensor((r, hq * d), "float32"), Tensor((r, hk * d), "float32")]:
        with T.Kernel(T.ceildiv(r * width, 256), threads=256) as block:
            for thread in T.Parallel(256):
                index = block * 256 + thread
                if index < r * width:
                    row = index // width
                    column = index % width
                    pos = T.min(T.max(positions[row], 0), cap - 1)
                    if column < hq * d:
                        qr[row, column] = rotate(
                            q, row, hq * d, column, pos, fine, coarse
                        )
                    else:
                        source_column = column - hq * d
                        kr[row, source_column] = rotate(
                            k, row, hk * d, source_column, pos, fine, coarse
                        )
        return qr, kr

    return compute


def rope(spec: KernelSpec, schedule: Mapping[str, object]):
    # Approximate frequency exponentiation exceeds the existing numerical
    # tolerance even below 2048 positions. Reuse compensated phase generation.
    return precise_rope(spec, schedule, force=True)


def precise_rope(spec: KernelSpec, schedule: Mapping[str, object], *, force=False):
    import math
    import struct

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, d = (p["r"], p["d"])
    if d % 2:
        raise ValueError("portable reference attention requires even head channels")
    h, theta = (p["h"], p["theta"])
    precise = (
        force or p.get("position_limit", 0) > 8192 or p.get("provider") == "webgpu"
    )
    fma = "fma" if p.get("provider") == "webgpu" else "fmaf"

    # DSPARK-EXPERIMENTAL
    def single(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    frequencies = tuple(theta ** (-2 * i / d) for i in range(d // 2))
    high = tuple(single(value) for value in frequencies)
    low = tuple(single(value - rounded) for value, rounded in zip(frequencies, high))
    tau_high = single(2 * math.pi)
    tau_low = single(2 * math.pi - tau_high)
    digits = max(
        1, ((max(1, p.get("position_limit", 131072)) - 1).bit_length() + 3) // 4
    )
    phases = tuple(
        single(math.remainder(frequency * (16**digit), 2 * math.pi))
        for digit in range(digits)
        for frequency in frequencies
    )

    # DSPARK-EXPERIMENTAL
    def exact(value):
        if p.get("provider") == "webgpu":
            bits = struct.unpack("<I", struct.pack("<f", value))[0]
            # Keep bit patterns opaque to TIR constant folding and WGSL printers.
            return T.call_extern("float32", "bitcast<f32>", T.uint32(bits))
        return T.float32(value)

    # DSPARK-EXPERIMENTAL
    def constant(index, values):
        # DSPARK-EXPERIMENTAL
        def select(begin, end):
            if end - begin == 1:
                return exact(values[begin])
            middle = (begin + end) // 2
            return T.if_then_else(
                index < middle, select(begin, middle), select(middle, end)
            )

        return select(0, len(values))

    @T.macro
    def product_error(integer, coefficient, rounded):
        high_integer = integer >> 6 << 6
        a_high = T.cast(high_integer, "float32")
        a_low = T.cast(integer - high_integer, "float32")
        b_high = T.reinterpret(
            "float32", T.reinterpret("uint32", coefficient) & T.uint32(0xFFFFF000)
        )
        b_low = coefficient - b_high
        return (
            (a_high * b_high - rounded) + a_high * b_low + a_low * b_high
        ) + a_low * b_low

    if p.get("rope_heads_per_block", False):

        # DSPARK-EXPERIMENTAL
        @kernel
        def compute(
            x: Tensor((r * h * d,), "float32"), positions: Tensor((r,), "int32")
        ) -> Tensor((r, h * d), "float32"):
            out = output((r, h * d), "float32", position=1)
            with T.Kernel(r, threads=256) as row:
                tx = T.get_thread_binding()
                ch = tx % d
                head_lane = tx // d
                half = ch % (d // 2)
                position = T.cast(positions[row], "float32")
                frequency = constant(half, high)
                leading = position * frequency
                trailing = T.call_extern(
                    "float32", fma, position, frequency, -leading
                ) + position * constant(half, low)
                turns = T.cast(T.floor(leading / (2 * math.pi) + 0.5), "int32")
                angle = T.call_extern(
                    "float32",
                    fma,
                    -T.cast(turns, "float32"),
                    T.float32(tau_high),
                    leading,
                ) + (trailing - T.cast(turns, "float32") * tau_low)
                cosine = T.cos(angle)
                sine = T.sin(angle)
                for step in T.unroll(T.ceildiv(h, 4)):
                    head = step * 4 + head_lane
                    if head < h:
                        left = x[(row * h + head) * d + half]
                        right = x[(row * h + head) * d + half + d // 2]
                        out[row, head * d + ch] = T.if_then_else(
                            ch < d // 2,
                            left * cosine - right * sine,
                            left * sine + right * cosine,
                        )
            return out

        return compute

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * h * d,), "float32"), positions: Tensor((r,), "int32")
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32", position=1)
        with T.Kernel(h * r, threads=max(64, d)) as flat_block:
            head = flat_block % h
            row = flat_block // h
            tx = T.get_thread_binding()
            half = tx % (d // 2)
            angle = T.alloc_var("float32")
            if precise:
                position = T.cast(positions[row], "float32")
                frequency = T.alloc_var("float32")
                leading = T.alloc_var("float32")
                trailing = T.alloc_var("float32")
                turns = T.alloc_var("int32")
                if p.get("provider") == "webgpu":
                    # Form bounded angles from base-16 position digits. Large
                    # float products lose their low bits, and Vulkan drivers may
                    # contract the compensated product's cancellation sequence.
                    angle = 0
                    for digit in T.unroll(digits):
                        coefficient = constant(half + digit * (d // 2), phases)
                        angle = (
                            angle
                            + T.cast((positions[row] >> (digit * 4)) & 15, "float32")
                            * coefficient
                        )
                        angle = angle - T.floor(angle / (2 * math.pi) + 0.5) * exact(
                            tau_high
                        )
                else:
                    frequency = constant(half, high)
                    leading = position * frequency
                    trailing = T.call_extern(
                        "float32", fma, position, frequency, -leading
                    ) + position * constant(half, low)
                    turns = T.cast(T.floor(leading / (2 * math.pi) + 0.5), "int32")
                    angle = T.call_extern(
                        "float32",
                        fma,
                        -T.cast(turns, "float32"),
                        T.float32(tau_high),
                        leading,
                    ) + (trailing - T.cast(turns, "float32") * tau_low)
            else:
                angle = T.cast(positions[row], "float32") * T.exp(
                    -(math.log(theta) * 2 / d) * half
                )
            left = x[(row * h + head) * d + half]
            right = x[(row * h + head) * d + half + d // 2]
            cosine = T.alloc_var("float32")
            sine = T.alloc_var("float32")
            if p.get("provider") == "webgpu":
                # Vulkan sin/cos accuracy varies by driver. After compensated
                # reduction to [-pi, pi], reflect into [-pi/2, pi/2] and use
                # bounded polynomials rather than the approximate intrinsics.
                reduced = T.alloc_var("float32")
                square = T.alloc_var("float32")
                reduced = T.min(T.abs(angle), T.float32(math.pi) - T.abs(angle))
                square = reduced * reduced
                sine = reduced * (
                    1
                    + square
                    * (
                        -1 / 6
                        + square
                        * (
                            1 / 120
                            + square
                            * (-1 / 5040 + square * (1 / 362880 - square / 39916800))
                        )
                    )
                )
                cosine = 1 + square * (
                    -1 / 2
                    + square
                    * (
                        1 / 24
                        + square
                        * (
                            -1 / 720
                            + square
                            * (1 / 40320 + square * (-1 / 3628800 + square / 479001600))
                        )
                    )
                )
                sine = T.if_then_else(angle < 0, -sine, sine)
                cosine = T.if_then_else(T.abs(angle) > math.pi / 2, -cosine, cosine)
            else:
                cosine = T.cos(angle)
                sine = T.sin(angle)
            out[row, head * d + tx] = T.if_then_else(
                tx < d // 2,
                left * cosine - right * sine,
                left * sine + right * cosine,
            )
        return out

    return compute


# DSPARK-EXPERIMENTAL
def rope_interleaved(spec: KernelSpec, schedule: Mapping[str, object]):
    """Apply non-NeoX rotary to adjacent channel pairs."""
    import math
    import struct

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, d = (p["r"], p["d"])
    if d % 2:
        raise ValueError("interleaved rotary requires even head channels")
    h, theta = (p["h"], p["theta"])
    precise = p.get("position_limit", 0) > 8192 or p.get("provider") == "webgpu"
    fma = "fma" if p.get("provider") == "webgpu" else "fmaf"

    # DSPARK-EXPERIMENTAL
    def single(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    frequencies = tuple(theta ** (-2 * i / d) for i in range(d // 2))
    high = tuple(single(value) for value in frequencies)
    low = tuple(single(value - rounded) for value, rounded in zip(frequencies, high))
    tau_high = single(2 * math.pi)
    tau_low = single(2 * math.pi - tau_high)
    digits = max(
        1, ((max(1, p.get("position_limit", 131072)) - 1).bit_length() + 3) // 4
    )
    phases = tuple(
        single(math.remainder(frequency * (16**digit), 2 * math.pi))
        for digit in range(digits)
        for frequency in frequencies
    )

    # DSPARK-EXPERIMENTAL
    def exact(value):
        if p.get("provider") == "webgpu":
            bits = struct.unpack("<I", struct.pack("<f", value))[0]
            return T.call_extern("float32", "bitcast<f32>", T.uint32(bits))
        return T.float32(value)

    # DSPARK-EXPERIMENTAL
    def constant(index, values):
        # DSPARK-EXPERIMENTAL
        def select(begin, end):
            if end - begin == 1:
                return exact(values[begin])
            middle = (begin + end) // 2
            return T.if_then_else(
                index < middle, select(begin, middle), select(middle, end)
            )

        return select(0, len(values))

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * h * d,), "float32"), positions: Tensor((r,), "int32")
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32", position=1)
        with T.Kernel(h * r, threads=max(64, d)) as flat_block:
            head = flat_block % h
            row = flat_block // h
            tx = T.get_thread_binding()
            pair = tx // 2
            angle = T.alloc_var("float32")
            if precise:
                position = T.cast(positions[row], "float32")
                leading = T.alloc_var("float32")
                trailing = T.alloc_var("float32")
                turns = T.alloc_var("int32")
                if p.get("provider") == "webgpu":
                    angle = 0
                    for digit in T.unroll(digits):
                        coefficient = constant(pair + digit * (d // 2), phases)
                        angle = (
                            angle
                            + T.cast((positions[row] >> (digit * 4)) & 15, "float32")
                            * coefficient
                        )
                        angle = angle - T.floor(angle / (2 * math.pi) + 0.5) * exact(
                            tau_high
                        )
                else:
                    frequency = constant(pair, high)
                    leading = position * frequency
                    trailing = T.call_extern(
                        "float32", fma, position, frequency, -leading
                    ) + position * constant(pair, low)
                    turns = T.cast(T.floor(leading / (2 * math.pi) + 0.5), "int32")
                    angle = T.call_extern(
                        "float32",
                        fma,
                        -T.cast(turns, "float32"),
                        T.float32(tau_high),
                        leading,
                    ) + (trailing - T.cast(turns, "float32") * tau_low)
            else:
                angle = T.cast(positions[row], "float32") * T.exp(
                    -(math.log(theta) * 2 / d) * pair
                )
            cosine = T.alloc_var("float32")
            sine = T.alloc_var("float32")
            if p.get("provider") == "webgpu":
                reduced = T.alloc_var("float32")
                square = T.alloc_var("float32")
                reduced = T.min(T.abs(angle), T.float32(math.pi) - T.abs(angle))
                square = reduced * reduced
                sine = reduced * (
                    1
                    + square
                    * (
                        -1 / 6
                        + square
                        * (
                            1 / 120
                            + square
                            * (-1 / 5040 + square * (1 / 362880 - square / 39916800))
                        )
                    )
                )
                cosine = 1 + square * (
                    -1 / 2
                    + square
                    * (
                        1 / 24
                        + square
                        * (
                            -1 / 720
                            + square
                            * (1 / 40320 + square * (-1 / 3628800 + square / 479001600))
                        )
                    )
                )
                sine = T.if_then_else(angle < 0, -sine, sine)
                cosine = T.if_then_else(T.abs(angle) > math.pi / 2, -cosine, cosine)
            else:
                cosine = T.cos(angle)
                sine = T.sin(angle)
            left = x[(row * h + head) * d + pair * 2]
            right = x[(row * h + head) * d + pair * 2 + 1]
            out[row, head * d + tx] = T.if_then_else(
                tx % 2 == 0,
                left * cosine - right * sine,
                left * sine + right * cosine,
            )
        return out

    return compute


def attention_flat(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r = p.get("r", 1)
    h, kh, d, cap = (p["h"], p["kh"], p["d"], p["cap"])
    if r == 1:

        # DSPARK-EXPERIMENTAL
        @kernel
        def compute(
            q: Tensor((r * h * d,), "float32"),
            kc: Tensor((cap * kh * d,), "float16"),
            vc: Tensor((cap * kh * d,), "float16"),
            pos: Tensor((2,), "int32"),
        ) -> Tensor((r * h * d,), "float32"):
            out = output((r * h * d,), "float32", position=3)
            with T.Kernel(h, threads=128) as head:
                dots = T.alloc_fragment((64, d), "float32")
                scores = T.alloc_fragment((64,), "float32")
                products = T.alloc_fragment((64, d), "float32")
                partial = T.alloc_fragment((d,), "float32")
                result = T.alloc_fragment((d,), "float32")
                maximum = T.alloc_fragment((1,), "float32")
                previous = T.alloc_fragment((1,), "float32")
                normalizer = T.alloc_fragment((1,), "float32")
                total = T.alloc_fragment((1,), "float32")
                T.fill(maximum, -T.infinity("float32"))
                T.clear(result)
                T.clear(normalizer)
                for tile in T.serial(T.ceildiv(pos[0] + 1, 64)):
                    for i, j in T.Parallel(64, d):
                        dots[i, j] = q[head * d + j] * T.cast(
                            kc[((tile * 64 + i) * kh + head // (h // kh)) * d + j],
                            "float32",
                        )
                    T.reduce_sum(dots, scores, dim=1)
                    T.copy(maximum, previous)
                    for i in T.Parallel(64):
                        scores[i] = T.if_then_else(
                            tile * 64 + i <= pos[0],
                            scores[i] * d ** (-0.5),
                            -T.infinity("float32"),
                        )
                    T.reduce_max(scores, maximum, dim=0, clear=False)
                    for i in T.Parallel(64):
                        scores[i] = T.exp(scores[i] - maximum[0])
                    T.reduce_sum(scores, total, dim=0)
                    normalizer[0] = (
                        normalizer[0] * T.exp(previous[0] - maximum[0]) + total[0]
                    )
                    for i, j in T.Parallel(64, d):
                        products[i, j] = scores[i] * T.cast(
                            vc[((tile * 64 + i) * kh + head // (h // kh)) * d + j],
                            "float32",
                        )
                    T.reduce_sum(products, partial, dim=0)
                    for j in T.Parallel(d):
                        result[j] = (
                            result[j] * T.exp(previous[0] - maximum[0]) + partial[j]
                        )
                for j in T.Parallel(d):
                    out[head * d + j] = result[j] / normalizer[0]
            return out

        return compute

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r * h * d,), "float32"),
        kc: Tensor((cap * kh * d,), "float16"),
        vc: Tensor((cap * kh * d,), "float16"),
        pos: Tensor((2,), "int32"),
    ) -> Tensor((r * h * d,), "float32"):
        out = output((r * h * d,), "float32", position=3)
        with T.Kernel(T.ceildiv(r, 32), h, threads=128) as (bx, head):
            query = T.alloc_shared((32, d), "float16")
            key = T.alloc_shared((64, d), "float16")
            value = T.alloc_shared((64, d), "float16")
            prob = T.alloc_shared((32, 64), "float16")
            scores = T.alloc_fragment((32, 64), "float32")
            result = T.alloc_fragment((32, d), "float32")
            maximum = T.alloc_fragment((32,), "float32")
            previous = T.alloc_fragment((32,), "float32")
            factor = T.alloc_fragment((32,), "float32")
            normalizer = T.alloc_fragment((32,), "float32")
            total = T.alloc_fragment((32,), "float32")
            for i, j in T.Parallel(32, d):
                query[i, j] = T.if_then_else(
                    bx * 32 + i < r, q[((bx * 32 + i) * h + head) * d + j], 0
                )
            T.clear(result)
            T.clear(normalizer)
            T.fill(maximum, -T.infinity("float32"))
            for tile in T.serial(T.ceildiv(pos[0] + T.min(r, (bx + 1) * 32), 64)):
                for i, j in T.Parallel(64, d):
                    key[i, j] = kc[((tile * 64 + i) * kh + head // (h // kh)) * d + j]
                    value[i, j] = vc[((tile * 64 + i) * kh + head // (h // kh)) * d + j]
                T.gemm(query, key, scores, transpose_B=True, clear_accum=True)
                T.copy(maximum, previous)
                for i, j in T.Parallel(32, 64):
                    scores[i, j] = T.if_then_else(
                        tile * 64 + j <= pos[0] + bx * 32 + i,
                        scores[i, j] * d ** (-0.5),
                        -T.infinity("float32"),
                    )
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(32):
                    factor[i] = T.exp(previous[i] - maximum[i])
                for i, j in T.Parallel(32, 64):
                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                T.reduce_sum(scores, total, dim=1)
                for i in T.Parallel(32):
                    normalizer[i] = normalizer[i] * factor[i] + total[i]
                for i, j in T.Parallel(32, d):
                    result[i, j] *= factor[i]
                T.copy(scores, prob)
                T.gemm(prob, value, result)
            for i, j in T.Parallel(32, d):
                if bx * 32 + i < r:
                    out[((bx * 32 + i) * h + head) * d + j] = T.if_then_else(
                        bx * 32 + i < pos[1], result[i, j] / normalizer[i], 0
                    )
        return out

    return compute


def prepare_flat(spec: KernelSpec, schedule: Mapping[str, object]):
    import math

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r = p.get("r", 1)
    h, kh, d, cap = (p["h"], p["kh"], p["d"], p["cap"])
    eps, theta = (p["eps"], p["theta"])

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r * h * d,), "float32"),
        k: Tensor((r * kh * d,), "float32"),
        v: Tensor((r * kh * d,), "float32"),
        qw: Tensor((d,), "float32"),
        kw: Tensor((d,), "float32"),
        kc: Tensor((cap * kh * d,), "float16"),
        vc: Tensor((cap * kh * d,), "float16"),
        pos: Tensor((2,), "int32"),
    ) -> tuple[
        Tensor((r * h * d,), "float32"),
        Tensor((cap * kh * d,), "float16"),
        Tensor((cap * kh * d,), "float16"),
    ]:
        qo = output((r * h * d,), "float32", position=5)
        with T.Kernel(h * r, threads=64) as flat_block:
            head = flat_block % h
            row = flat_block // h
            square = T.alloc_fragment((d,), "float32")
            total = T.alloc_fragment((1,), "float32")
            norm = T.alloc_shared((d,), "float32")
            for i in T.Parallel(d):
                square[i] = q[(row * h + head) * d + i] * q[(row * h + head) * d + i]
            T.reduce_sum(square, total, dim=0)
            for i in T.Parallel(d):
                norm[i] = (
                    q[(row * h + head) * d + i] * T.rsqrt(total[0] / d + eps) * qw[i]
                )
            for i in T.Parallel(d // 2):
                angle = T.cast(pos[0] + row, "float32") * T.exp(
                    -(math.log(theta) * 2 / d) * i
                )
                qo[(row * h + head) * d + i] = norm[i] * T.cos(angle) - norm[
                    i + d // 2
                ] * T.sin(angle)
                qo[(row * h + head) * d + i + d // 2] = norm[i] * T.sin(angle) + norm[
                    i + d // 2
                ] * T.cos(angle)
            if head < kh:
                for i in T.Parallel(d):
                    square[i] = (
                        k[(row * kh + head) * d + i] * k[(row * kh + head) * d + i]
                    )
                T.reduce_sum(square, total, dim=0)
                for i in T.Parallel(d):
                    norm[i] = (
                        k[(row * kh + head) * d + i]
                        * T.rsqrt(total[0] / d + eps)
                        * kw[i]
                    )
                    if row < pos[1]:
                        vc[((pos[0] + row) * kh + head) * d + i] = v[
                            (row * kh + head) * d + i
                        ]
                for i in T.Parallel(d // 2):
                    angle = T.cast(pos[0] + row, "float32") * T.exp(
                        -(math.log(theta) * 2 / d) * i
                    )
                    if row < pos[1]:
                        kc[((pos[0] + row) * kh + head) * d + i] = norm[i] * T.cos(
                            angle
                        ) - norm[i + d // 2] * T.sin(angle)
                        kc[((pos[0] + row) * kh + head) * d + i + d // 2] = norm[
                            i
                        ] * T.sin(angle) + norm[i + d // 2] * T.cos(angle)
        return (qo, kc, vc)

    return compute


def chunk_active(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    slots, chunk = (p["slots"], p["chunk"])

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(lengths: Tensor((slots,), "int32")) -> Tensor(
        (slots * chunk,), "int32"
    ):
        out = output((slots * chunk,), "int32")
        with T.Kernel(T.ceildiv(slots * chunk, 64), threads=64) as block:
            row = block * 64 + T.get_thread_binding()
            if row < slots * chunk:
                out[row] = T.if_then_else(row % chunk < lengths[row // chunk], 1, 0)
        return out

    return compute


def cache_normalization(p, query):
    import math
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "cap"))
    heads = h if query else kh
    eps, angle_scale = (p["eps"], math.log(p["theta"]) * 2 / d)

    @T.macro
    def normalize(x, w, out, pos, v=None, vc=None):
        with T.Kernel(heads * r, threads=64) as flat_block:
            head = flat_block % heads
            row = flat_block // heads
            square = T.alloc_fragment((d,), "float32")
            total = T.alloc_fragment((1,), "float32")
            norm = T.alloc_shared((d,), "float32")
            for i in T.Parallel(d):
                square[i] = (
                    x[(row * heads + head) * d + i] * x[(row * heads + head) * d + i]
                )
            T.reduce_sum(square, total, dim=0)
            for i in T.Parallel(d):
                norm[i] = (
                    x[(row * heads + head) * d + i] * T.rsqrt(total[0] / d + eps) * w[i]
                )
                if not query:
                    if row < pos[1]:
                        vc[((pos[0] + row) * kh + head) * d + i] = v[
                            (row * kh + head) * d + i
                        ]
            for i in T.Parallel(d // 2):
                angle = T.cast(pos[0] + row, "float32") * T.exp(-angle_scale * i)
                if query:
                    out[(row * heads + head) * d + i] = norm[i] * T.cos(angle) - norm[
                        i + d // 2
                    ] * T.sin(angle)
                    out[(row * heads + head) * d + i + d // 2] = norm[i] * T.sin(
                        angle
                    ) + norm[i + d // 2] * T.cos(angle)
                elif row < pos[1]:
                    out[((pos[0] + row) * heads + head) * d + i] = norm[i] * T.cos(
                        angle
                    ) - norm[i + d // 2] * T.sin(angle)
                    out[((pos[0] + row) * heads + head) * d + i + d // 2] = norm[
                        i
                    ] * T.sin(angle) + norm[i + d // 2] * T.cos(angle)

    if query:

        # DSPARK-EXPERIMENTAL
        @kernel
        def compute(
            q: Tensor(r * h * d, "float32"),
            qw: Tensor(d, "float32"),
            pos: Tensor(2, "int32"),
        ) -> Tensor(r * h * d, "float32"):
            qo = output(r * h * d, "float32", position=2)
            normalize(q, qw, qo, pos)
            return qo

        return compute

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        k: Tensor(r * kh * d, "float32"),
        v: Tensor(r * kh * d, "float32"),
        kw: Tensor(d, "float32"),
        kc: Tensor(cap * kh * d, "float16"),
        vc: Tensor(cap * kh * d, "float16"),
        pos: Tensor(2, "int32"),
    ) -> tuple[Tensor(cap * kh * d, "float16"), Tensor(cap * kh * d, "float16")]:
        normalize(k, kw, kc, pos, v, vc)
        return (kc, vc)

    return compute


def rotary_partial(spec, schedule):
    """Split-half rotary embedding of a leading subspace, leaving the tail intact."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d, rot, theta = (p[k] for k in ("r", "h", "d", "rotary", "theta"))
    import math

    # CUDA double argument reduction preserves the phase at million-token positions.
    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * h * d,), "float32"), positions: Tensor((r,), "int32")
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32", position=1)
        with T.Kernel(h * r, threads=d) as flat_block:
            head = flat_block % h
            row = flat_block // h
            tx = T.get_thread_binding()
            if tx < rot:
                half = tx % (rot // 2)
                frequency = T.exp(
                    T.cast(half, "float64") * (-2 * math.log(theta) / rot)
                )
                angle = T.cast(positions[row], "float64") * frequency
                cosine = T.cast(T.cos(angle), "float32")
                sine = T.cast(T.sin(angle), "float32")
                left = x[(row * h + head) * d + half]
                right = x[(row * h + head) * d + half + rot // 2]
                out[row, head * d + tx] = T.if_then_else(
                    tx < rot // 2,
                    left * cosine - right * sine,
                    left * sine + right * cosine,
                )
            else:
                out[row, head * d + tx] = x[(row * h + head) * d + tx]
        return out

    return compute


def window_cache(spec, schedule):
    """Write a chunk to a circular cache without dropping keys needed by its first query."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, kh, d, cap, chunk = (p[k] for k in ("r", "kh", "d", "capacity", "chunk"))
    shape = (r // chunk, kh, cap, d)
    if p.get("provider") == "webgpu":
        from akas.quantization.storage.rounding import round_values

        rounded = round_values("float16")

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        keys: Tensor((r, kh * d), "float32"),
        values: Tensor((r, kh * d), "float32"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> tuple[Tensor(shape, "float16"), Tensor(shape, "float16")]:
        with T.Kernel(kh * r, threads=d) as flat_block:
            head = flat_block % kh
            row = flat_block // kh
            tx = T.get_thread_binding()
            if enabled[row] != 0:
                if p.get("provider") == "webgpu":
                    kc[row // chunk, head, positions[row] % cap, tx] = rounded(
                        keys[row, head * d + tx]
                    )
                    vc[row // chunk, head, positions[row] % cap, tx] = rounded(
                        values[row, head * d + tx]
                    )
                else:
                    kc[row // chunk, head, positions[row] % cap, tx] = keys[
                        row, head * d + tx
                    ]
                    vc[row // chunk, head, positions[row] % cap, tx] = values[
                        row, head * d + tx
                    ]
        return kc, vc

    return compute


def qkv_split(spec, schedule):
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, kh, d = (p[k] for k in ("r", "h", "kh", "d"))
    width = (h + 2 * kh) * d

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * width,), "float32"),
    ) -> tuple[
        Tensor((r * h * d,), "float32"),
        Tensor((r * kh * d,), "float32"),
        Tensor((r, kh * d), "float32"),
    ]:
        q = output((r * h * d,), "float32")
        k = output((r * kh * d,), "float32")
        v = output((r, kh * d), "float32")
        with T.Kernel(r, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < h * d:
                    q[row * h * d + col] = x[row * width + col]
                elif col < (h + kh) * d:
                    k[row * kh * d + col - h * d] = x[row * width + col]
                elif col < width:
                    v[row, col - (h + kh) * d] = x[row * width + col]
        return q, k, v

    return compute


def window_merge(spec, schedule):
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d, splits = (p[k] for k in ("r", "h", "d", "splits"))

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        parts: Tensor((r * h * splits * (d + 2),), "float32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * d,), "float32"):
        out = output((r * h * d,), "float32", position=1)
        with T.Kernel(r * h, threads=128) as index:
            maxima = T.alloc_fragment((splits,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            sums = T.alloc_fragment((splits,), "float32")
            normalizer = T.alloc_fragment((1,), "float32")
            products = T.alloc_fragment((splits, d), "float32")
            result = T.alloc_fragment((d,), "float32")
            for i in T.Parallel(splits):
                maxima[i] = parts[(index * splits + i) * (d + 2) + d]
            T.reduce_max(maxima, maximum, dim=0)
            for i in T.Parallel(splits):
                sums[i] = parts[(index * splits + i) * (d + 2) + d + 1] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(sums, normalizer, dim=0)
            for i, j in T.Parallel(splits, d):
                products[i, j] = parts[(index * splits + i) * (d + 2) + j] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(products, result, dim=0)
            for j in T.Parallel(d):
                out[index * d + j] = T.if_then_else(
                    enabled[index // h] != 0, result[j] / T.max(normalizer[0], 1e-30), 0
                )
        return out

    return compute


def rotary_table(spec, schedule):
    """Apply a shared high-precision rotary table using F32 reads and products."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d, rot, cap = (p[n] for n in ("r", "h", "d", "rotary", "capacity"))

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * h * d,), "float32"),
        positions: Tensor((r,), "int32"),
        table: Tensor((cap, rot), "float32"),
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32", position=1)
        with T.Kernel(h * r, threads=d) as flat_block:
            head = flat_block % h
            row = flat_block // h
            tx = T.get_thread_binding()
            position = T.min(T.max(positions[row], 0), cap - 1)
            if tx < rot:
                half = tx % (rot // 2)
                left = x[(row * h + head) * d + half]
                right = x[(row * h + head) * d + half + rot // 2]
                co = table[position, half]
                si = table[position, half + rot // 2]
                out[row, head * d + tx] = T.if_then_else(
                    tx < rot // 2, left * co - right * si, left * si + right * co
                )
            else:
                out[row, head * d + tx] = x[(row * h + head) * d + tx]
        return out

    return compute


def rotary_compact(spec, schedule):
    """Reconstruct absolute phases from fine and coarse F32 rotations."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d, rot, cap, stride, blocks = (
        p[n] for n in ("r", "h", "d", "rotary", "capacity", "stride", "blocks")
    )
    half = rot // 2
    pair = d // 2 if p.get("full_head_pairs", False) else half

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * h * d,), "float32"),
        positions: Tensor((r,), "int32"),
        fine: Tensor((stride, rot), "float32"),
        coarse: Tensor((blocks, rot), "float32"),
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32", position=1)
        with T.Kernel(T.ceildiv(r * h * d, 256), threads=256) as block:
            for thread in T.Parallel(256):
                index = block * 256 + thread
                if index < r * h * d:
                    row, dim = index // (h * d), index % d
                    if dim % pair < half and dim < 2 * pair:
                        pos = T.min(T.max(positions[row], 0), cap - 1)
                        column = dim % pair
                        c0, s0 = (
                            fine[pos % stride, column],
                            fine[pos % stride, column + half],
                        )
                        c1, s1 = (
                            coarse[pos // stride, column],
                            coarse[pos // stride, column + half],
                        )
                        cosine, sine = c0 * c1 - s0 * s1, s0 * c1 + c0 * s1
                        base = index - dim
                        left, right = x[base + column], x[base + column + pair]
                        out[row, index % (h * d)] = T.if_then_else(
                            dim < pair,
                            left * cosine - right * sine,
                            left * sine + right * cosine,
                        )
                    else:
                        out[row, index % (h * d)] = x[index]
        return out

    return compute


def qkv_rotary_cache(spec, schedule):
    """Split projected QKV, apply compact RoPE and write final F16 storage."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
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
    width = (h + 2 * kh) * d
    shape = (r // chunk, kh, cap, d)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r * width,), "float32"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
        fine: Tensor((stride, rot), "float32"),
        coarse: Tensor((blocks, rot), "float32"),
    ) -> tuple[
        Tensor((r, h * d), "float16"),
        Tensor(shape, "float16"),
        Tensor(shape, "float16"),
    ]:
        q = output((r, h * d), "float16", position=1)
        with T.Kernel(T.ceildiv(r * width, 256), threads=256) as block:
            for lane in T.Parallel(256):
                index = block * 256 + lane
                if index < r * width:
                    row, column = index // width, index % width
                    head, channel = column // d, column % d
                    if enabled[row] != 0:
                        value = T.alloc_var("float32")
                        value = x[index]
                        if (head < h + kh) & (channel < rot):
                            pos = T.min(T.max(positions[row], 0), context - 1)
                            frequency = channel % (rot // 2)
                            c0, s0 = (
                                fine[pos % stride, frequency],
                                fine[pos % stride, frequency + rot // 2],
                            )
                            c1, s1 = (
                                coarse[pos // stride, frequency],
                                coarse[pos // stride, frequency + rot // 2],
                            )
                            cosine, sine = c0 * c1 - s0 * s1, s0 * c1 + c0 * s1
                            pair = row * width + head * d + frequency
                            value = T.if_then_else(
                                channel < rot // 2,
                                x[pair] * cosine - x[pair + rot // 2] * sine,
                                x[pair] * sine + x[pair + rot // 2] * cosine,
                            )
                        if head < h:
                            q[row, column] = value
                        elif head < h + kh:
                            kc[
                                row // chunk,
                                head - h,
                                (
                                    row % chunk
                                    if p.get("current_chunk", False)
                                    else positions[row] % cap
                                ),
                                channel,
                            ] = value
                        else:
                            vc[
                                row // chunk,
                                head - h - kh,
                                (
                                    row % chunk
                                    if p.get("current_chunk", False)
                                    else positions[row] % cap
                                ),
                                channel,
                            ] = value
                    elif head < h:
                        q[row, column] = 0
        return q, kc, vc

    return compute


def window_cache_tail(spec, schedule):
    """Commit only the live chunk suffix after attention consumes the old ring."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel

    p = {**spec.parameters, **schedule}
    r, kh, d, cap, chunk = (p[n] for n in ("r", "kh", "d", "capacity", "chunk"))
    shape = (r // chunk, kh, cap, d)
    current_shape = (r // chunk, kh, chunk, d)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        current_k: Tensor(current_shape, "float16"),
        current_v: Tensor(current_shape, "float16"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> tuple[Tensor(shape, "float16"), Tensor(shape, "float16")]:
        with T.Kernel(kh * r, threads=d) as flat_block:
            head = flat_block % kh
            row = flat_block // kh
            channel = T.get_thread_binding()
            latest = T.alloc_var("bool")
            latest = True
            if row % chunk + cap < chunk:
                latest = enabled[row + cap] == 0
            if (enabled[row] != 0) & latest:
                kc[row // chunk, head, positions[row] % cap, channel] = current_k[
                    row // chunk, head, row % chunk, channel
                ]
                vc[row // chunk, head, positions[row] % cap, channel] = current_v[
                    row // chunk, head, row % chunk, channel
                ]
        return kc, vc

    return compute


def head_rms_rotary(spec, schedule):
    """Scale and rotate adjacent coordinate pairs with optional RMS normalization."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d, cap, scale_heads = (
        p[k] for k in ("r", "h", "d", "capacity", "scale_heads")
    )
    normalize, eps = p.get("normalize", True), p.get("eps", 1e-6)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        x: Tensor((r, h * d), "float32"),
        scale: Tensor((scale_heads * d,), "float32"),
        table: Tensor((cap, d), "float32"),
        positions: Tensor((r,), "int32"),
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32")
        with T.Kernel(r, h, threads=64) as (row, head):
            total = T.alloc_fragment((1,), "float32")
            if normalize:
                squares = T.alloc_fragment((d,), "float32")
                for j in T.Parallel(d):
                    value = x[row, head * d + j]
                    squares[j] = value * value
                T.reduce_sum(squares, total)
            for j in T.Parallel(d // 2):
                position = positions[row]
                a = T.alloc_var("float32")
                b = T.alloc_var("float32")
                a = x[row, head * d + 2 * j] * scale[(head % scale_heads) * d + 2 * j]
                b = (
                    x[row, head * d + 2 * j + 1]
                    * scale[(head % scale_heads) * d + 2 * j + 1]
                )
                if normalize:
                    a *= T.rsqrt(total[0] / d + eps)
                    b *= T.rsqrt(total[0] / d + eps)
                cosine = table[position, j]
                sine = table[position, j + d // 2]
                out[row, head * d + 2 * j] = a * cosine - b * sine
                out[row, head * d + 2 * j + 1] = a * sine + b * cosine
        return out

    return compute


def causal_grouped(spec, schedule):
    """Reference grouped-query attention for short native F16 caches."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap, chunk = (
        p[key] for key in ("r", "h", "kh", "d", "capacity", "chunk")
    )
    cache = (r // chunk, kh, cap, d)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor(cache, "float16"),
        vc: Tensor(cache, "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * d,), "float32"):
        out = output((r * h * d,), "float32")
        with T.Kernel(r, h, threads=128) as (row, head):
            slot, kv = row // chunk, head // (h // kh)
            scores = T.alloc_fragment((cap,), "float32")
            probs = T.alloc_fragment((cap,), "float32")
            weights = T.alloc_shared((cap,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(cap):
                dot = T.alloc_var("float32")
                dot = 0
                if i <= positions[row]:
                    for j in T.serial(d):
                        dot += q[row, head * d + j] * T.cast(
                            kc[slot, kv, i, j], "float32"
                        )
                    scores[i] = dot * d ** (-0.5)
                else:
                    scores[i] = T.float32(-1e30)
            T.reduce_max(scores, maximum)
            for i in T.Parallel(cap):
                probs[i] = T.if_then_else(
                    i <= positions[row], T.exp(scores[i] - maximum[0]), 0
                )
            T.reduce_sum(probs, denominator)
            for i in T.Parallel(cap):
                weights[i] = probs[i] / T.max(denominator[0], T.float32(1e-20))
            T.sync_threads()
            for j in T.Parallel(d):
                total = T.alloc_var("float32")
                total = 0
                if enabled[row] != 0:
                    for i in T.serial(positions[row] + 1):
                        total += weights[i] * T.cast(vc[slot, kv, i, j], "float32")
                out[row * h * d + head * d + j] = total
        return out

    return compute


_normalization = cache_normalization


def relative_attention_partials(spec, schedule):
    """Causal grouped-query attention with learned distance bias and a sink logit."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, chunk, h, kh, d, cap = (
        p[name] for name in ("r", "chunk", "h", "kh", "d", "capacity")
    )
    relative_dim, extent, tile, splits = (
        p[name] for name in ("relative_dim", "extent", "tile", "splits")
    )
    cache = (r // chunk, kh, cap, d)
    partials = (r * h * splits * (d + 2),)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        k: Tensor((r, kh * d), "float32"),
        v: Tensor((r, kh * d), "float32"),
        kc: Tensor(cache, "bfloat16"),
        vc: Tensor(cache, "bfloat16"),
        relative: Tensor((r, h * relative_dim), "float32"),
        weights: Tensor((relative_dim, extent), "bfloat16"),
        sinks: Tensor((r, h), "float32"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor(partials, "float32"):
        out = output(partials, "float32")
        with T.Kernel(r, h, splits, threads=128) as (row, head, split):
            start = T.max(positions[row] + 1 - cap, 0) + split * tile
            first = positions[row] - row % chunk
            kv_head = head // (h // kh)
            values = T.alloc_fragment((tile, d), "float32")
            dot = T.alloc_fragment((tile,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_fragment((1,), "float32")
            result = T.alloc_fragment((d,), "float32")
            sink = T.cast(T.cast(sinks[row, head], "bfloat16"), "float32")
            for i, c in T.Parallel(tile, d):
                position = start + i
                key = T.alloc_var("float32")
                key = 0
                if enabled[row] != 0 and position <= positions[row]:
                    if position < first:
                        key = T.cast(
                            kc[row // chunk, kv_head, position % cap, c], "float32"
                        )
                    else:
                        key = k[
                            row // chunk * chunk + position - first, kv_head * d + c
                        ]
                values[i, c] = key * q[row, head * d + c]
            T.reduce_sum(values, dot, dim=1)
            for i in T.Parallel(tile):
                position = start + i
                distance = positions[row] - position
                bias = T.alloc_var("float32")
                bias = 0
                if 0 <= distance and distance < extent:
                    for j in T.unroll(relative_dim):
                        bias += relative[row, head * relative_dim + j] * T.cast(
                            weights[j, distance], "float32"
                        )
                dot[i] = T.if_then_else(
                    enabled[row] != 0 and distance >= 0, dot[i] * d**-0.5 + bias, -1e30
                )
            T.reduce_max(dot, maximum, dim=0)
            for i in T.Parallel(1):
                if split == 0:
                    maximum[0] = T.max(maximum[0], sink)
            for i in T.Parallel(tile):
                dot[i] = T.if_then_else(dot[i] > -1e29, T.exp(dot[i] - maximum[0]), 0.0)
            T.reduce_sum(dot, denominator, dim=0)
            for i, c in T.Parallel(tile, d):
                position = start + i
                value = T.alloc_var("float32")
                value = 0
                if enabled[row] != 0 and position <= positions[row]:
                    if position < first:
                        value = T.cast(
                            vc[row // chunk, kv_head, position % cap, c], "float32"
                        )
                    else:
                        value = v[
                            row // chunk * chunk + position - first, kv_head * d + c
                        ]
                values[i, c] = value * dot[i]
            T.reduce_sum(values, result, dim=0)
            base = ((row * h + head) * splits + split) * (d + 2)
            for c in T.Parallel(d):
                out[base + c] = result[c]
            for i in T.Parallel(1):
                out[base + d] = maximum[0]
                out[base + d + 1] = denominator[0] + T.if_then_else(
                    split == 0, T.exp(sink - maximum[0]), 0.0
                )
        return out

    return compute


def commit_relative_cache(spec, schedule):
    """Commit new keys and values after reads of the previous circular cache."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, chunk, kh, d, cap = (p[name] for name in ("r", "chunk", "kh", "d", "capacity"))
    cache = (r // chunk, kh, cap, d)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        k: Tensor((r, kh * d), "float32"),
        v: Tensor((r, kh * d), "float32"),
        kc: Tensor(cache, "bfloat16"),
        vc: Tensor(cache, "bfloat16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> tuple[Tensor(cache, "bfloat16"), Tensor(cache, "bfloat16")]:
        with T.Kernel(r, kh, threads=d) as (row, head):
            channel = T.get_thread_binding()
            latest = T.alloc_var("bool")
            latest = True
            if row % chunk + cap < chunk:
                latest = enabled[row + cap] == 0
            if enabled[row] != 0 and latest:
                position = positions[row] % cap
                kc[row // chunk, head, position, channel] = k[row, head * d + channel]
                vc[row // chunk, head, position, channel] = v[row, head * d + channel]
        return kc, vc

    return compute


def merge_floating_wide_fp8(spec: KernelSpec, schedule: Mapping[str, object]):
    """Merge 128-channel floating attention partials."""
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    if d != 128:
        raise ValueError("wide floating attention requires 128-channel heads")
    splits = p.get("splits", 16)
    storage, read = cache_reader(p)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        parts: Tensor(r * h * splits * (d + 2), "float32"),
        controls: Tensor(r, "float32"),
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32", position=1)
        with T.Kernel(h * r, threads=128) as index:
            control = controls[index // h]
            position = T.cast(control * 0.5, "int32")
            enabled = T.cast(control, "int32") - 2 * position
            maxima = T.alloc_fragment((splits,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            sums = T.alloc_fragment((splits,), "float32")
            normalizer = T.alloc_fragment((1,), "float32")
            products = T.alloc_fragment((splits, d), "float32")
            result = T.alloc_fragment((d,), "float32")
            for i in T.Parallel(splits):
                maxima[i] = parts[(index * splits + i) * (d + 2) + d]
            T.reduce_max(maxima, maximum, dim=0)
            for i in T.Parallel(splits):
                sums[i] = parts[(index * splits + i) * (d + 2) + d + 1] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(sums, normalizer, dim=0)
            for i, j in T.Parallel(splits, d):
                products[i, j] = parts[(index * splits + i) * (d + 2) + j] * T.exp(
                    maxima[i] - maximum[0]
                )
            T.reduce_sum(products, result, dim=0)
            for j in T.Parallel(d):
                out[index * d + j] = T.if_then_else(
                    enabled != 0, result[j] / normalizer[0], 0
                )
        return out

    return compute


def partial_floating_wide_fp8(spec: KernelSpec, schedule: Mapping[str, object]):
    """Four-channel-per-lane decode partials for 128-wide attention heads."""

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    splits = p.get("splits", 16)
    from akas.ops.attention.definition import cache_storage
    from akas.quantization.kv.fp8.kernel import q8_decoder

    storage = cache_storage(p)
    read = q8_decoder()
    if p["provider"] == "webgpu":

        @T.macro
        def shuffle(value, offset):
            return T.call_extern(
                "float32", "subgroupShuffleXor", value, T.uint32(offset)
            )

        @T.macro
        def broadcast(value):
            tx = T.get_thread_binding()
            size = T.call_extern("uint32", "tensor_subgroup_size")
            return T.call_extern(
                "float32",
                "subgroupShuffle",
                value,
                T.cast(tx % size // 32 * 32, "uint32"),
            )
    else:

        @T.macro
        def shuffle(value, offset):
            return T.shfl_down(value, offset)

        @T.macro
        def broadcast(value):
            return T.shfl_sync(value, 0)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor(storage.values.shape, storage.values.dtype),
        vc: Tensor(storage.values.shape, storage.values.dtype),
        ks: Tensor(storage.metadata[0].shape, "float32"),
        vs: Tensor(storage.metadata[0].shape, "float32"),
        controls: Tensor(r, "float32"),
    ) -> Tensor(r * h * splits * (d + 2), "float32"):
        out = output(r * h * splits * (d + 2), "float32", position=5)
        with T.Kernel(h * r, splits, threads=128) as (index, split):
            head, slot = (index % h, index // h)
            tx = T.get_thread_binding()
            lane, warp = (tx % 32, tx // 32)
            control = controls[slot]
            position = T.cast(control * 0.5, "int32")
            enabled = T.cast(control, "int32") - 2 * position
            length = T.if_then_else(enabled != 0, T.min(position + 1, cap), 0)
            span = T.ceildiv(length, splits)
            begin, end = (split * span, T.min((split + 1) * span, length))
            maxima = T.alloc_shared((4,), "float32")
            sums = T.alloc_shared((4,), "float32")
            values = T.alloc_shared((4, d), "float32")
            maximum = T.alloc_var("float32")
            normalizer = T.alloc_var("float32")
            a0 = T.alloc_var("float32")
            a1 = T.alloc_var("float32")
            a2 = T.alloc_var("float32")
            a3 = T.alloc_var("float32")
            maximum, normalizer, a0, a1, a2, a3 = (
                -T.infinity("float32"),
                0,
                0,
                0,
                0,
                0,
            )
            q0 = q[slot, head * d + lane]
            q1 = q[slot, head * d + lane + 32]
            q2 = q[slot, head * d + lane + 64]
            q3 = q[slot, head * d + lane + 96]
            for offset in T.serial(T.ceildiv(T.max(end - begin - warp, 0), 4)):
                token = begin + warp + offset * 4
                score = T.alloc_var("float32")
                score = (
                    q0 * read(kc, ks, slot, head // (h // kh), token, lane)
                    + q1 * read(kc, ks, slot, head // (h // kh), token, lane + 32)
                    + q2 * read(kc, ks, slot, head // (h // kh), token, lane + 64)
                    + q3 * read(kc, ks, slot, head // (h // kh), token, lane + 96)
                )
                for step in T.unroll(5):
                    score = score + shuffle(score, 16 >> step)
                score = broadcast(score) * (d ** (-0.5))
                next_max = T.max(maximum, score)
                correction, probability = (
                    T.exp(maximum - next_max),
                    T.exp(score - next_max),
                )
                a0 = a0 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane
                )
                a1 = a1 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 32
                )
                a2 = a2 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 64
                )
                a3 = a3 * correction + probability * read(
                    vc, vs, slot, head // (h // kh), token, lane + 96
                )
                normalizer = normalizer * correction + probability
                maximum = next_max
            values[warp, lane], values[warp, lane + 32] = (a0, a1)
            values[warp, lane + 64], values[warp, lane + 96] = (a2, a3)
            if lane == 0:
                maxima[warp], sums[warp] = (maximum, normalizer)
            T.sync_threads()
            if warp == 0:
                merged_max = T.max(
                    T.max(maxima[0], maxima[1]), T.max(maxima[2], maxima[3])
                )
                total = T.alloc_var("float32")
                result0 = T.alloc_var("float32")
                result1 = T.alloc_var("float32")
                result2 = T.alloc_var("float32")
                result3 = T.alloc_var("float32")
                total, result0, result1, result2, result3 = (0, 0, 0, 0, 0)
                for other in T.unroll(4):
                    factor = T.if_then_else(
                        end > begin, T.exp(maxima[other] - merged_max), 0
                    )
                    total = total + sums[other] * factor
                    result0 = result0 + values[other, lane] * factor
                    result1 = result1 + values[other, lane + 32] * factor
                    result2 = result2 + values[other, lane + 64] * factor
                    result3 = result3 + values[other, lane + 96] * factor
                base = (index * splits + split) * (d + 2)
                out[base + lane], out[base + lane + 32] = (result0, result1)
                out[base + lane + 64], out[base + lane + 96] = (result2, result3)
                if lane == 0:
                    out[base + d], out[base + d + 1] = (merged_max, total)
        return out

    return compute


def merge_floating_tiled_fp8(spec: KernelSpec, schedule: Mapping[str, object]):
    """Merge split partials without a splits-by-depth register tile."""
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, h, d, splits = (p["r"], p["h"], p["d"], p.get("splits", 16))
    bk = p.get("block_k", 32)

    # DSPARK-EXPERIMENTAL
    @kernel
    def compute(
        parts: Tensor(r * h * splits * (d + 2), "float32"),
        controls: Tensor(r, "float32"),
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32", position=1)
        with T.Kernel(h * r, threads=128) as index:
            control = controls[index // h]
            position = T.cast(control * 0.5, "int32")
            enabled = T.cast(control, "int32") - 2 * position
            length = T.if_then_else(enabled != 0, T.min(position + 1, p["capacity"]), 0)
            tiles = T.truncdiv(length + bk - 1, bk)
            per_split = T.ceildiv(tiles, splits)
            active = T.ceildiv(tiles, per_split)
            peak_shared = T.alloc_shared((1,), "float32")
            total_shared = T.alloc_shared((1,), "float32")
            factors = T.alloc_shared((splits,), "float32")
            tx = T.get_thread_binding()
            if tx == 0:
                peak = T.alloc_var("float32")
                peak = -T.infinity("float32")
                for i in T.unroll(active):
                    peak = T.max(peak, parts[(index * splits + i) * (d + 2) + d])
                total = T.alloc_var("float32")
                total = 0
                for i in T.unroll(active):
                    factor = T.exp2(
                        (parts[(index * splits + i) * (d + 2) + d] - peak)
                        * 1.4426950408889634
                    )
                    factors[i] = factor
                    total = (
                        total + parts[(index * splits + i) * (d + 2) + d + 1] * factor
                    )
                peak_shared[0] = peak
                total_shared[0] = total
            T.sync_threads()
            for j in T.Parallel(d):
                value = T.alloc_var("float32")
                value = 0
                for i in T.unroll(active):
                    value = (
                        value + parts[(index * splits + i) * (d + 2) + j] * factors[i]
                    )
                out[index * d + j] = T.if_then_else(
                    enabled != 0,
                    value / T.max(total_shared[0], T.float32(1e-30)),
                    0,
                )
        return out

    return compute
