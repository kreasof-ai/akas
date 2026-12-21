"""Shared TileLang computations for attention."""


def cache_pad(spec, schedule):
    """Zero only the unused native F16 tail read by four async key tiles."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel

    p = {**spec.parameters, **schedule}
    slots, heads, capacity, depth = (p[n] for n in ("slots", "heads", "capacity", "d"))
    shape = (slots, heads, capacity, depth)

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
        from tensor.compiler.simt.schedules.registers import vector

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
    import math

    p = {**spec.parameters, **schedule}
    if p.get("position_limit", 0) > 8192 or p.get("provider") == "webgpu":
        return precise_rope(spec, schedule)
    import tilelang.language as T

    r, d = (p["r"], p["d"])
    if d != 64:
        raise ValueError("portable reference attention requires 64-channel heads")
    h, theta = (p["h"], p["theta"])

    @kernel
    def compute(
        x: Tensor((r * h * d,), "float32"), positions: Tensor((r,), "int32")
    ) -> Tensor((r, h * d), "float32"):
        out = output((r, h * d), "float32", position=1)
        with T.Kernel(h, r, threads=64) as (head, row):
            tx = T.get_thread_binding()
            half = tx % (d // 2)
            angle = T.cast(positions[row], "float32") * T.exp(
                -(math.log(theta) * 2 / d) * half
            )
            left = x[(row * h + head) * d + half]
            right = x[(row * h + head) * d + half + d // 2]
            out[row, head * d + tx] = T.if_then_else(
                tx < d // 2,
                left * T.cos(angle) - right * T.sin(angle),
                left * T.sin(angle) + right * T.cos(angle),
            )
        return out

    return compute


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

    def exact(value):
        if p.get("provider") == "webgpu":
            bits = struct.unpack("<I", struct.pack("<f", value))[0]
            # Keep bit patterns opaque to TIR constant folding and WGSL printers.
            return T.call_extern("float32", "bitcast<f32>", T.uint32(bits))
        return T.float32(value)

    def constant(index, values):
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


def attention_flat(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r = p.get("r", 1)
    h, kh, d, cap = (p["h"], p["kh"], p["d"], p["cap"])
    if r == 1:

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


def persistent_scores(spec, schedule):
    """Tile-cooperative QK scores with a bounded persistent workgroup grid."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group = h // kh
    tile = p.get("score_tile", 64)
    per_cta = p.get("tiles_per_cta", 4)
    if (
        r != 1
        or d not in (64, 128)
        or h % kh
        or group not in (1, 2, 4, 8)
        or tile not in (16, 32, 64, 128)
        or type(per_cta) is not int
        or per_cta < 1
        or cap % tile
    ):
        raise ValueError("unsupported persistent score geometry")
    blocks = (cap // tile + per_cta - 1) // per_cta
    if group * d * 4 + d * (tile + 1) * 2 > 65536:
        raise ValueError("persistent score shared storage exceeds 64 KiB")

    def query_vector(queries, head, band, chain):
        return vector([queries[head, band * 16 + chain * 4 + j] for j in range(4)])

    def key_vector(keys, lane, band, chain):
        return vector(
            [T.cast(keys[band * 16 + chain * 4 + j, lane], "float32") for j in range(4)]
        )

    @T.macro
    def dot_term(acc: T.Ref, queries, keys, head, lane, band, chain):
        acc += T.call_extern(
            "float32",
            "dot",
            query_vector(queries, head, band, chain),
            key_vector(keys, lane, band, chain),
        )

    def dot_terms(accum, queries, keys, head, lane, band):
        for chain in range(4):
            dot_term(accum[chain,][0], queries, keys, head, lane, band, chain)

    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor((r, kh, cap, d), "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * cap,), "float32"):
        out = output((r * h * cap,), "float32")
        with T.Kernel(kh, blocks, r, threads=group * tile) as (
            kv_head,
            block_group,
            row,
        ):
            tx = T.get_thread_binding()
            head, lane = tx // tile, tx % tile
            queries = T.alloc_shared((group, d), "float32")
            keys = T.alloc_shared((d, tile + 1), "float16")
            for query, channel in T.Parallel(group, d):
                queries[query, channel] = q[
                    row, (kv_head * group + query) * d + channel
                ]
            T.sync_threads()
            for repeat in T.serial(per_cta):
                block = block_group * per_cta + repeat
                if block < cap // tile:
                    if (enabled[row] != 0) & (block * tile <= positions[row]):
                        for key, channel in T.Parallel(tile, d):
                            keys[channel, key] = T.if_then_else(
                                block * tile + key <= positions[row],
                                kc[row, kv_head, block * tile + key, channel],
                                0,
                            )
                        T.sync_threads()
                        accum = registers((4,))
                        for band in T.serial(d // 16):
                            dot_terms(accum, queries, keys, head, lane, band)
                        score = (accum[0,][0] + accum[1,][0]) + (
                            accum[2,][0] + accum[3,][0]
                        )
                        out[
                            (row * h + kv_head * group + head) * cap
                            + block * tile
                            + lane
                        ] = T.if_then_else(
                            block * tile + lane <= positions[row],
                            score * d**-0.5,
                            -1e30,
                        )
                        T.sync_threads()
                    else:
                        out[
                            (row * h + kv_head * group + head) * cap
                            + block * tile
                            + lane
                        ] = -1e30
        return out

    return compute


def adaptive_values(spec, schedule):
    """Cooperative value partials with runtime-sized score staging."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap, splits = (
        p[n] for n in ("r", "h", "kh", "d", "capacity", "splits")
    )
    group = h // kh
    value_tile = p.get("value_tile", 64)
    extent = ((cap + splits * 64 - 1) // (splits * 64)) * 64
    if p.get("extent_limit"):
        extent = min(extent, p["extent_limit"])
    if (
        d not in (64, 128)
        or h % kh
        or group not in (1, 2, 4, 8)
        or value_tile not in (16, 32, 64)
        or extent % value_tile
        or extent % 64
    ):
        raise ValueError("unsupported adaptive value geometry")
    if group * extent * 4 + value_tile * d * 2 + group * 64 * 4 > 65536:
        raise ValueError("adaptive value shared storage exceeds 64 KiB")

    def group_reduce(maximum):
        @T.macro
        def reduce(value: T.Ref, scratch, tx, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= 64:
                for step in T.unroll(6):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(32 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value += other
            else:
                scratch[tx] = value
                T.sync_threads()
                for step in T.unroll(6):
                    if lane < (32 >> step):
                        if maximum:
                            scratch[tx] = T.max(scratch[tx], scratch[tx + (32 >> step)])
                        else:
                            scratch[tx] += scratch[tx + (32 >> step)]
                    T.sync_threads()
                value = scratch[tx - lane]

        return reduce

    maximum_reduce, sum_reduce = group_reduce(True), group_reduce(False)

    def probability_vector(probs, head, tile, band, chain):
        return vector(
            [
                probs[head, tile * value_tile + band * 16 + chain * 4 + j]
                for j in range(4)
            ]
        )

    def value_vector(values, lane, band, chain, side):
        return vector(
            [
                T.cast(values[band * 16 + chain * 4 + j, lane + side * 64], "float32")
                for j in range(4)
            ]
        )

    @T.macro
    def dot_term(acc: T.Ref, probs, values, head, lane, tile, band, chain, side):
        acc += T.call_extern(
            "float32",
            "dot",
            probability_vector(probs, head, tile, band, chain),
            value_vector(values, lane, band, chain, side),
        )

    def dot_terms(accum, probs, values, head, lane, tile, band):
        for side in range(d // 64):
            for chain in range(4):
                dot_term(
                    accum[side, chain][0],
                    probs,
                    values,
                    head,
                    lane,
                    tile,
                    band,
                    chain,
                    side,
                )

    @T.macro
    def store_value(out, value, row, kv_head, head, part, lane, side):
        offset = ((row * h + kv_head * group + head) * splits + part) * (d + 2)
        out[offset + lane + side * 64] = value

    def store_values(out, accum, row, kv_head, head, part, lane):
        for side in range(d // 64):
            value = (accum[side, 0][0] + accum[side, 1][0]) + (
                accum[side, 2][0] + accum[side, 3][0]
            )
            store_value(out, value, row, kv_head, head, part, lane, side)

    @kernel
    def compute(
        scores: Tensor((r * h * cap,), "float32"),
        vc: Tensor((r, kh, cap, d), "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * splits * (d + 2),), "float32"):
        out = output((r * h * splits * (d + 2),), "float32")
        with T.Kernel(kh, r, splits, threads=group * 64) as (kv_head, row, part):
            tx = T.get_thread_binding()
            head, lane = tx // 64, tx % 64
            length = T.if_then_else(
                enabled[row] != 0, T.min(positions[row] + 1, cap), 0
            )
            span = T.ceildiv(T.ceildiv(length, 64), splits) * 64
            begin, end = part * span, T.min((part + 1) * span, length)
            if begin < end:
                probs = T.alloc_shared((group, extent), "float32")
                values = T.alloc_shared((value_tile, d), "float16")
                scratch = T.alloc_shared((group * 64,), "float32")
                maximum, norm = T.alloc_var("float32"), T.alloc_var("float32")
                maximum, norm = -1e30, 0
                tiles = T.min(T.ceildiv(T.max(end - begin, 0), 64), extent // 64)
                for tile in T.serial(tiles):
                    index = tile * 64 + lane
                    score = T.if_then_else(
                        begin + index < end,
                        scores[
                            (row * h + kv_head * group + head) * cap
                            + T.min(begin + index, cap - 1)
                        ],
                        -1e30,
                    )
                    maximum = T.max(maximum, score)
                maximum_reduce(maximum, scratch, tx, lane)
                for tile in T.serial(tiles):
                    index = tile * 64 + lane
                    score = T.if_then_else(
                        begin + index < end,
                        scores[
                            (row * h + kv_head * group + head) * cap
                            + T.min(begin + index, cap - 1)
                        ],
                        -1e30,
                    )
                    probability = T.if_then_else(
                        begin + index < end, T.exp(score - maximum), 0
                    )
                    probs[head, index] = probability
                    norm += probability
                T.sync_threads()
                sum_reduce(norm, scratch, tx, lane)
                accum = registers((d // 64, 4))
                value_tiles = T.min(
                    T.ceildiv(T.max(end - begin, 0), value_tile),
                    extent // value_tile,
                )
                for tile in T.serial(value_tiles):
                    for key, channel in T.Parallel(value_tile, d):
                        index = begin + tile * value_tile + key
                        values[key, channel] = T.cast(
                            T.if_then_else(
                                index < end,
                                vc[row, kv_head, T.min(index, cap - 1), channel],
                                0,
                            ),
                            "float16",
                        )
                    T.sync_threads()
                    for band in T.unroll(value_tile // 16):
                        dot_terms(accum, probs, values, head, lane, tile, band)
                    T.sync_threads()
                store_values(out, accum, row, kv_head, head, part, lane)
                if lane == 0:
                    offset = ((row * h + kv_head * group + head) * splits + part) * (
                        d + 2
                    )
                    out[offset + d] = maximum
                    out[offset + d + 1] = norm
            else:
                for side in T.unroll(d // 64):
                    store_value(out, 0, row, kv_head, head, part, lane, side)
                if lane == 0:
                    offset = ((row * h + kv_head * group + head) * splits + part) * (
                        d + 2
                    )
                    out[offset + d] = -1e30
                    out[offset + d + 1] = 0
        return out

    return compute


# Shared SIMT implementations. Both WebGPU and HIP register these
# portable kernels from this module.


def qk_norm_rotary_cache(spec, schedule):
    """Prepare normalized/rotated Q and the final FP16 KV in one dispatch."""
    import tilelang.language as T
    from akas.kernels.reductions import subgroup_reduce
    from akas.quantization.storage.rounding import round_values

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, rot, cap, stride, blocks, cache_cap, chunk = (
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
            "chunk",
        )
    )
    if d not in (64, 128) or chunk != 1:
        raise ValueError("fused QK preparation requires D64/D128 decode")
    eps, half = (p["eps"], rot // 2)
    pair = d // 2 if p.get("full_head_pairs", False) else half
    shape = (rows, kh, cache_cap, d)
    reduce, rounded = (subgroup_reduce(d), round_values("float16"))

    @T.macro
    def prepare(
        value: T.Ref, x, w, positions, fine, coarse, scratch, row, head, count, channel
    ):
        total = T.alloc_var("float32")
        base = (row * count + head) * d
        total = x[base + channel] * x[base + channel]
        reduce(scratch, channel, total)
        scale = T.rsqrt(scratch[0] / d + eps)
        if channel % pair < half and channel < 2 * pair:
            pos = T.min(T.max(positions[row], 0), cap - 1)
            column = channel % pair
            c0, s0 = (fine[pos % stride, column], fine[pos % stride, column + half])
            c1, s1 = (
                coarse[pos // stride, column],
                coarse[pos // stride, column + half],
            )
            cosine, sine = (c0 * c1 - s0 * s1, s0 * c1 + c0 * s1)
            left = x[base + column] * scale * w[column]
            right = x[base + column + pair] * scale * w[column + pair]
            value = T.if_then_else(
                channel < pair,
                left * cosine - right * sine,
                left * sine + right * cosine,
            )
        else:
            value = x[base + channel] * scale * w[channel]

    @kernel
    def compute(
        q: Tensor((rows * heads * d,), "float32"),
        k: Tensor((rows * kh * d,), "float32"),
        v: Tensor((rows, kh * d), "float32"),
        wq: Tensor((d,), "float32"),
        wk: Tensor((d,), "float32"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
        fine: Tensor((stride, rot), "float32"),
        coarse: Tensor((blocks, rot), "float32"),
    ) -> tuple[
        Tensor((rows, heads * d), "float32"),
        Tensor(shape, "float16"),
        Tensor(shape, "float16"),
    ]:
        out = output((rows, heads * d), "float32", position=5)
        with T.Kernel(heads + kh, rows, threads=d) as (group, row):
            channel = T.get_thread_binding()
            scratch = T.alloc_shared((d,), "float32")
            value = T.alloc_var("float32")
            if group < heads:
                prepare(
                    value,
                    q,
                    wq,
                    positions,
                    fine,
                    coarse,
                    scratch,
                    row,
                    group,
                    heads,
                    channel,
                )
                out[row, group * d + channel] = value
            else:
                prepare(
                    value,
                    k,
                    wk,
                    positions,
                    fine,
                    coarse,
                    scratch,
                    row,
                    group - heads,
                    kh,
                    channel,
                )
                if enabled[row] != 0:
                    kc[row, group - heads, positions[row] % cache_cap, channel] = (
                        rounded(value)
                    )
                    vc[row, group - heads, positions[row] % cache_cap, channel] = (
                        rounded(v[row, (group - heads) * d + channel])
                    )
        return (out, kc, vc)

    return compute


def full_attention(spec, schedule):
    """Attend to every key in a fixed-length, independent sequence."""
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    p = {**spec.parameters, **schedule}
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    if d not in (32, 64, 128) or not 0 < chunk <= 2048 or rows % chunk:
        raise ValueError("unsupported full attention geometry")
    shape = (rows, heads * d)
    reduce_max, reduce_sum = (tree_reduce(d, "max"), tree_reduce(d))

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, rows, threads=d) as (head, row):
            lane = T.get_thread_binding()
            base = row // chunk * chunk
            query = T.alloc_shared((d,), "float32")
            scores = T.alloc_shared((chunk,), "float32")
            scratch = T.alloc_shared((d,), "float32")
            peak = T.alloc_var("float32")
            peak = -1e30
            query[lane] = q[row, head * d + lane]
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, d)):
                index = tile * d + lane
                if index < chunk:
                    score = T.alloc_var("float32")
                    score = 0.0
                    for channel in T.serial(d):
                        score += query[channel] * k[base + index, head * d + channel]
                    scaled = score * d ** (-0.5)
                    scores[index] = scaled
                    peak = T.max(peak, scaled)
            scratch[lane] = peak
            T.sync_threads()
            reduce_max(scratch, lane)
            maximum = T.alloc_var("float32")
            maximum = scratch[0]
            T.sync_threads()
            total = T.alloc_var("float32")
            total = 0.0
            for tile in T.serial(T.ceildiv(chunk, d)):
                index = tile * d + lane
                if index < chunk:
                    probability = T.exp(scores[index] - maximum)
                    scores[index] = probability
                    total += probability
            scratch[lane] = total
            T.sync_threads()
            reduce_sum(scratch, lane)
            value = T.alloc_var("float32")
            value = 0.0
            for index in T.serial(chunk):
                value += scores[index] * v[base + index, head * d + lane]
            out[row, head * d + lane] = value / scratch[0]
        return out

    return compute


def full_attention_small_heads(spec, schedule):
    """Non-power-of-two head sizes use a padded workgroup, not padded weights."""
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    p = spec.parameters
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    threads = schedule.get("threads", 32)
    if not 0 < d <= threads or rows % chunk or (not 0 < chunk <= 2048):
        raise ValueError("unsupported small-head attention geometry")
    shape = (rows, heads * d)
    reduce_max, reduce_sum = (tree_reduce(threads, "max"), tree_reduce(threads))

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, rows, threads=threads) as (head, row):
            lane = T.get_thread_binding()
            base = row // chunk * chunk
            query = T.alloc_shared((d,), "float32")
            scores = T.alloc_shared((chunk,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            peak = T.alloc_var("float32")
            peak = -1e30
            if lane < d:
                query[lane] = q[row, head * d + lane]
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    score = T.alloc_var("float32")
                    score = 0.0
                    for channel in T.serial(d):
                        score += query[channel] * k[base + index, head * d + channel]
                    scaled = score * d ** (-0.5)
                    scores[index] = scaled
                    peak = T.max(peak, scaled)
            scratch[lane] = peak
            T.sync_threads()
            reduce_max(scratch, lane)
            maximum = T.alloc_var("float32")
            maximum = scratch[0]
            T.sync_threads()
            total = T.alloc_var("float32")
            total = 0.0
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    probability = T.exp(scores[index] - maximum)
                    scores[index] = probability
                    total += probability
            scratch[lane] = total
            T.sync_threads()
            reduce_sum(scratch, lane)
            if lane < d:
                value = T.alloc_var("float32")
                value = 0.0
                for index in T.serial(chunk):
                    value += scores[index] * v[base + index, head * d + lane]
                out[row, head * d + lane] = value / scratch[0]
        return out

    return compute


def full_attention_tiled(spec, schedule):
    """Reuse coalesced F32 key/value loads across nearby offline queries."""
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce
    from tensor.compiler.simt.schedules.registers import registers

    p = {**spec.parameters, **schedule}
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    bm, bk = (p.get("query_rows", 8), 32)
    if d != 64 or not 0 < chunk <= 2048 or rows % chunk or (bm not in (4, 8, 16)):
        raise ValueError("unsupported tiled full attention geometry")
    shape = (rows, heads * d)
    query_tiles = (chunk + bm - 1) // bm

    def reduction(maximum):
        tree = tree_reduce(bk, "max" if maximum else "sum")

        @T.macro
        def reduce(value: T.Ref, scratch, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= bk:
                for step in T.unroll(5):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(16 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value += other
            else:
                scratch[lane] = value
                T.sync_threads()
                tree(scratch, lane)
                value = scratch[0]
                T.sync_threads()

        return reduce

    reduce_max, reduce_sum = (reduction(True), reduction(False))

    @T.macro
    def add_score(score: T.Ref, queries, i, channel, key_value):
        score += queries[i, channel] * key_value

    def score_rows(scores, queries, channel, key_value):
        for i in range(bm):
            add_score(scores[i,][0], queries, i, channel, key_value)

    @T.macro
    def prepare_row(
        score,
        maximum: T.Ref,
        total: T.Ref,
        left: T.Ref,
        right: T.Ref,
        probs,
        scratch,
        i,
        lane,
        live,
    ):
        scaled = T.if_then_else(live, score * 0.125, -1e30)
        peak = T.alloc_var("float32")
        peak = scaled
        reduce_max(peak, scratch, lane)
        next_maximum = T.max(maximum, peak)
        factor = T.exp(maximum - next_maximum)
        probability = T.if_then_else(live, T.exp(scaled - next_maximum), 0.0)
        tile_total = T.alloc_var("float32")
        tile_total = probability
        reduce_sum(tile_total, scratch, lane)
        maximum = next_maximum
        total = total * factor + tile_total
        left *= factor
        right *= factor
        probs[i, lane] = probability

    def prepare_rows(scores, maxima, sums, accum, probs, scratch, lane, live):
        for i in range(bm):
            prepare_row(
                scores[i,][0],
                maxima[i,][0],
                sums[i,][0],
                accum[i, 0][0],
                accum[i, 1][0],
                probs,
                scratch,
                i,
                lane,
                live,
            )

    @T.macro
    def add_value(left: T.Ref, right: T.Ref, probability, v0, v1):
        left += probability * v0
        right += probability * v1

    def add_values(accum, probs, key, v0, v1):
        for i in range(bm):
            add_value(accum[i, 0][0], accum[i, 1][0], probs[i, key], v0, v1)

    @T.macro
    def store(out, left, right, total, base, tile_start, head, lane, i):
        if tile_start + i < chunk:
            row = base + tile_start + i
            out[row, head * d + lane] = left / total
            out[row, head * d + lane + bk] = right / total

    def store_rows(out, accum, sums, base, tile_start, head, lane):
        for i in range(bm):
            store(
                out,
                accum[i, 0][0],
                accum[i, 1][0],
                sums[i,][0],
                base,
                tile_start,
                head,
                lane,
                i,
            )

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, query_tiles, rows // chunk, threads=bk) as (
            head,
            query_tile,
            sequence,
        ):
            lane = T.get_thread_binding()
            base = sequence * chunk
            tile_start = query_tile * bm
            queries = T.alloc_shared((bm, d), "float32")
            keys = T.alloc_shared((d, bk + 1), "float32")
            values = T.alloc_shared((bk, d), "float32")
            probs = T.alloc_shared((bm, bk), "float32")
            scratch = T.alloc_shared((bk,), "float32")
            maxima, sums, accum = (
                registers((bm,)),
                registers((bm,)),
                registers((bm, 2)),
            )
            for query_row in T.unroll(bm):
                local_row = tile_start + query_row
                queries[query_row, lane] = T.if_then_else(
                    local_row < chunk, q[base + local_row, head * d + lane], 0.0
                )
                queries[query_row, lane + bk] = T.if_then_else(
                    local_row < chunk, q[base + local_row, head * d + lane + bk], 0.0
                )
            T.sync_threads()
            for key_tile in T.serial(T.ceildiv(chunk, bk)):
                key_start = key_tile * bk
                for load in T.serial(d):
                    key_offset = load // 2
                    load_channel = lane + load % 2 * bk
                    key_row = key_start + key_offset
                    keys[load_channel, key_offset] = T.if_then_else(
                        key_row < chunk, k[base + key_row, head * d + load_channel], 0.0
                    )
                    values[key_offset, load_channel] = T.if_then_else(
                        key_row < chunk, v[base + key_row, head * d + load_channel], 0.0
                    )
                T.sync_threads()
                scores = registers((bm,))
                for score_channel in T.serial(d):
                    score_rows(
                        scores, queries, score_channel, keys[score_channel, lane]
                    )
                prepare_rows(
                    scores,
                    maxima,
                    sums,
                    accum,
                    probs,
                    scratch,
                    lane,
                    key_start + lane < chunk,
                )
                T.sync_threads()
                for value_key in T.serial(bk):
                    add_values(
                        accum,
                        probs,
                        value_key,
                        values[value_key, lane],
                        values[value_key, lane + bk],
                    )
                T.sync_threads()
            store_rows(out, accum, sums, base, tile_start, head, lane)
        return out

    return compute


def full_attention_matrix(spec, schedule):
    """Batched tiled QK or probability-value product with direct head addressing."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers

    p = {**spec.parameters, **schedule}
    r, h, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    scores = p["product"] == "qk"
    slots = r // chunk
    n, depth = (chunk, d) if scores else (d, chunk)
    bm, bn, mm, mn = p.get("tile_geometry", (32, 64, 4, 4))
    bk = p.get("tile_k", 16)
    rm, rn = (bm // mm, bn // mn)
    threads = rm * rn
    data = (r, h * d)
    matrix = (slots * h, chunk, chunk)
    lhs_shape, out_shape = (data, matrix) if scores else (matrix, data)

    @T.macro
    def accumulate(acc: T.Ref, left, right):
        acc = T.call_extern("float32", "fma", left, right, acc)

    def outer(acc, a, b, mi, ni, k):
        for i in range(mm):
            for j in range(mn):
                accumulate(acc[i, j][0], a[k, mi + i * rm], b[k, ni + j * rn])

    @T.macro
    def store(out, total, index, row, col):
        if row < chunk and col < n:
            if scores:
                out[index, row, col] = total * d ** (-0.5)
            else:
                out[index // h * chunk + row, index % h * d + col] = total

    def stores(out, acc, index, by, bx, mi, ni):
        for i in range(mm):
            for j in range(mn):
                store(
                    out,
                    acc[i, j][0],
                    index,
                    by * bm + mi + i * rm,
                    bx * bn + ni + j * rn,
                )

    @kernel
    def compute(x: Tensor(lhs_shape, "float32"), w: Tensor(data, "float32")) -> Tensor(
        out_shape, "float32"
    ):
        out = output(out_shape, "float32")
        with T.Kernel(
            T.ceildiv(n, bn), T.ceildiv(chunk, bm), slots * h, threads=threads
        ) as (bx, by, index):
            tx = T.get_thread_binding()
            mi, ni = (tx // rn, tx % rn)
            head, base = (index % h, index // h * chunk)
            a = T.alloc_shared((bk, bm + 1), "float32")
            b = T.alloc_shared((bk, bn + 1), "float32")
            acc = registers((mm, mn))
            for tile in T.serial(T.ceildiv(depth, bk)):
                for load in T.serial(T.ceildiv(bm * bk, threads)):
                    flat = load * threads + tx
                    ar, ak = (flat // bk, flat % bk)
                    row, k = (by * bm + ar, tile * bk + ak)
                    if ar < bm:
                        if row < chunk and k < depth:
                            if scores:
                                a[ak, ar] = x[base + row, head * d + k]
                            else:
                                a[ak, ar] = x[index, row, k]
                        else:
                            a[ak, ar] = 0.0
                for load in T.serial(T.ceildiv(bn * bk, threads)):
                    flat = load * threads + tx
                    if scores:
                        br, bkk = (flat // bk, flat % bk)
                    else:
                        br, bkk = (flat % bn, flat // bn)
                    col, k = (bx * bn + br, tile * bk + bkk)
                    if br < bn and bkk < bk:
                        if col < n and k < depth:
                            if scores:
                                b[bkk, br] = w[base + col, head * d + k]
                            else:
                                b[bkk, br] = w[base + k, head * d + col]
                        else:
                            b[bkk, br] = 0.0
                T.sync_threads()
                for k_group in T.serial(bk // 4):
                    for offset in T.unroll(4):
                        outer(acc, a, b, mi, ni, k_group * 4 + offset)
                T.sync_threads()
            stores(out, acc, index, by, bx, mi, ni)
        return out

    return compute


def full_attention_softmax(spec, schedule):
    """Normalize complete score rows using workgroup-cooperative reductions."""
    import tilelang.language as T
    from akas.kernels.reductions import subgroup_reduce

    p = {**spec.parameters, **schedule}
    r, h, chunk = (p[n] for n in ("r", "h", "chunk"))
    threads = p.get("threads", 128)
    count = (chunk + threads - 1) // threads
    shape = (r // chunk * h, chunk, chunk)
    reduce_max = subgroup_reduce(threads, "max")
    reduce_sum = subgroup_reduce(threads)

    @kernel
    def compute(x: Tensor(shape, "float32")) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(chunk, r // chunk * h, threads=threads) as (row, group):
            lane = T.get_thread_binding()
            scratch = T.alloc_shared((threads,), "float32")
            peak = T.alloc_var("float32")
            peak = -1e30
            for i in T.unroll(count):
                col = i * threads + lane
                if col < chunk:
                    peak = T.max(peak, x[group, row, col])
            reduce_max(scratch, lane, peak)
            maximum = scratch[0]
            total = T.alloc_var("float32")
            total = 0.0
            for i in T.unroll(count):
                col = i * threads + lane
                if col < chunk:
                    total += T.exp(x[group, row, col] - maximum)
            T.sync_threads()
            reduce_sum(scratch, lane, total)
            inverse = 1.0 / scratch[0]
            for i in T.unroll(count):
                col = i * threads + lane
                if col < chunk:
                    out[group, row, col] = T.exp(x[group, row, col] - maximum) * inverse
        return out

    return compute


def full_attention_flash_partial(spec, schedule):
    """Online softmax over key tiles; keep both matrix products in shared memory."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers

    p = {**spec.parameters, **schedule}
    r, h, d, chunk, splits = (p[n] for n in ("r", "h", "d", "chunk", "splits"))
    bm, bk, rm, rn = (p.get("query_rows", 32), 32, p.get("query_rows", 32) // 4, 16)
    mm, mk, mv, threads = (4, bk // rn, d // rn, rm * rn)
    tiles = (chunk + splits * bk - 1) // (splits * bk)
    data = (r, h * d)
    physical = (splits, r, h * d)
    statistics = (splits, r, h, 2)
    if (
        d != 64
        or bm not in (16, 32)
        or r != chunk
        or ((splits - 1) * tiles * bk >= chunk)
    ):
        raise ValueError("unsupported flash attention geometry")

    def reduction(maximum):

        @T.macro
        def reduce(value: T.Ref, scratch, tx, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= rn:
                for step in T.unroll(4):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(8 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value += other
            else:
                scratch[tx] = value
                T.sync_threads()
                for step in T.unroll(4):
                    stride = 8 >> step
                    if lane < stride:
                        if maximum:
                            scratch[tx] = T.max(scratch[tx], scratch[tx + stride])
                        else:
                            scratch[tx] += scratch[tx + stride]
                    T.sync_threads()
                value = scratch[tx - lane]
                T.sync_threads()

        return reduce

    maximum, summation = (reduction(True), reduction(False))

    @T.macro
    def fma(acc: T.Ref, left, right):
        acc = T.call_extern("float32", "fma", left, right, acc)

    def qk_product(acc, q, kv, mi, ni, k):
        left = [q[k, mi + i * rm] for i in range(mm)]
        right = [kv[k * (bk + 1) + ni + j * rn] for j in range(mk)]
        for i in range(mm):
            for j in range(mk):
                fma(acc[i, j][0], left[i], right[j])

    def pv_product(acc, probability, kv, mi, ni, k):
        left = [probability[mi + i * rm, k] for i in range(mm)]
        right = [kv[k * (d + 1) + ni + j * rn] for j in range(mv)]
        for i in range(mm):
            for j in range(mv):
                fma(acc[i, j][0], left[i], right[j])

    @T.macro
    def normalize_row(
        s0: T.Ref,
        s1: T.Ref,
        peak: T.Ref,
        total: T.Ref,
        factor: T.Ref,
        prob,
        scratch,
        tx,
        ni,
        row,
        start,
    ):
        s0 = T.if_then_else(start + ni < chunk, s0 * d ** (-0.5), -1e30)
        s1 = T.if_then_else(start + ni + rn < chunk, s1 * d ** (-0.5), -1e30)
        tile_peak = T.alloc_var("float32")
        tile_peak = T.max(s0, s1)
        maximum(tile_peak, scratch, tx, ni)
        next_peak = T.max(peak, tile_peak)
        factor = T.exp(peak - next_peak)
        s0 = T.if_then_else(start + ni < chunk, T.exp(s0 - next_peak), 0.0)
        s1 = T.if_then_else(start + ni + rn < chunk, T.exp(s1 - next_peak), 0.0)
        mass = T.alloc_var("float32")
        mass = s0 + s1
        summation(mass, scratch, tx, ni)
        peak = next_peak
        total = total * factor + mass
        prob[row, ni] = s0
        prob[row, ni + rn] = s1

    @T.macro
    def rescale(acc: T.Ref, factor):
        acc *= factor

    def normalize(scores, peaks, totals, accumulated, prob, scratch, tx, mi, ni, start):
        factors = registers((mm,))
        for i in range(mm):
            normalize_row(
                scores[i, 0][0],
                scores[i, 1][0],
                peaks[i,][0],
                totals[i,][0],
                factors[i,][0],
                prob,
                scratch,
                tx,
                ni,
                mi + i * rm,
                start,
            )
            for j in range(mv):
                rescale(accumulated[i, j][0], factors[i,][0])

    @T.macro
    def initialize_peak(peak: T.Ref):
        peak = -1e30

    def initialize_peaks(peaks):
        for i in range(mm):
            initialize_peak(peaks[i,][0])

    @T.macro
    def write_value(partial, value, split, row, head, col):
        if row < chunk:
            partial[split, row, head * d + col] = value

    @T.macro
    def write_stats(stats, peak, total, split, row, head, ni):
        if row < chunk and ni == 0:
            stats[split, row, head, 0] = peak
            stats[split, row, head, 1] = total

    def stores(partial, stats, accumulated, peaks, totals, split, start, head, mi, ni):
        for i in range(mm):
            row = start + mi + i * rm
            write_stats(stats, peaks[i,][0], totals[i,][0], split, row, head, ni)
            for j in range(mv):
                write_value(
                    partial, accumulated[i, j][0], split, row, head, ni + j * rn
                )

    @kernel
    def compute(
        q: Tensor(data, "float32"),
        k: Tensor(data, "float32"),
        v: Tensor(data, "float32"),
    ) -> tuple[Tensor(physical, "float32"), Tensor(statistics, "float32")]:
        partial = output(physical, "float32")
        stats = output(statistics, "float32")
        with T.Kernel(T.ceildiv(chunk, bm), h, splits, threads=threads) as (
            by,
            head,
            split,
        ):
            tx = T.get_thread_binding()
            mi, ni = (tx // rn, tx % rn)
            start = by * bm
            query = T.alloc_shared((d, bm + 1), "float32")
            kv = T.alloc_shared((max(d * (bk + 1), bk * (d + 1)),), "float32")
            probability = T.alloc_shared((bm, bk + 1), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            peaks, totals, accumulated = (
                registers((mm,)),
                registers((mm,)),
                registers((mm, mv)),
            )
            initialize_peaks(peaks)
            for load in T.serial(T.ceildiv(bm * d, threads)):
                flat = load * threads + tx
                qr, channel = (flat // d, flat % d)
                if qr < bm:
                    query[channel, qr] = T.if_then_else(
                        start + qr < chunk, q[start + qr, head * d + channel], 0.0
                    )
            T.sync_threads()
            for tile in T.serial(tiles):
                key_start = (split * tiles + tile) * bk
                for load in T.serial(T.ceildiv(bk * d, threads)):
                    flat = load * threads + tx
                    kr, channel = (flat // d, flat % d)
                    if kr < bk:
                        kv[channel * (bk + 1) + kr] = T.if_then_else(
                            key_start + kr < chunk,
                            k[key_start + kr, head * d + channel],
                            0.0,
                        )
                T.sync_threads()
                scores = registers((mm, mk))
                for group in T.serial(d // 4):
                    for offset in T.unroll(4):
                        qk_product(scores, query, kv, mi, ni, group * 4 + offset)
                normalize(
                    scores,
                    peaks,
                    totals,
                    accumulated,
                    probability,
                    scratch,
                    tx,
                    mi,
                    ni,
                    key_start,
                )
                T.sync_threads()
                for load in T.serial(T.ceildiv(bk * d, threads)):
                    flat = load * threads + tx
                    kr, channel = (flat // d, flat % d)
                    if kr < bk:
                        kv[kr * (d + 1) + channel] = T.if_then_else(
                            key_start + kr < chunk,
                            v[key_start + kr, head * d + channel],
                            0.0,
                        )
                T.sync_threads()
                for group in T.serial(bk // 4):
                    for offset in T.unroll(4):
                        pv_product(
                            accumulated, probability, kv, mi, ni, group * 4 + offset
                        )
                T.sync_threads()
            stores(
                partial, stats, accumulated, peaks, totals, split, start, head, mi, ni
            )
        return (partial, stats)

    return compute


def full_attention_flash_merge(spec, schedule):
    """Combine unnormalized split values with their softmax statistics."""
    import tilelang.language as T

    p = spec.parameters
    r, h, d, splits = (p[n] for n in ("r", "h", "d", "splits"))
    shape = (r, h * d)

    @kernel
    def compute(
        partial: Tensor((splits, r, h * d), "float32"),
        stats: Tensor((splits, r, h, 2), "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(h, r, threads=d) as (head, row):
            lane = T.get_thread_binding()
            peak = T.alloc_var("float32")
            peak = -1e30
            for split in T.unroll(splits):
                peak = T.max(peak, stats[split, row, head, 0])
            total = T.alloc_var("float32")
            value = T.alloc_var("float32")
            total, value = (0.0, 0.0)
            for split in T.unroll(splits):
                factor = T.exp(stats[split, row, head, 0] - peak)
                total += stats[split, row, head, 1] * factor
                value += partial[split, row, head * d + lane] * factor
            out[row, head * d + lane] = value / total
        return out

    return compute


def window_prefill(spec, schedule):
    """Reuse circular KV tiles across four adjacent queries and all GQA heads."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, cap, chunk, window, splits = (
        p[n] for n in ("r", "h", "kh", "d", "capacity", "chunk", "window", "splits")
    )
    bm, group = (p.get("query_rows", 4), heads // kh)
    shared = 4 * bm * group * (d + 32) + 2 * d * 65
    if (
        d not in (64, 128)
        or bm not in (1, 2, 4, 8)
        or chunk % bm
        or rows % chunk
        or heads % kh
        or (group not in (1, 2, 4, 8))
        or (shared > 32768)
        or (p.get("key_rows", 32) != 32)
    ):
        raise ValueError("unsupported tiled circular attention geometry")
    shape = (rows // chunk, kh, cap, d)

    @T.macro
    def set_value(value: T.Ref, source):
        value = source

    def live_end(positions, enabled, row0, first):
        last = first
        for i in range(bm):
            last = T.max(
                last,
                T.if_then_else(enabled[row0 + i] != 0, positions[row0 + i] + 1, first),
            )
        return last

    def initialize(maxima):
        for value in maxima.values():
            set_value(value[0], -1e30)

    def qvector(queries, i, head, channel):
        return vector([queries[i, head, channel * 4 + j] for j in range(4)])

    def kvector(keys, channel, lane):
        return vector(
            [T.cast(keys[channel * 4 + j, lane], "float32") for j in range(4)]
        )

    @T.macro
    def add_score(value: T.Ref, queries, right, i, head, channel):
        value += T.call_extern(
            "float32", "dot", qvector(queries, i, head, channel), right
        )

    def score_rows(dots, queries, right, head, channel):
        for i in range(bm):
            add_score(dots[i,][0], queries, right, i, head, channel)

    @T.macro
    def dot_tiles(dots, queries, keys, head, lane):
        for channel in T.serial(d // 4):
            right = T.alloc_var("float32x4")
            right = kvector(keys, channel, lane)
            score_rows(dots, queries, right, head, channel)

    def reduction(maximum):

        @T.macro
        def reduce(value: T.Ref, scratch, row, head, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
                for step in T.unroll(5):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(16 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value = value + other
            else:
                scratch[row, head, lane] = value
                T.sync_threads()
                for step in T.unroll(5):
                    if lane < 16 >> step:
                        if maximum:
                            scratch[row, head, lane] = T.max(
                                scratch[row, head, lane],
                                scratch[row, head, lane + (16 >> step)],
                            )
                        else:
                            scratch[row, head, lane] += scratch[
                                row, head, lane + (16 >> step)
                            ]
                    T.sync_threads()
                value = scratch[row, head, 0]
                T.sync_threads()

        return reduce

    reduce_max, reduce_sum = (reduction(True), reduction(False))

    @T.macro
    def probabilities(
        score: T.Ref,
        maximum: T.Ref,
        norm: T.Ref,
        factor: T.Ref,
        probs,
        positions,
        enabled,
        row0,
        base,
        head,
        lane,
        i,
    ):
        row = row0 + i
        live = (
            (enabled[row] != 0)
            & (base + lane <= positions[row])
            & (base + lane > positions[row] - window if window else True)
        )
        score = T.if_then_else(live, score * d ** (-0.5), -1e30)
        peak = T.alloc_var("float32")
        peak = score
        reduce_max(peak, probs, i, head, lane)
        next_max = T.max(maximum, peak)
        factor = T.exp(maximum - next_max)
        probability = T.if_then_else(live, T.exp(score - next_max), 0)
        total = T.alloc_var("float32")
        total = probability
        reduce_sum(total, probs, i, head, lane)
        norm = norm * factor + total
        maximum = next_max
        probs[i, head, lane] = probability

    def softmax_rows(
        dots, maxima, norms, factors, probs, positions, enabled, row0, base, head, lane
    ):
        for i in range(bm):
            probabilities(
                dots[i,][0],
                maxima[i,][0],
                norms[i,][0],
                factors[i,][0],
                probs,
                positions,
                enabled,
                row0,
                base,
                head,
                lane,
                i,
            )

    @T.macro
    def rescale(value: T.Ref, factor):
        value *= factor

    def scale_rows(accum, factors):
        for i in range(bm):
            for side in range(d // 32):
                rescale(accum[i, side][0], factors[i,][0])

    def probability_vector(probs, i, head, key):
        return vector([probs[i, head, key * 4 + j] for j in range(4)])

    def value_vector(values, key, lane, side):
        return vector(
            [T.cast(values[key * 4 + j, lane + side * 32], "float32") for j in range(4)]
        )

    @T.macro
    def add_value(value: T.Ref, probs, right, i, head, key):
        value += T.call_extern(
            "float32", "dot", probability_vector(probs, i, head, key), right
        )

    def value_rows(accum, probs, values, head, lane, key):
        for side in range(d // 32):
            right = value_vector(values, key, lane, side)
            for i in range(bm):
                add_value(accum[i, side][0], probs, right, i, head, key)

    @T.macro
    def value_tiles(accum, probs, values, head, lane):
        for key in T.serial(8):
            value_rows(accum, probs, values, head, lane, key)

    @T.macro
    def write_value(out, value, row0, head, part, lane, i, side):
        offset = (((row0 + i) * heads + head) * splits + part) * (d + 2)
        out[offset + lane + side * 32] = value

    @T.macro
    def write_stats(out, maximum, norm, row0, head, part, lane, i):
        if lane == 0:
            offset = (((row0 + i) * heads + head) * splits + part) * (d + 2)
            out[offset + d] = maximum
            out[offset + d + 1] = norm

    def store_rows(out, accum, maxima, norms, row0, head, part, lane):
        for i in range(bm):
            for side in range(d // 32):
                write_value(out, accum[i, side][0], row0, head, part, lane, i, side)
            write_stats(out, maxima[i,][0], norms[i,][0], row0, head, part, lane, i)

    @kernel
    def compute(
        q: Tensor((rows, heads * d), "float32"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((rows * heads * splits * (d + 2),), "float32"):
        out = output((rows * heads * splits * (d + 2),), "float32")
        with T.Kernel(kh, rows // bm, splits, threads=group * 32) as (
            kv_head,
            block,
            part,
        ):
            tx = T.get_thread_binding()
            head, lane = (tx // 32, tx % 32)
            row0 = block * bm
            first = T.max(0, positions[row0] - window + 1) if window else 0
            last = live_end(positions, enabled, row0, first)
            span = T.ceildiv(T.ceildiv(T.max(last - first, 0), 32), splits) * 32
            begin, end = (first + part * span, T.min(last, first + (part + 1) * span))
            queries = T.alloc_shared((bm, group, d), "float32")
            keys = T.alloc_shared((d, 33), "float16")
            values = T.alloc_shared((32, d), "float16")
            probs = T.alloc_shared((bm, group, 32), "float32")
            maxima, norms, factors = (
                registers((bm,)),
                registers((bm,)),
                registers((bm,)),
            )
            accum = registers((bm, d // 32))
            initialize(maxima)
            for i in T.unroll(bm):
                for side in T.unroll(d // 32):
                    queries[i, head, lane + side * 32] = q[
                        row0 + i, (kv_head * group + head) * d + lane + side * 32
                    ]
            T.sync_threads()
            for tile in T.serial(T.ceildiv(T.max(end - begin, 0), 32)):
                base = begin + tile * 32
                for key, channel in T.Parallel(32, d):
                    keys[channel, key] = T.if_then_else(
                        base + key < end,
                        kc[row0 // chunk, kv_head, (base + key) % cap, channel],
                        0,
                    )
                    values[key, channel] = T.if_then_else(
                        base + key < end,
                        vc[row0 // chunk, kv_head, (base + key) % cap, channel],
                        0,
                    )
                T.sync_threads()
                dots = registers((bm,))
                dot_tiles(dots, queries, keys, head, lane)
                softmax_rows(
                    dots,
                    maxima,
                    norms,
                    factors,
                    probs,
                    positions,
                    enabled,
                    row0,
                    base,
                    head,
                    lane,
                )
                scale_rows(accum, factors)
                T.sync_threads()
                value_tiles(accum, probs, values, head, lane)
                T.sync_threads()
            store_rows(
                out, accum, maxima, norms, row0, kv_head * group + head, part, lane
            )
        return out

    return compute.with_attr("tirx.noalias", True)


def relative_controls(spec, schedule):
    """Pack absolute position and activity into one exact F32 control value."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows = p["r"]

    @kernel
    def compute(
        positions: Tensor((rows,), "int32"), enabled: Tensor((rows,), "int32")
    ) -> Tensor((rows,), "float32"):
        out = output((rows,), "float32")
        with T.Kernel(T.ceildiv(rows, 256), threads=256) as block:
            for lane in T.Parallel(256):
                row = block * 256 + lane
                if row < rows:
                    out[row] = T.cast(positions[row] * 2 + enabled[row], "float32")
        return out

    return compute


def relative_prefill_attention(spec, schedule):
    """Relative-bias causal attention for the fixed-pass text architecture.

    The same kernel handles both a whole prefill chunk and a single decode
    token: keys before the chunk's first position come from the circular cache,
    while the current chunk is read directly from the projections.
    """
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, chunk, heads, kv_heads, depth, capacity = (
        p[name] for name in ("r", "chunk", "h", "kh", "d", "capacity")
    )
    relative_dim, extent = (p["relative_dim"], p["extent"])
    block = p.get("key_rows", 16)
    cache_dtype = p.get("kv_dtype", "bfloat16")
    cache_shape = (rows // chunk, kv_heads, capacity, depth)
    q_shape = (rows, heads * depth)
    kv_shape = (rows, kv_heads * depth)
    from akas.quantization.storage.rounding import round_values

    rounded = round_values("bfloat16")

    @kernel
    def compute(
        qkv: Tensor((rows, (heads + 2 * kv_heads) * depth), "float32"),
        kc: Tensor(cache_shape, cache_dtype),
        vc: Tensor(cache_shape, cache_dtype),
        relative_sinks: Tensor((rows, heads * (relative_dim + 1)), "float32"),
        weights: Tensor((relative_dim, extent), "float16"),
        controls: Tensor((rows,), "float32"),
    ) -> Tensor(q_shape, "float32"):
        out = output(q_shape, "float32")
        with T.Kernel(rows * heads, threads=128) as index:
            row, head = (index // heads, index % heads)
            slot = row // chunk
            kv_head = head // (heads // kv_heads)
            control = controls[row]
            position = T.cast(control * 0.5, "int32")
            enabled = T.cast(control, "int32") - 2 * position
            past_control = controls[slot * chunk]
            past = T.cast(past_control * 0.5, "int32")
            first = T.max(position + 1 - capacity, 0)
            query = T.alloc_fragment((depth,), "float32")
            for d in T.Parallel(depth):
                query[d] = rounded(qkv[row, head * depth + d])
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_var("float32")
            result = T.alloc_fragment((depth,), "float32")
            for one in T.Parallel(1):
                maximum[0] = rounded(relative_sinks[row, heads * relative_dim + head])
            denominator = 1
            for d in T.Parallel(depth):
                result[d] = 0
            if enabled != 0:
                for step in T.serial(T.ceildiv(position + 1 - first, block)):
                    start = first + step * block
                    products = T.alloc_fragment((block, depth), "float32")
                    scores = T.alloc_fragment((block,), "float32")
                    for j, d in T.Parallel(block, depth):
                        key_position = start + j
                        cached = kc[
                            slot,
                            kv_head,
                            T.min(T.max(key_position, 0), position) % capacity,
                            d,
                        ]
                        fresh = qkv[
                            slot * chunk
                            + T.min(T.max(key_position - past, 0), chunk - 1),
                            heads * depth + kv_head * depth + d,
                        ]
                        key = T.if_then_else(
                            key_position <= position,
                            T.if_then_else(key_position < past, cached, fresh),
                            0,
                        )
                        products[j, d] = query[d] * rounded(key)
                    T.reduce_sum(products, scores, dim=1)
                    bias_products = T.alloc_fragment((block, relative_dim), "float32")
                    bias = T.alloc_fragment((block,), "float32")
                    for j, rd in T.Parallel(block, relative_dim):
                        distance = position - (start + j)
                        bias_products[j, rd] = T.if_then_else(
                            start + j <= position and distance < extent,
                            relative_sinks[row, head * relative_dim + rd]
                            * T.cast(
                                weights[rd, T.min(T.max(distance, 0), extent - 1)],
                                "float32",
                            ),
                            0,
                        )
                    T.reduce_sum(bias_products, bias, dim=1)
                    peak = T.alloc_fragment((1,), "float32")
                    for j in T.Parallel(block):
                        scores[j] = T.if_then_else(
                            start + j <= position,
                            scores[j] * depth ** (-0.5) + bias[j],
                            -1e30,
                        )
                    T.reduce_max(scores, peak, dim=0)
                    previous = T.alloc_var("float32")
                    previous = maximum[0]
                    maximum[0] = T.max(maximum[0], peak[0])
                    rescale = T.exp(previous - maximum[0])
                    for j in T.Parallel(block):
                        scores[j] = T.if_then_else(
                            scores[j] > -1e29, T.exp(scores[j] - maximum[0]), 0
                        )
                    total = T.alloc_fragment((1,), "float32")
                    T.reduce_sum(scores, total, dim=0)
                    denominator = denominator * rescale + total[0]
                    weighted = T.alloc_fragment((depth, block), "float32")
                    contribution = T.alloc_fragment((depth,), "float32")
                    for d, j in T.Parallel(depth, block):
                        key_position = start + j
                        cached = vc[
                            slot,
                            kv_head,
                            T.min(T.max(key_position, 0), position) % capacity,
                            d,
                        ]
                        fresh = qkv[
                            slot * chunk
                            + T.min(T.max(key_position - past, 0), chunk - 1),
                            (heads + kv_heads) * depth + kv_head * depth + d,
                        ]
                        value = T.if_then_else(
                            key_position <= position,
                            T.if_then_else(key_position < past, cached, fresh),
                            0,
                        )
                        weighted[d, j] = scores[j] * rounded(value)
                    T.reduce_sum(weighted, contribution, dim=1)
                    for d in T.Parallel(depth):
                        result[d] = result[d] * rescale + contribution[d]
            for d in T.Parallel(depth):
                out[row, head * depth + d] = T.if_then_else(
                    enabled != 0, result[d] / denominator, 0
                )
        return out

    return compute


def simt_relative_attention_partials(spec, schedule):
    """Portable relative-attention partials for the circular cache."""
    from akas.ops.attention.kernel import relative_attention_partials as implementation

    return implementation(spec, schedule)


def simt_commit_relative_cache(spec, schedule):
    """Commit the circular FP16 relative-attention cache after all reads."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, chunk, kh, d, cap = (p[n] for n in ("r", "chunk", "kh", "d", "capacity"))
    cache = (r // chunk, kh, cap, d)
    cache_dtype = p.get("kv_dtype", "bfloat16")
    from akas.quantization.storage.rounding import round_values

    rounded = round_values("bfloat16")

    @kernel
    def compute(
        k: Tensor((r, kh * d), "float32"),
        v: Tensor((r, kh * d), "float32"),
        kc: Tensor(cache, cache_dtype),
        vc: Tensor(cache, cache_dtype),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> tuple[Tensor(cache, cache_dtype), Tensor(cache, cache_dtype)]:
        with T.Kernel(r, kh, threads=d) as (row, head):
            channel = T.get_thread_binding()
            latest = T.alloc_var("int32")
            latest = 1
            if row % chunk + cap < chunk:
                latest = T.if_then_else(enabled[row + cap] == 0, 1, 0)
            if enabled[row] != 0 and latest != 0:
                position = positions[row] % cap
                kc[row // chunk, head, position, channel] = rounded(
                    k[row, head * d + channel]
                )
                vc[row // chunk, head, position, channel] = rounded(
                    v[row, head * d + channel]
                )
        return (kc, vc)

    return compute


def simt_window_merge(spec, schedule):
    """Merge split softmax statistics without fragment reductions."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, heads, d, splits = (p[n] for n in ("r", "h", "d", "splits"))

    @kernel
    def compute(
        parts: Tensor((rows * heads * splits * (d + 2),), "float32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((rows * heads * d,), "float32"):
        out = output((rows * heads * d,), "float32", position=1)
        with T.Kernel(heads * rows, threads=d) as index:
            tx = T.get_thread_binding()
            maximum, total, result = (
                T.alloc_var("float32"),
                T.alloc_var("float32"),
                T.alloc_var("float32"),
            )
            maximum, total, result = (-1e30, 0, 0)
            for part in T.serial(splits):
                maximum = T.max(maximum, parts[(index * splits + part) * (d + 2) + d])
            for part in T.serial(splits):
                base = (index * splits + part) * (d + 2)
                factor = T.exp(parts[base + d] - maximum)
                total += parts[base + d + 1] * factor
                result += parts[base + tx] * factor
            out[index * d + tx] = T.if_then_else(
                enabled[index // heads] != 0, result / T.max(total, 1e-30), 0
            )
        return out

    return compute


def window_merge_subgroup(spec, schedule):
    """Compute each split weight once and share it across the output channels."""
    import tilelang.language as T
    from akas.kernels.reductions import subgroup_reduce

    p = {**spec.parameters, **schedule}
    rows, heads, d, splits = (p[n] for n in ("r", "h", "d", "splits"))
    maximum_reduce = subgroup_reduce(d, "max")
    sum_reduce = subgroup_reduce(d)

    @kernel
    def compute(
        parts: Tensor((rows * heads * splits * (d + 2),), "float32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((rows * heads * d,), "float32"):
        out = output((rows * heads * d,), "float32", position=1)
        with T.Kernel(heads * rows, threads=d) as index:
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((d,), "float32")
            weights = T.alloc_shared((splits,), "float32")
            maximum, normalizer, result = (
                T.alloc_var("float32"),
                T.alloc_var("float32"),
                T.alloc_var("float32"),
            )
            maximum, normalizer, result = (-1e30, 0, 0)
            subgroup = T.cast(T.call_extern("uint32", "tensor_subgroup_size"), "int32")
            if T.min(subgroup, d) >= splits:
                part = tx % splits
                base = (index * splits + part) * (d + 2)
                maximum = T.call_extern("float32", "subgroupMax", parts[base + d])
                factor = T.exp(parts[base + d] - maximum)
                normalizer = T.call_extern(
                    "float32", "subgroupAdd", parts[base + d + 1] * factor
                )
                normalizer *= T.cast(splits, "float32") / T.cast(
                    T.min(subgroup, d), "float32"
                )
                if tx < splits:
                    weights[tx] = factor
                T.sync_threads()
            else:
                for tile in T.serial(T.ceildiv(splits, d)):
                    part = tile * d + tx
                    if part < splits:
                        maximum = T.max(
                            maximum, parts[(index * splits + part) * (d + 2) + d]
                        )
                maximum_reduce(scratch, tx, maximum)
                maximum = scratch[0]
                for tile in T.serial(T.ceildiv(splits, d)):
                    part = tile * d + tx
                    if part < splits:
                        base = (index * splits + part) * (d + 2)
                        factor = T.exp(parts[base + d] - maximum)
                        weights[part] = factor
                        normalizer += parts[base + d + 1] * factor
                T.sync_threads()
                sum_reduce(scratch, tx, normalizer)
                normalizer = scratch[0]
            for part in T.serial(splits):
                result += parts[(index * splits + part) * (d + 2) + tx] * weights[part]
            out[index * d + tx] = T.if_then_else(
                enabled[index // heads] != 0, result / T.max(normalizer, 1e-30), 0
            )
        return out

    return compute


def window_decode(spec, schedule):
    """Coalesced warp-per-key dots avoid transposing short decode KV tiles."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, cap, chunk, window, splits = (
        p[n] for n in ("r", "h", "kh", "d", "capacity", "chunk", "window", "splits")
    )
    if chunk != 1 or d not in (64, 128):
        raise ValueError(
            "coalesced circular attention requires decode and 64/128 channels"
        )
    shape = (rows, kh, cap, d)
    unroll = p.get("key_unroll", 1)
    if unroll not in (1, 2, 4, 8):
        raise ValueError("decode key unroll must be 1, 2, 4 or 8")

    @T.macro
    def score_key(
        score: T.Ref, q0, q1, q2, q3, kc, row, head, token, lane, end, scratch, tx
    ):
        physical = token % cap
        score = q0 * T.cast(
            kc[row, head // (heads // kh), physical, lane], "float32"
        ) + q1 * T.cast(kc[row, head // (heads // kh), physical, lane + 32], "float32")
        if d == 128:
            score += q2 * T.cast(
                kc[row, head // (heads // kh), physical, lane + 64], "float32"
            ) + q3 * T.cast(
                kc[row, head // (heads // kh), physical, lane + 96], "float32"
            )
        if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
            for step in T.unroll(5):
                score += T.call_extern(
                    "float32", "subgroupShuffleXor", score, T.uint32(16 >> step)
                )
        else:
            scratch[tx] = score
            T.sync_threads()
            for step in T.unroll(5):
                if lane < 16 >> step:
                    scratch[tx] += scratch[tx + (16 >> step)]
                T.sync_threads()
            score = scratch[tx - lane]
            T.sync_threads()
        score = T.if_then_else(token < end, score * d ** (-0.5), -1e30)

    def score_keys(scores, q0, q1, q2, q3, kc, row, head, base, lane, end, scratch, tx):
        for j in range(unroll):
            score_key(
                scores[j,][0],
                q0,
                q1,
                q2,
                q3,
                kc,
                row,
                head,
                base + j * 4,
                lane,
                end,
                scratch,
                tx,
            )

    @T.macro
    def max_key(peak: T.Ref, score):
        peak = T.max(peak, score)

    def max_keys(peak, scores):
        for j in range(unroll):
            max_key(peak, scores[j,][0])

    @T.macro
    def probability(value: T.Ref, score, peak, token, end):
        value = T.if_then_else(token < end, T.exp(score - peak), 0)

    @T.macro
    def sum_probability(norm: T.Ref, value):
        norm += value

    def probabilities(probs, scores, peak, base, end, norm):
        for j in range(unroll):
            probability(probs[j,][0], scores[j,][0], peak, base + j * 4, end)
            sum_probability(norm, probs[j,][0])

    def probability_vector(probs):
        return vector([probs[j,][0] for j in range(min(unroll, 4))])

    def upper_probability_vector(probs):
        return vector([probs[j,][0] for j in range(4, 8)])

    def value_vector(vc, row, head, base, channel, end):
        return vector(
            [
                T.if_then_else(
                    base + j * 4 < end,
                    T.cast(
                        vc[row, head // (heads // kh), (base + j * 4) % cap, channel],
                        "float32",
                    ),
                    0,
                )
                for j in range(min(unroll, 4))
            ]
        )

    def upper_value_vector(vc, row, head, base, channel, end):
        return vector(
            [
                T.if_then_else(
                    base + j * 4 < end,
                    T.cast(
                        vc[row, head // (heads // kh), (base + j * 4) % cap, channel],
                        "float32",
                    ),
                    0,
                )
                for j in range(4, 8)
            ]
        )

    @T.macro
    def add_value(acc: T.Ref, probs, vc, row, head, base, channel, end):
        left, right = (
            probability_vector(probs),
            value_vector(vc, row, head, base, channel, end),
        )
        if unroll == 1:
            acc += left * right
        else:
            acc += T.call_extern("float32", "dot", left, right)
        if unroll == 8:
            acc += T.call_extern(
                "float32",
                "dot",
                upper_probability_vector(probs),
                upper_value_vector(vc, row, head, base, channel, end),
            )

    @kernel
    def compute(
        q: Tensor((rows, heads * d), "float32"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((rows * heads * splits * (d + 2),), "float32"):
        out = output((rows * heads * splits * (d + 2),), "float32")
        with T.Kernel(heads * rows, splits, threads=128) as (index, part):
            row, head = (index // heads, index % heads)
            tx = T.get_thread_binding()
            lane, warp = (tx % 32, tx // 32)
            first = T.max(0, positions[row] - window + 1) if window else 0
            last = T.if_then_else(enabled[row] != 0, positions[row] + 1, first)
            span = T.ceildiv(T.ceildiv(T.max(last - first, 0), 32), splits) * 32
            begin, end = (first + part * span, T.min(last, first + (part + 1) * span))
            maxima = T.alloc_shared((4,), "float32")
            sums = T.alloc_shared((4,), "float32")
            values = T.alloc_shared((4, d), "float32")
            scratch = T.alloc_shared((128,), "float32")
            maximum, normalizer = (T.alloc_var("float32"), T.alloc_var("float32"))
            a0, a1 = (T.alloc_var("float32"), T.alloc_var("float32"))
            a2, a3 = (T.alloc_var("float32"), T.alloc_var("float32"))
            maximum, normalizer, a0, a1, a2, a3 = (-1e30, 0, 0, 0, 0, 0)
            q0, q1 = (q[row, head * d + lane], q[row, head * d + lane + 32])
            q2, q3 = (T.alloc_var("float32"), T.alloc_var("float32"))
            q2, q3 = (0, 0)
            if d == 128:
                q2, q3 = (q[row, head * d + lane + 64], q[row, head * d + lane + 96])
            for offset in T.serial(T.ceildiv(T.max(end - begin, 0), 4 * unroll)):
                token = begin + offset * (4 * unroll) + warp
                scores, probs = (registers((unroll,)), registers((unroll,)))
                score_keys(
                    scores, q0, q1, q2, q3, kc, row, head, token, lane, end, scratch, tx
                )
                next_max = T.alloc_var("float32")
                next_max = maximum
                max_keys(next_max, scores)
                correction = T.exp(maximum - next_max)
                normalizer = normalizer * correction
                a0, a1, a2, a3 = (
                    a0 * correction,
                    a1 * correction,
                    a2 * correction,
                    a3 * correction,
                )
                probabilities(probs, scores, next_max, token, end, normalizer)
                add_value(a0, probs, vc, row, head, token, lane, end)
                add_value(a1, probs, vc, row, head, token, lane + 32, end)
                if d == 128:
                    add_value(a2, probs, vc, row, head, token, lane + 64, end)
                    add_value(a3, probs, vc, row, head, token, lane + 96, end)
                maximum = next_max
            values[warp, lane], values[warp, lane + 32] = (a0, a1)
            if d == 128:
                values[warp, lane + 64], values[warp, lane + 96] = (a2, a3)
            if lane == 0:
                maxima[warp], sums[warp] = (maximum, normalizer)
            T.sync_threads()
            if warp == 0:
                peak = T.max(T.max(maxima[0], maxima[1]), T.max(maxima[2], maxima[3]))
                total = T.alloc_var("float32")
                total, a0, a1, a2, a3 = (0, 0, 0, 0, 0)
                for other in T.unroll(4):
                    factor = T.exp(maxima[other] - peak)
                    total += sums[other] * factor
                    a0 += values[other, lane] * factor
                    a1 += values[other, lane + 32] * factor
                    if d == 128:
                        a2 += values[other, lane + 64] * factor
                        a3 += values[other, lane + 96] * factor
                base = (index * splits + part) * (d + 2)
                out[base + lane], out[base + lane + 32] = (a0, a1)
                if d == 128:
                    out[base + lane + 64], out[base + lane + 96] = (a2, a3)
                if lane == 0:
                    out[base + d], out[base + d + 1] = (peak, total)
        return out

    return compute


def tiled_prefill(spec: KernelSpec, schedule: Mapping[str, object]):
    """Share KV tiles across query rows and grouped heads with online softmax."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    chunk = p.get("chunk", 1)
    group = heads // kh
    bk, pad = (p.get("block_k", 32), p.get("key_pad", 1))
    dot_width = p.get("dot_width", 4)
    dtype = p.get(
        "shared_dtype", "float16" if p["kv_dtype"] == "float16" else "float32"
    )
    packed = p.get("packed_shared", False)
    if packed and (
        not (dtype == "float16" and p["kv_dtype"] == "float16" and p.get("unit_scales"))
    ):
        raise ValueError("packed prefill staging requires unit-scale native F16 KV")
    bm = p.get("block_q", min(8, chunk))
    if dtype not in ("float16", "float32") or (
        dtype == "float16" and p["kv_dtype"] != "float16"
    ):
        raise ValueError("half staging requires native half KV")
    scalar_bytes = 2 if dtype == "float16" else 4

    def shared_bytes(q):
        return 4 * q * group * (d + 32) + scalar_bytes * (d * (bk + pad) + bk * d)

    while "block_q" not in p and bm > 4 and (shared_bytes(bm) > 32768):
        bm //= 2
    if (
        d != 64
        or group not in (1, 2, 4, 8)
        or bm not in (4, 8, 16)
        or chunk % bm
        or rows % chunk
        or (bk not in (16, 32))
        or (pad not in (0, 1))
        or (dot_width not in (1, 4))
        or (shared_bytes(bm) > 32768)
    ):
        raise ValueError("unsupported tiled WebGPU attention geometry")
    storage, read = cache_reader(p)
    scale_shape = storage.metadata[0].shape

    def reduction(maximum):

        @T.macro
        def reduce(value: T.Ref, scratch, row, head, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
                for step in T.unroll(5):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(16 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value = value + other
            else:
                scratch[row, head, lane] = value
                T.sync_threads()
                for step in T.unroll(5):
                    if lane < 16 >> step:
                        if maximum:
                            scratch[row, head, lane] = T.max(
                                scratch[row, head, lane],
                                scratch[row, head, lane + (16 >> step)],
                            )
                        else:
                            scratch[row, head, lane] += scratch[
                                row, head, lane + (16 >> step)
                            ]
                    T.sync_threads()
                value = scratch[row, head, 0]
                T.sync_threads()

        return reduce

    maximum, total = (reduction(True), reduction(False))

    def query_vector(queries, i, warp, channel):
        return vector(
            [queries[i, warp, channel * dot_width + j] for j in range(dot_width)]
        )

    def key_vector(keys, channel, lane):
        if packed:
            return vector(
                [
                    T.call_extern(
                        "float32",
                        "tensor_unpack_f16",
                        keys[(channel * dot_width + j) // 2, lane]
                        >> (channel * dot_width + j) % 2 * 16,
                    )
                    for j in range(dot_width)
                ]
            )
        return vector(
            [
                T.cast(keys[channel * dot_width + j, lane], "float32")
                for j in range(dot_width)
            ]
        )

    def probability_vector(scores, i, warp, key):
        return vector([scores[i, warp, key * dot_width + j] for j in range(dot_width)])

    def value_vector(values, key, lane):
        if packed:
            return vector(
                [
                    T.call_extern(
                        "float32",
                        "tensor_unpack_f16",
                        values[key * dot_width + j, lane // 2] >> lane % 2 * 16,
                    )
                    for j in range(dot_width)
                ]
            )
        return vector(
            [
                T.cast(values[key * dot_width + j, lane], "float32")
                for j in range(dot_width)
            ]
        )

    def span(positions, enabled, base):
        last = T.int32(-1)
        for i in range(bm):
            row = T.min(base + i, rows - 1)
            last = T.max(last, T.if_then_else(enabled[row] != 0, positions[row], -1))
        return T.max(0, T.min(last + 1, cap))

    @T.macro
    def probabilities(
        score: T.Ref,
        scores,
        positions,
        enabled,
        running_max: T.Ref,
        normalizer: T.Ref,
        correction: T.Ref,
        base,
        tile,
        warp,
        lane,
        i,
    ):
        row = T.min(base + i, rows - 1)
        valid = (
            base + i < rows
            and enabled[row] != 0
            and (lane < bk)
            and (tile * bk + lane < cap)
            and (tile * bk + lane <= positions[row])
        )
        score = T.if_then_else(valid, score * 0.125, -T.infinity("float32"))
        peak = T.alloc_var("float32")
        peak = score
        maximum(peak, scores, i, warp, lane)
        next_max = T.alloc_var("float32")
        next_max = T.max(running_max, peak)
        correction = T.if_then_else(
            running_max == -T.infinity("float32"), 0, T.exp(running_max - next_max)
        )
        probability = T.alloc_var("float32")
        probability = T.if_then_else(valid, T.exp(score - next_max), 0)
        norm = T.alloc_var("float32")
        norm = probability
        total(norm, scores, i, warp, lane)
        normalizer = normalizer * correction + norm
        running_max = next_max
        scores[i, warp, lane] = probability

    def make_probabilities(
        queries,
        keys,
        scores,
        positions,
        enabled,
        maxima,
        norms,
        factors,
        base,
        tile,
        warp,
        lane,
    ):
        dots = registers((bm,))
        dot_tiles(queries, keys, dots, warp, lane)
        for i in range(bm):
            probabilities(
                dots[i,][0],
                scores,
                positions,
                enabled,
                maxima[i,][0],
                norms[i,][0],
                factors[i,][0],
                base,
                tile,
                warp,
                lane,
                i,
            )

    @T.macro
    def add_score(acc: T.Ref, queries, right, warp, channel, i):
        left = query_vector(queries, i, warp, channel)
        if dot_width == 1:
            acc += left * right
        else:
            acc += T.call_extern("float32", "dot", left, right)

    def score_rows(dots, queries, right, warp, channel):
        for i in range(bm):
            add_score(dots[i,][0], queries, right, warp, channel, i)

    @T.macro
    def dot_tiles(queries, keys, dots, warp, lane):
        for channel in T.unroll(d // dot_width):
            right = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right = key_vector(keys, channel, lane)
            score_rows(dots, queries, right, warp, channel)

    @T.macro
    def rescale(acc: T.Ref, factor):
        acc *= factor

    @T.macro
    def add_value(acc0: T.Ref, acc1: T.Ref, scores, right0, right1, warp, key, i):
        left = probability_vector(scores, i, warp, key)
        if dot_width == 1:
            acc0 += left * right0
            acc1 += left * right1
        else:
            acc0 += T.call_extern("float32", "dot", left, right0)
            acc1 += T.call_extern("float32", "dot", left, right1)

    def value_rows(accum, scores, right0, right1, warp, key):
        for i in range(bm):
            add_value(
                accum[i, 0][0], accum[i, 1][0], scores, right0, right1, warp, key, i
            )

    @T.macro
    def value_tiles(accum, scores, values, warp, lane):
        for key in T.unroll(bk // dot_width):
            right0 = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right1 = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right0 = value_vector(values, key, lane)
            right1 = value_vector(values, key, lane + 32)
            value_rows(accum, scores, right0, right1, warp, key)

    def accumulate(accum, factors, scores, values, warp, lane):
        for i in range(bm):
            for side in range(2):
                rescale(accum[i, side][0], factors[i,][0])
        value_tiles(accum, scores, values, warp, lane)

    @T.macro
    def store(out, enabled, value, norm, base, head, lane, i, side):
        row = base + i
        if row < rows:
            out[(row * heads + head) * d + lane + side * 32] = T.if_then_else(
                enabled[row] != 0, value / T.max(norm, T.float32(1e-20)), 0
            )

    def stores(out, enabled, accum, norms, base, head, lane):
        for i in range(bm):
            for side in range(2):
                store(
                    out,
                    enabled,
                    accum[i, side][0],
                    norms[i,][0],
                    base,
                    head,
                    lane,
                    i,
                    side,
                )

    def initialize_maxima(maxima):
        for i in range(bm):
            set_maximum(maxima[i,][0])

    @T.macro
    def set_maximum(value: T.Ref):
        value = -T.infinity("float32")

    @kernel
    def compute(
        q: Tensor((rows, heads * d), "float32"),
        kc: Tensor(storage.values.shape, storage.values.dtype),
        vc: Tensor(storage.values.shape, storage.values.dtype),
        ks: Tensor(scale_shape, "float32"),
        vs: Tensor(scale_shape, "float32"),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((rows * heads * d,), "float32"):
        out = output((rows * heads * d,), "float32", position=5)
        with T.Kernel(kh, T.ceildiv(rows, bm), threads=group * 32) as (kv_head, block):
            tx = T.get_thread_binding()
            warp, lane = (tx // 32, tx % 32)
            base = block * bm
            slot = base // chunk
            length = span(positions, enabled, base)
            queries = T.alloc_shared((bm, group, d), "float32")
            keys = T.alloc_shared(
                (d // 2 if packed else d, bk + pad), "uint32" if packed else dtype
            )
            values = T.alloc_shared(
                (bk, d // 2 if packed else d), "uint32" if packed else dtype
            )
            scores = T.alloc_shared((bm, group, 32), "float32")
            maxima, norms, factors = (
                registers((bm,)),
                registers((bm,)),
                registers((bm,)),
            )
            accum = registers((bm, 2))
            initialize_maxima(maxima)
            if packed:
                for load in T.serial(T.ceildiv(bm * group * d, group * 32)):
                    flat = load * (group * 32) + tx
                    i, channel = (flat // d, flat % d)
                    if i < bm * group:
                        queries[i // group, i % group, channel] = q[
                            base + i // group,
                            (kv_head * group + i % group) * d + channel,
                        ]
            else:
                for i, channel in T.Parallel(bm * group, d):
                    queries[i // group, i % group, channel] = q[
                        base + i // group, (kv_head * group + i % group) * d + channel
                    ]
            T.sync_threads()
            for tile in T.serial(T.truncdiv(length + bk - 1, bk)):
                if packed:
                    for load in T.serial(T.ceildiv(bk * (d // 2), group * 32)):
                        flat = load * (group * 32) + tx
                        key, pair = (flat // (d // 2), flat % (d // 2))
                        position = tile * bk + key
                        a = T.if_then_else(
                            position < length,
                            read(kc, ks, slot, kv_head, position, pair * 2),
                            0,
                        )
                        b = T.if_then_else(
                            position < length,
                            read(kc, ks, slot, kv_head, position, pair * 2 + 1),
                            0,
                        )
                        c = T.if_then_else(
                            position < length,
                            read(vc, vs, slot, kv_head, position, pair * 2),
                            0,
                        )
                        e = T.if_then_else(
                            position < length,
                            read(vc, vs, slot, kv_head, position, pair * 2 + 1),
                            0,
                        )
                        keys[pair, key] = T.call_extern(
                            "uint32",
                            "pack2x16float",
                            T.call_extern("float32x2", "vec2<f32>", a, b),
                        )
                        values[key, pair] = T.call_extern(
                            "uint32",
                            "pack2x16float",
                            T.call_extern("float32x2", "vec2<f32>", c, e),
                        )
                elif p["kv_dtype"] == "fp8":
                    words = d // 4
                    for load in T.unroll(T.ceildiv(bk * words, group * 32)):
                        flat = load * (group * 32) + tx
                        if flat < bk * words:
                            key = flat // words
                            word = flat % words
                            position = tile * bk + key
                            k_packed = T.if_then_else(
                                position < length, kc[slot, kv_head, position, word], 0
                            )
                            v_packed = T.if_then_else(
                                position < length, vc[slot, kv_head, position, word], 0
                            )
                            key_scale = T.if_then_else(
                                position < length, ks[slot, kv_head, position, 0], 0
                            )
                            value_scale = T.if_then_else(
                                position < length, vs[slot, kv_head, position, 0], 0
                            )
                            for i in T.serial(4):
                                k_code = T.cast(k_packed >> i * 8 & 255, "int32")
                                v_code = T.cast(v_packed >> i * 8 & 255, "int32")
                                k_value = T.cast((k_code ^ 128) - 128, "float32")
                                v_value = T.cast((v_code ^ 128) - 128, "float32")
                                keys[word * 4 + i, key] = k_value * key_scale
                                values[key, word * 4 + i] = v_value * value_scale
                else:
                    for key, channel in T.Parallel(bk, d):
                        position = tile * bk + key
                        keys[channel, key] = T.if_then_else(
                            position < length,
                            read(kc, ks, slot, kv_head, position, channel),
                            0,
                        )
                        values[key, channel] = T.if_then_else(
                            position < length,
                            read(vc, vs, slot, kv_head, position, channel),
                            0,
                        )
                T.sync_threads()
                make_probabilities(
                    queries,
                    keys,
                    scores,
                    positions,
                    enabled,
                    maxima,
                    norms,
                    factors,
                    base,
                    tile,
                    warp,
                    lane,
                )
                T.sync_threads()
                accumulate(accum, factors, scores, values, warp, lane)
                T.sync_threads()
            stores(out, enabled, accum, norms, base, kv_head * group + warp, lane)
        return out

    return compute.with_attr("tirx.noalias", True)


def _attention(p):
    import tilelang.language as T
    from akas.ops.attention.kernel import _score_shuffle as score_shuffle
    from akas.kernels.reductions import tree_reduce
    from akas.kernels.reductions import subgroup_reduce

    r, h, kh, d, cap = (p.get("r", 1), p["h"], p["kh"], p["d"], p["cap"])
    partitioned = r == 1 and p.get("attention_schedule") == "partitioned_values"
    channels, parts = (p["channels"], p["value_parts"]) if partitioned else (d, 1)
    threads = channels * parts if partitioned else 128
    if partitioned and (
        channels not in (16, 32, 64)
        or d % channels
        or parts not in (1, 2, 4, 8, 16)
        or (threads > 1024)
    ):
        raise ValueError("unsupported decode attention distribution")
    fused_scores = partitioned and p.get("fused_scores", False)
    if fused_scores and (threads % 32 or d % 32):
        raise ValueError("fused attention requires complete 32-lane reductions")
    split = (
        partitioned
        and (not fused_scores)
        or (not partitioned and p.get("sg") and (r == 1))
    )
    sg = partitioned or p.get("sg", False)
    max_reduce = subgroup_reduce(threads, "max") if sg else tree_reduce(threads, "max")
    sum_reduce = subgroup_reduce(threads) if sg else tree_reduce(threads)
    shuffle = score_shuffle()
    score_loop = T.unroll if partitioned else T.serial

    @T.macro
    def scores_serial(q, kc, scores, maximum: T.Ref, dot: T.Ref, head, row, pos, tx):
        for tile in T.serial(T.ceildiv(cap, threads)):
            token = tile * threads + tx
            if token < cap:
                dot = -T.infinity("float32")
                if token <= pos[0] + row:
                    dot = 0
                    for j in T.serial(d):
                        dot = dot + q[(row * h + head) * d + j] * T.cast(
                            kc[(token * kh + head // (h // kh)) * d + j], "float32"
                        )
                    dot = dot * d ** (-0.5)
                scores[token] = dot
                maximum = T.max(maximum, dot)

    @T.macro
    def scores_subgroup(q, kc, scores, maximum: T.Ref, dot: T.Ref, head, row, pos, tx):
        if not partitioned:
            for token in T.Parallel(cap):
                scores[token] = -T.infinity("float32")
            T.sync_threads()
        if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
            lane = tx % 32
            for tile in T.serial(T.ceildiv(pos[0] + row + 1, threads // 32)):
                token = tile * (threads // 32) + tx // 32
                dot = 0
                if token <= pos[0] + row:
                    for j in score_loop(d // 32):
                        channel = j * 32 + lane
                        dot = dot + q[(row * h + head) * d + channel] * T.cast(
                            kc[(token * kh + head // (h // kh)) * d + channel],
                            "float32",
                        )
                shuffle(dot)
                if (lane == 0) & (token <= pos[0] + row):
                    scores[token] = dot * d ** (-0.5)
        elif partitioned:
            for tile in T.serial(T.ceildiv(pos[0] + 1, threads)):
                token = tile * threads + tx
                if token <= pos[0]:
                    dot = 0
                    for j in T.serial(d):
                        dot = dot + q[head * d + j] * T.cast(
                            kc[(token * kh + head // (h // kh)) * d + j], "float32"
                        )
                    scores[token] = dot * d ** (-0.5)
        else:
            scores_serial(q, kc, scores, maximum, dot, head, row, pos, tx)
        T.sync_threads()
        for tile in T.serial(T.ceildiv(pos[0] + row + 1, threads)):
            token = tile * threads + tx
            if token < cap:
                if not partitioned or token <= pos[0]:
                    maximum = T.max(maximum, scores[token])

    @T.macro
    def attention(q, vc, out, pos, kc=None):
        with T.Kernel(h, d // channels if partitioned else r, threads=threads) as (
            head,
            block,
        ):
            row = 0 if partitioned else block
            tx = T.get_thread_binding()
            dot = T.alloc_var("float32")
            maximum = T.alloc_var("float32")
            total = T.alloc_var("float32")
            result = T.alloc_var("float32")
            scores = T.alloc_shared((cap,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            if partitioned:
                partials = T.alloc_shared((threads,), "float32")
                channel = tx % channels
                part = tx // channels
            maximum = -T.infinity("float32")
            if split:
                for tile in T.serial(
                    T.ceildiv(pos[0] + row + 1 if sg else cap, threads)
                ):
                    token = tile * threads + tx
                    if token < cap:
                        if not partitioned or token <= pos[0]:
                            scores[token] = q[head * cap + token]
                            maximum = T.max(maximum, scores[token])
            elif sg:
                scores_subgroup(q, kc, scores, maximum, dot, head, row, pos, tx)
            else:
                scores_serial(q, kc, scores, maximum, dot, head, row, pos, tx)
            if sg:
                max_reduce(scratch, tx, maximum)
            else:
                scratch[tx] = maximum
                T.sync_threads()
                max_reduce(scratch, tx)
            total = 0
            for tile in T.serial(T.ceildiv(pos[0] + row + 1 if sg else cap, threads)):
                token = tile * threads + tx
                if token < cap:
                    if not partitioned or token <= pos[0]:
                        scores[token] = T.exp(scores[token] - scratch[0])
                        total = total + scores[token]
            T.sync_threads()
            if sg:
                sum_reduce(scratch, tx, total)
            else:
                scratch[tx] = total
                T.sync_threads()
                sum_reduce(scratch, tx)
            result = 0
            if partitioned:
                for tile in T.serial(T.ceildiv(pos[0] + 1, parts)):
                    token = tile * parts + part
                    if token <= pos[0]:
                        result = result + scores[token] * T.cast(
                            vc[
                                (token * kh + head // (h // kh)) * d
                                + block * channels
                                + channel
                            ],
                            "float32",
                        )
                partials[tx] = result
                T.sync_threads()
                if part == 0:
                    result = 0
                    for other in T.unroll(parts):
                        result = result + partials[other * channels + channel]
                    out[head * d + block * channels + channel] = result / scratch[0]
            elif tx < d:
                if sg:
                    for token in T.serial(pos[0] + row + 1):
                        result = result + scores[token] * T.cast(
                            vc[(token * kh + head // (h // kh)) * d + tx], "float32"
                        )
                else:
                    for token in T.serial(cap):
                        if token <= pos[0] + row:
                            result = result + scores[token] * T.cast(
                                vc[(token * kh + head // (h // kh)) * d + tx], "float32"
                            )
                out[(row * h + head) * d + tx] = result / scratch[0]

    if split:

        @kernel
        def compute(
            q: Tensor(h * cap, "float32"),
            vc: Tensor(cap * kh * d, "float16"),
            pos: Tensor(2, "int32"),
        ) -> Tensor(r * h * d, "float32"):
            out = output(r * h * d, "float32", position=2)
            simt_attention(q, vc, out, pos)
            return out

        return compute
    if not split:

        @kernel
        def compute(
            q: Tensor(h * cap if split else r * h * d, "float32"),
            kc: Tensor(cap * kh * d, "float16"),
            vc: Tensor(cap * kh * d, "float16"),
            pos: Tensor(2, "int32"),
        ) -> Tensor(r * h * d, "float32"):
            out = output(r * h * d, "float32", position=3)
            simt_attention(q, vc, out, pos, kc)
            return out

        return compute


def simt_attention(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import _attention as attention_kernel

    p = {**spec.parameters, **schedule}
    return attention_kernel(p)


def qkv(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    raise ValueError("WebGPU uses separate query/cache normalization kernels")


def _score_shuffle():
    import tilelang.language as T

    def reduce(dot):
        for stride in (16, 8, 4, 2, 1):
            step(dot, stride)

    @T.macro
    def step(dot: T.Ref, stride):
        dot = dot + T.call_extern(
            "float32", "subgroupShuffleXor", dot, T.uint32(stride)
        )

    return reduce


def scores(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import _score_shuffle as score_shuffle

    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    h, kh, d, cap = (p[n] for n in ("h", "kh", "d", "cap"))
    shuffle = score_shuffle()

    @kernel
    def compute(
        q: Tensor((h * d,), "float32"),
        kc: Tensor((cap * kh * d,), "float16"),
        pos: Tensor((2,), "int32"),
    ) -> Tensor((h * cap,), "float32"):
        out = output((h * cap,), "float32", position=2)
        with T.Kernel(h, T.ceildiv(cap, 32), threads=128) as (head, block):
            tx = T.get_thread_binding()
            dot = T.alloc_var("float32")
            if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
                lane = tx % 32
                for tile in T.serial(8):
                    token = block * 32 + tile * 4 + tx // 32
                    dot = 0
                    if token <= pos[0]:
                        for j in T.serial(d // 32):
                            channel = j * 32 + lane
                            dot = dot + q[head * d + channel] * T.cast(
                                kc[(token * kh + head // (h // kh)) * d + channel],
                                "float32",
                            )
                    shuffle(dot)
                    if (lane == 0) & (token < cap):
                        out[head * cap + token] = T.if_then_else(
                            token <= pos[0], dot * d ** (-0.5), -T.infinity("float32")
                        )
            elif tx < 32:
                token = block * 32 + tx
                if token < cap:
                    dot = -T.infinity("float32")
                    if token <= pos[0]:
                        dot = 0
                        for j in T.serial(d):
                            dot = dot + q[head * d + j] * T.cast(
                                kc[(token * kh + head // (h // kh)) * d + j], "float32"
                            )
                        dot = dot * d ** (-0.5)
                    out[head * cap + token] = dot
        return out

    return compute


def attention_scores(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import scores as attention_scores_kernel
    from akas.kernels.spec import KernelSpec

    p = {**spec.parameters, **schedule}
    return attention_scores_kernel(KernelSpec("scores", p), {})


def qkv_mapped_webgpu(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r = p.get("r", 1)
    slots, chunk, pool = (p.get("slots", r), p.get("chunk", 1), p.get("pool", 256))
    rows = slots * chunk
    heads, kh, d, cap, eps, theta = (
        p[n] for n in ("heads", "kv_heads", "d", "capacity", "eps", "theta")
    )
    projection = 2 * heads * d + 2 * kh * d
    if p.get("kv_dtype") == "fp8":
        from akas.kernels.reductions import tree_reduce
        from akas.quantization.storage.e4m3 import portable_scaling

        portable_scale, encode_scaled = portable_scaling()
        maximum = tree_reduce(128, "max")

        @kernel
        def compute(
            proj: Tensor((rows, projection), "float32"),
            qw: Tensor((d,), "float16"),
            kw: Tensor((d,), "float16"),
            mapping: Tensor((slots,), "int32"),
            positions: Tensor((rows,), "int32"),
            active: Tensor((rows,), "int32"),
            kc: Tensor((pool, kh, cap, d // 4), "uint32"),
            vc: Tensor((pool, kh, cap, d // 4), "uint32"),
            ks: Tensor((pool, kh, cap, 2), "float32"),
            vs: Tensor((pool, kh, cap, 2), "float32"),
        ) -> tuple[
            Tensor((pool, kh, cap, d // 4), "uint32"),
            Tensor((pool, kh, cap, d // 4), "uint32"),
            Tensor((pool, kh, cap, 2), "float32"),
            Tensor((pool, kh, cap, 2), "float32"),
            Tensor((rows, heads, d), "float16"),
        ]:
            q = output((rows, heads, d), "float16")
            with T.Kernel(rows, heads + kh, threads=256) as (row, head):
                tx = T.get_thread_binding()
                normal = T.alloc_shared((d,), "float16")
                rotated = T.alloc_shared((d,), "float16")
                vals_v = T.alloc_shared((d,), "float16")
                scratch_k = T.alloc_shared((128,), "float32")
                scratch_v = T.alloc_shared((128,), "float32")
                scales_k = T.alloc_shared((2,), "float32")
                scales_v = T.alloc_shared((2,), "float32")
                squares = T.alloc_fragment((d,), "float32")
                total = T.alloc_fragment((1,), "float32")
                for j in T.Parallel(d):
                    offset = T.if_then_else(
                        head < heads, head * 2 * d, 2 * heads * d + (head - heads) * d
                    )
                    value = T.cast(T.cast(proj[row, offset + j], "float16"), "float32")
                    squares[j] = value * value
                T.reduce_sum(squares, total, dim=0)
                for j in T.Parallel(d):
                    offset = T.if_then_else(
                        head < heads, head * 2 * d, 2 * heads * d + (head - heads) * d
                    )
                    value = T.cast(T.cast(proj[row, offset + j], "float16"), "float32")
                    weight = T.if_then_else(head < heads, qw[j], kw[j])
                    normal[j] = (
                        value
                        * T.rsqrt(total[0] / d + eps)
                        * (1 + T.cast(weight, "float32"))
                    )
                T.sync_threads()
                for j in T.Parallel(d):
                    value = T.alloc_var("float32")
                    value = T.cast(normal[j], "float32")
                    if j < 64:
                        angle = positions[row] * T.exp(
                            T.cast(-2 * (j % 32), "float32")
                            / 64
                            * T.log(T.float32(theta))
                        )
                        pair = T.cast(normal[(j + 32) % 64], "float32")
                        value = value * T.cos(angle) + T.if_then_else(
                            j < 32, -pair, pair
                        ) * T.sin(angle)
                    rotated[j] = value
                    vals_v[j] = T.cast(
                        proj[
                            row, 2 * heads * d + kh * d + T.max(head - heads, 0) * d + j
                        ],
                        "float16",
                    )
                    if (active[row] != 0) & (head < heads):
                        q[row, head, j] = rotated[j]
                T.sync_threads()
                for block in T.serial(2):
                    if tx < 128:
                        scratch_k[tx] = T.abs(
                            T.cast(rotated[block * 128 + tx], "float32")
                        )
                        scratch_v[tx] = T.abs(
                            T.cast(vals_v[block * 128 + tx], "float32")
                        )
                    T.sync_threads()
                    maximum(scratch_k, tx)
                    maximum(scratch_v, tx)
                    if tx == 0:
                        scales_k[block] = portable_scale(scratch_k[0])
                        scales_v[block] = portable_scale(scratch_v[0])
                        if (active[row] != 0) & (head >= heads):
                            ks[
                                mapping[row // chunk],
                                head - heads,
                                positions[row],
                                block,
                            ] = scales_k[block]
                            vs[
                                mapping[row // chunk],
                                head - heads,
                                positions[row],
                                block,
                            ] = scales_v[block]
                    T.sync_threads()
                if (tx < 64) & (active[row] != 0) & (head >= heads):
                    word_k = T.alloc_var("uint32")
                    word_v = T.alloc_var("uint32")
                    word_k = 0
                    word_v = 0
                    blk = tx // 32
                    for i in T.serial(4):
                        ch = tx * 4 + i
                        word_k = (
                            word_k
                            | encode_scaled(
                                T.cast(rotated[ch], "float32"), scales_k[blk]
                            )
                            << i * 8
                        )
                        word_v = (
                            word_v
                            | encode_scaled(
                                T.cast(vals_v[ch], "float32"), scales_v[blk]
                            )
                            << i * 8
                        )
                    kc[mapping[row // chunk], head - heads, positions[row], tx] = word_k
                    vc[mapping[row // chunk], head - heads, positions[row], tx] = word_v
            return (kc, vc, ks, vs, q)

        return compute

    @kernel
    def compute(
        proj: Tensor((rows, projection), "float32"),
        qw: Tensor((d,), "float16"),
        kw: Tensor((d,), "float16"),
        mapping: Tensor((slots,), "int32"),
        positions: Tensor((rows,), "int32"),
        active: Tensor((rows,), "int32"),
        kc: Tensor((pool, kh, cap, d), "float16"),
        vc: Tensor((pool, kh, cap, d), "float16"),
    ) -> tuple[
        Tensor((pool, kh, cap, d), "float16"),
        Tensor((pool, kh, cap, d), "float16"),
        Tensor((rows, heads, d), "float16"),
    ]:
        q = output((rows, heads, d), "float16")
        with T.Kernel(rows, heads + kh, threads=256) as (row, head):
            if active[row] != 0:
                values = T.alloc_shared((d,), "float16")
                squares = T.alloc_fragment((d,), "float32")
                total = T.alloc_fragment((1,), "float32")
                for j in T.Parallel(d):
                    raw = T.cast(
                        T.cast(
                            proj[
                                row,
                                T.if_then_else(
                                    head < heads,
                                    head * 2 * d,
                                    2 * heads * d + (head - heads) * d,
                                )
                                + j,
                            ],
                            "float16",
                        ),
                        "float32",
                    )
                    squares[j] = raw * raw
                T.reduce_sum(squares, total, dim=0)
                for j in T.Parallel(d):
                    raw = T.cast(
                        T.cast(
                            proj[
                                row,
                                T.if_then_else(
                                    head < heads,
                                    head * 2 * d,
                                    2 * heads * d + (head - heads) * d,
                                )
                                + j,
                            ],
                            "float16",
                        ),
                        "float32",
                    )
                    weight = T.if_then_else(head < heads, qw[j], kw[j])
                    values[j] = (
                        raw
                        * T.rsqrt(total[0] / d + eps)
                        * (1 + T.cast(weight, "float32"))
                    )
                for j in T.Parallel(d):
                    value = T.alloc_var("float32")
                    value = T.cast(values[j], "float32")
                    if j < 64:
                        angle = positions[row] * T.exp(
                            T.cast(-2 * (j % 32), "float32")
                            / 64
                            * T.log(T.float32(theta))
                        )
                        pair = T.cast(values[(j + 32) % 64], "float32")
                        value = value * T.cos(angle) + T.if_then_else(
                            j < 32, -pair, pair
                        ) * T.sin(angle)
                    if head < heads:
                        q[row, head, j] = value
                    else:
                        kc[mapping[row // chunk], head - heads, positions[row], j] = (
                            value
                        )
                        vc[mapping[row // chunk], head - heads, positions[row], j] = (
                            T.cast(
                                proj[
                                    row, 2 * heads * d + kh * d + (head - heads) * d + j
                                ],
                                "float16",
                            )
                        )
        return (kc, vc, q)

    return compute


def mapped_webgpu(
    spec: KernelSpec, schedule: Mapping[str, object], *, provider="webgpu"
):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    r = p.get("r", 1)
    slots, chunk, pool = (p.get("slots", r), p.get("chunk", 1), p.get("pool", 256))
    rows = slots * chunk
    heads, kh, d, cap = (p[n] for n in ("heads", "kv_heads", "d", "capacity"))
    group = heads // kh
    projection = 2 * heads * d + 2 * kh * d
    reduce_sum = tree_reduce(256)
    quantized = p.get("kv_dtype") == "fp8"
    if quantized:
        from akas.quantization.kv.fp8.kernel import reference_decoder

        read_kv = reference_decoder(provider=provider)
    else:

        @T.macro
        def read_kv(cache, metadata, slot, head, pos, ch):
            return T.cast(cache[slot, head, pos, ch], "float32")

    @T.macro
    def body(q, kc, vc, ks, vs, proj, mapping, positions, lengths, out):
        with T.Kernel(rows, heads, threads=256) as (row, head):
            tx = T.get_thread_binding()
            batch = row // chunk
            t = row % chunk
            request = mapping[batch]
            valid_row = (request >= 0) & (t < lengths[batch])
            count = T.if_then_else(valid_row, T.min(cap, positions[batch] + t + 1), 0)
            kv_head = head // group
            scratch = T.alloc_shared((256,), "float32")
            running_max = T.alloc_shared((1,), "float32")
            normalizer = T.alloc_shared((1,), "float32")
            factor = T.alloc_shared((1,), "float32")
            prob = T.alloc_shared((1,), "float32")
            acc = T.alloc_var("float32")
            acc = 0
            q_val = T.cast(q[row, head, tx], "float32")
            if tx == 0:
                running_max[0] = -T.infinity("float32")
                normalizer[0] = 0
            T.sync_threads()
            for pos in T.serial(count):
                r_slot = T.max(request, 0)
                k_val = T.cast(
                    T.cast(read_kv(kc, ks, r_slot, kv_head, pos, tx), "float16"),
                    "float32",
                )
                v_val = T.cast(
                    T.cast(read_kv(vc, vs, r_slot, kv_head, pos, tx), "float16"),
                    "float32",
                )
                scratch[tx] = q_val * k_val
                T.sync_threads()
                reduce_sum(scratch, tx)
                if tx == 0:
                    score = scratch[0] * d ** (-0.5)
                    next_max = T.max(running_max[0], score)
                    factor[0] = T.if_then_else(
                        running_max[0] > -T.infinity("float32"),
                        T.exp(running_max[0] - next_max),
                        0,
                    )
                    prob[0] = T.cast(
                        T.cast(T.exp(score - next_max), "float16"), "float32"
                    )
                    normalizer[0] = normalizer[0] * factor[0] + prob[0]
                    running_max[0] = next_max
                T.sync_threads()
                acc = acc * factor[0] + prob[0] * v_val
                T.sync_threads()
            if valid_row:
                gate = T.cast(
                    T.cast(proj[row, head * 2 * d + d + tx], "float16"), "float32"
                )
                normal = T.cast(T.cast(acc / normalizer[0], "float16"), "float32")
                out[row, head * d + tx] = normal / (1 + T.exp(-gate))
            else:
                out[row, head * d + tx] = 0

    if quantized:

        @kernel
        def compute(
            q: Tensor((rows, heads, d), "float16"),
            kc: Tensor((pool, kh, cap, d // 4), "uint32"),
            vc: Tensor((pool, kh, cap, d // 4), "uint32"),
            ks: Tensor((pool, kh, cap, 2), "float32"),
            vs: Tensor((pool, kh, cap, 2), "float32"),
            proj: Tensor((rows, projection), "float32"),
            mapping: Tensor((slots,), "int32"),
            positions: Tensor((slots,), "int32"),
            lengths: Tensor((slots,), "int32"),
        ) -> Tensor((rows, heads * d), "float16"):
            out = output((rows, heads * d), "float16")
            body(q, kc, vc, ks, vs, proj, mapping, positions, lengths, out)
            return out

        return compute

    @kernel
    def compute(
        q: Tensor((rows, heads, d), "float16"),
        kc: Tensor((pool, kh, cap, d), "float16"),
        vc: Tensor((pool, kh, cap, d), "float16"),
        proj: Tensor((rows, projection), "float32"),
        mapping: Tensor((slots,), "int32"),
        positions: Tensor((slots,), "int32"),
        lengths: Tensor((slots,), "int32"),
    ) -> Tensor((rows, heads * d), "float16"):
        out = output((rows, heads * d), "float16")
        body(q, kc, vc, kc, vc, proj, mapping, positions, lengths, out)
        return out

    return compute


def blocked_partial(spec, schedule):
    """Batch independent key dots before updating online softmax state."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    splits, unroll = (p.get("splits", 16), p.get("key_unroll", 4))
    if d != 64 or h % kh or unroll not in (2, 4, 8):
        raise ValueError("unsupported register-tiled attention")
    storage, read = cache_reader(p)

    @T.macro
    def exchange(value, offset):
        return T.call_extern("float32", "subgroupShuffleXor", value, T.uint32(offset))

    @T.macro
    def score_key(score: T.Ref, q0, q1, kc, ks, slot, head, token, lane, end):
        score = T.if_then_else(
            token < end,
            q0 * read(kc, ks, slot, head, token, lane)
            + q1 * read(kc, ks, slot, head, token, lane + 32),
            0,
        )
        for step in T.unroll(5):
            score += exchange(score, 16 >> step)
        score = T.if_then_else(token < end, score * 0.125, -T.infinity("float32"))

    def score_keys(scores, q0, q1, kc, ks, slot, head, base, lane, end):
        for j in range(unroll):
            score_key(
                scores[j,][0], q0, q1, kc, ks, slot, head, base + j * 4, lane, end
            )

    @T.macro
    def max_key(peak: T.Ref, score):
        peak = T.max(peak, score)

    def maximum_key(peak, scores):
        for j in range(unroll):
            max_key(peak, scores[j,][0])

    @T.macro
    def accumulate(
        a0: T.Ref,
        a1: T.Ref,
        norm: T.Ref,
        score,
        peak,
        vc,
        vs,
        slot,
        head,
        token,
        lane,
        end,
    ):
        probability = T.if_then_else(token < end, T.exp(score - peak), 0)
        a0 += probability * T.if_then_else(
            token < end, read(vc, vs, slot, head, token, lane), 0
        )
        a1 += probability * T.if_then_else(
            token < end, read(vc, vs, slot, head, token, lane + 32), 0
        )
        norm += probability

    def accumulate_keys(
        a0, a1, norm, scores, peak, vc, vs, slot, head, base, lane, end
    ):
        for j in range(unroll):
            accumulate(
                a0,
                a1,
                norm,
                scores[j,][0],
                peak,
                vc,
                vs,
                slot,
                head,
                base + j * 4,
                lane,
                end,
            )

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
            maximum, normalizer = (T.alloc_var("float32"), T.alloc_var("float32"))
            a0, a1 = (T.alloc_var("float32"), T.alloc_var("float32"))
            maximum, normalizer, a0, a1 = (-T.infinity("float32"), 0, 0, 0)
            q0, q1 = (q[slot, head * d + lane], q[slot, head * d + lane + 32])
            scores = registers((unroll,))
            for tile in T.serial(T.ceildiv(T.max(end - begin, 0), 4 * unroll)):
                base = begin + tile * 4 * unroll + warp
                score_keys(
                    scores, q0, q1, kc, ks, slot, head // (h // kh), base, lane, end
                )
                peak = T.alloc_var("float32")
                peak = maximum
                maximum_key(peak, scores)
                correction = T.if_then_else(
                    maximum == -T.infinity("float32"), 0, T.exp(maximum - peak)
                )
                normalizer, a0, a1 = (
                    normalizer * correction,
                    a0 * correction,
                    a1 * correction,
                )
                accumulate_keys(
                    a0,
                    a1,
                    normalizer,
                    scores,
                    peak,
                    vc,
                    vs,
                    slot,
                    head // (h // kh),
                    base,
                    lane,
                    end,
                )
                maximum = peak
            values[warp, lane], values[warp, lane + 32] = (a0, a1)
            if lane == 0:
                maxima[warp], sums[warp] = (maximum, normalizer)
            T.sync_threads()
            if warp == 0:
                merged = T.max(T.max(maxima[0], maxima[1]), T.max(maxima[2], maxima[3]))
                norm, result0, result1 = (
                    T.alloc_var("float32"),
                    T.alloc_var("float32"),
                    T.alloc_var("float32"),
                )
                norm, result0, result1 = (0, 0, 0)
                for other in T.unroll(4):
                    factor = T.if_then_else(
                        end > begin, T.exp(maxima[other] - merged), 0
                    )
                    norm += sums[other] * factor
                    result0 += values[other, lane] * factor
                    result1 += values[other, lane + 32] * factor
                offset = (index * splits + split) * 66
                out[offset + lane], out[offset + lane + 32] = (result0, result1)
                if lane == 0:
                    out[offset + 64], out[offset + 65] = (merged, norm)
        return out

    return compute


def channel_partial(spec, schedule):
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group, splits, bk = (h // kh, p.get("splits", 16), p.get("key_rows", 16))
    adaptive = spec.kind == "attention_adaptive_partial"
    granule = p.get("granule", 512)
    packed_shared = p.get("packed_shared", False)
    chains = p.get("dot_chains", 1)
    if chains not in (1, 4):
        raise ValueError("attention dot chains must be one or four")
    if adaptive and (granule not in (64, 128, 512) or granule % bk):
        raise ValueError("unsupported adaptive cache block size")
    if d != 64 or h % kh or group not in (1, 2, 4, 8) or (bk not in (16, 32, 64, 128)):
        raise ValueError("unsupported channel-cooperative attention")
    if p["kv_dtype"] != "float16" or not p.get("unit_scales", False):
        raise ValueError("channel-cooperative attention requires unit-scale half KV")
    if bk == 128 and (not packed_shared):
        raise ValueError("128-token tiles require packed shared KV")
    lanes = 2 if bk >= 64 else 64 // bk
    terms = d // lanes
    storage, read = cache_reader(p)

    @T.macro
    def exchange(value, stride):
        return T.call_extern("float32", "subgroupShuffleXor", value, T.uint32(stride))

    @T.macro
    def load_query(value: T.Ref, q, slot, head, channel):
        value = q[slot, head * d + channel]

    def load_queries(queries, q, slot, head, channel_group):
        for j in range(terms):
            load_query(queries[j,][0], q, slot, head, channel_group * terms + j)

    def tile_range(length, split):
        if adaptive:
            begin = split * granule
            return (
                begin,
                length,
                T.ceildiv(T.max(length - begin, 0), splits * granule) * (granule // bk),
            )
        span = T.ceildiv(length, splits)
        begin, end = (split * span, T.min((split + 1) * span, length))
        return (begin, end, T.ceildiv(T.max(end - begin, 0), bk))

    def tile_start(begin, tile):
        if adaptive:
            return (
                begin
                + tile // (granule // bk) * (splits * granule)
                + tile % (granule // bk) * bk
            )
        return begin + tile * bk

    @T.macro
    def dot_term(score: T.Ref, left, right):
        score += T.call_extern("float32", "dot", left, right)

    def dot_keys(score, queries, keys, key, channel_group):
        if chains == 4:
            partial = registers((4,))
            for j in range(terms // 4):
                for component in range(4):
                    channel = channel_group * terms + j * 4 + component
                    right = (
                        T.call_extern(
                            "float32",
                            "tensor_unpack_f16",
                            keys[channel // 2 * (bk + 1) + key] >> 16 * (channel % 2),
                        )
                        if packed_shared
                        else T.cast(keys[channel * (bk + 1) + key], "float32")
                    )
                    fma_term(
                        partial[component,][0], queries[j * 4 + component,][0], right
                    )
            combine_chains(score, *(partial[j,][0] for j in range(4)))
            return
        for j in range(terms // 4):
            left = vector([queries[j * 4 + k,][0] for k in range(4)])
            if packed_shared:
                right = vector(
                    [
                        T.call_extern(
                            "float32",
                            "tensor_unpack_f16",
                            keys[
                                (channel_group * (terms // 2) + j * 2 + k // 2)
                                * (bk + 1)
                                + key
                            ]
                            >> 16 * (k % 2),
                        )
                        for k in range(4)
                    ]
                )
            else:
                right = vector(
                    [
                        T.cast(
                            keys[(channel_group * terms + j * 4 + k) * (bk + 1) + key],
                            "float32",
                        )
                        for k in range(4)
                    ]
                )
            dot_term(score, left, right)

    def dot_values(acc, probabilities, values, keys, head, channel):
        if chains == 4:
            partial = registers((4,))
            for j in range(bk // 4):
                for component in range(4):
                    token = j * 4 + component
                    word = (
                        (
                            keys[token * (d // 2) + channel // 2]
                            if bk == 128
                            else values[token, channel // 2]
                        )
                        if packed_shared
                        else None
                    )
                    right = (
                        T.call_extern(
                            "float32", "tensor_unpack_f16", word >> channel % 2 * 16
                        )
                        if packed_shared
                        else T.cast(values[token, channel], "float32")
                    )
                    fma_term(partial[component,][0], probabilities[head, token], right)
            combine_chains(acc, *(partial[j,][0] for j in range(4)))
            return
        for j in range(bk // 4):
            left = vector([probabilities[head, j * 4 + k] for k in range(4)])
            if packed_shared:
                right = vector(
                    [
                        T.call_extern(
                            "float32",
                            "tensor_unpack_f16",
                            (
                                keys[(j * 4 + k) * (d // 2) + channel // 2]
                                if bk == 128
                                else values[j * 4 + k, channel // 2]
                            )
                            >> channel % 2 * 16,
                        )
                        for k in range(4)
                    ]
                )
            else:
                right = vector(
                    [T.cast(values[j * 4 + k, channel], "float32") for k in range(4)]
                )
            dot_term(acc, left, right)

    @T.macro
    def fma_term(acc: T.Ref, left, right):
        acc = T.call_extern("float32", "fma", left, right, acc)

    @T.macro
    def combine_chains(acc: T.Ref, a, b, c, e):
        acc += a + b + (c + e)

    @T.macro
    def raw_score(scores, probabilities, head, token):
        if bk >= 64:
            return scores[head, token]
        else:
            return probabilities[head, token]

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
        with T.Kernel(kh, r, splits, threads=group * 64) as (kv_head, slot, split):
            tx = T.get_thread_binding()
            head, local = (tx // 64, tx % 64)
            key, channel_group = (local // lanes, local % lanes)
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, cap), 0
            )
            begin, end, tile_count = tile_range(length, split)
            keys = T.alloc_shared(
                ((d // 2 if packed_shared else d) * (bk + 1),),
                "uint32" if packed_shared else "float16",
            )
            values = T.alloc_shared(
                (
                    1 if bk == 128 else bk,
                    1 if bk == 128 else d // 2 if packed_shared else d,
                ),
                "uint32" if packed_shared else "float16",
            )
            probabilities = T.alloc_shared((group, bk), "float32")
            scores = T.alloc_shared(
                (group if bk >= 64 else 1, bk if bk >= 64 else 1), "float32"
            )
            queries = registers((terms,))
            if not adaptive:
                load_queries(queries, q, slot, kv_head * group + head, channel_group)
            elif begin < length:
                load_queries(queries, q, slot, kv_head * group + head, channel_group)
            maximum, normalizer, acc = (
                T.alloc_var("float32"),
                T.alloc_var("float32"),
                T.alloc_var("float32"),
            )
            maximum, normalizer, acc = (-T.infinity("float32"), 0, 0)
            for tile in T.serial(tile_count):
                base = tile_start(begin, tile)
                if base < end:
                    if packed_shared:
                        for load in T.serial(T.ceildiv(bk * (d // 2), group * 64)):
                            flat = load * (group * 64) + tx
                            token, pair = (flat // (d // 2), flat % (d // 2))
                            a = T.if_then_else(
                                base + token < end,
                                read(kc, ks, slot, kv_head, base + token, pair * 2),
                                0,
                            )
                            b = T.if_then_else(
                                base + token < end,
                                read(kc, ks, slot, kv_head, base + token, pair * 2 + 1),
                                0,
                            )
                            if bk != 128:
                                c = T.if_then_else(
                                    base + token < end,
                                    read(vc, vs, slot, kv_head, base + token, pair * 2),
                                    0,
                                )
                                e = T.if_then_else(
                                    base + token < end,
                                    read(
                                        vc,
                                        vs,
                                        slot,
                                        kv_head,
                                        base + token,
                                        pair * 2 + 1,
                                    ),
                                    0,
                                )
                            keys[pair * (bk + 1) + token] = T.call_extern(
                                "uint32",
                                "pack2x16float",
                                T.call_extern("float32x2", "vec2<f32>", a, b),
                            )
                            if bk != 128:
                                values[token, pair] = T.call_extern(
                                    "uint32",
                                    "pack2x16float",
                                    T.call_extern("float32x2", "vec2<f32>", c, e),
                                )
                    else:
                        for load in T.serial(T.ceildiv(bk * d, group * 64)):
                            flat = load * (group * 64) + tx
                            token, channel = (flat // d, flat % d)
                            keys[channel * (bk + 1) + token] = T.if_then_else(
                                base + token < end,
                                read(kc, ks, slot, kv_head, base + token, channel),
                                0,
                            )
                            values[token, channel] = T.if_then_else(
                                base + token < end,
                                read(vc, vs, slot, kv_head, base + token, channel),
                                0,
                            )
                    T.sync_threads()
                    for score_tile in T.unroll(bk // 32 if bk >= 64 else 1):
                        key_index = key + score_tile * 32
                        score = T.alloc_var("float32")
                        score = 0
                        dot_keys(score, queries, keys, key_index, channel_group)
                        for step in T.unroll(lanes.bit_length() - 1):
                            score += exchange(score, lanes >> step + 1)
                        if channel_group == 0:
                            if bk >= 64:
                                scores[head, key_index] = T.if_then_else(
                                    base + key_index < end,
                                    score * 0.125,
                                    -T.infinity("float32"),
                                )
                            else:
                                probabilities[head, key_index] = T.if_then_else(
                                    base + key_index < end,
                                    score * 0.125,
                                    -T.infinity("float32"),
                                )
                    T.sync_threads()
                    if bk == 128:
                        for load in T.serial(T.ceildiv(bk * (d // 2), group * 64)):
                            flat = load * (group * 64) + tx
                            token, pair = (flat // (d // 2), flat % (d // 2))
                            a = T.if_then_else(
                                base + token < end,
                                read(vc, vs, slot, kv_head, base + token, pair * 2),
                                0,
                            )
                            b = T.if_then_else(
                                base + token < end,
                                read(vc, vs, slot, kv_head, base + token, pair * 2 + 1),
                                0,
                            )
                            keys[flat] = T.call_extern(
                                "uint32",
                                "pack2x16float",
                                T.call_extern("float32x2", "vec2<f32>", a, b),
                            )
                    probability = T.alloc_var("float32")
                    probability = raw_score(scores, probabilities, head, local % bk)
                    peak = T.alloc_var("float32")
                    peak = probability
                    if bk == 128:
                        peak = T.max(peak, scores[head, local + 64])
                    if bk >= 64:
                        if T.call_extern("uint32", "tensor_subgroup_size") >= 64:
                            peak = T.max(peak, exchange(peak, 32))
                        else:
                            peak = T.max(peak, scores[head, local ^ 32])
                            if bk == 128:
                                peak = T.max(peak, scores[head, (local ^ 32) + 64])
                    for step in T.unroll(min(bk, 32).bit_length() - 1):
                        peak = T.max(peak, exchange(peak, min(bk, 32) >> step + 1))
                    next_max = T.max(maximum, peak)
                    correction = T.if_then_else(
                        maximum == -T.infinity("float32"), 0, T.exp(maximum - next_max)
                    )
                    probability = T.if_then_else(
                        base + local % bk < end, T.exp(probability - next_max), 0
                    )
                    norm = T.alloc_var("float32")
                    norm = probability
                    second = T.alloc_var("float32")
                    if bk == 128:
                        second = T.if_then_else(
                            base + local + 64 < end,
                            T.exp(scores[head, local + 64] - next_max),
                            0,
                        )
                        norm += second
                    if bk >= 64:
                        if T.call_extern("uint32", "tensor_subgroup_size") >= 64:
                            norm += exchange(probability, 32)
                            if bk == 128:
                                norm += exchange(second, 32)
                        else:
                            norm += T.if_then_else(
                                base + (local ^ 32) < end,
                                T.exp(scores[head, local ^ 32] - next_max),
                                0,
                            )
                            if bk == 128:
                                norm += T.if_then_else(
                                    base + (local ^ 32) + 64 < end,
                                    T.exp(scores[head, (local ^ 32) + 64] - next_max),
                                    0,
                                )
                    for step in T.unroll(min(bk, 32).bit_length() - 1):
                        norm += exchange(norm, min(bk, 32) >> step + 1)
                    normalizer = normalizer * correction + norm
                    maximum = next_max
                    if local < bk:
                        probabilities[head, local] = probability
                    if bk == 128:
                        probabilities[head, local + 64] = second
                    acc *= correction
                    T.sync_threads()
                    dot_values(acc, probabilities, values, keys, head, local)
                    T.sync_threads()
            offset = ((slot * h + kv_head * group + head) * splits + split) * 66
            out[offset + local] = acc
            if local == 0:
                out[offset + 64], out[offset + 65] = (maximum, normalizer)
        return out

    return compute


def packed_channel_partial(spec, schedule):
    return channel_partial(spec, {**schedule, "packed_shared": True})


def two_pass_partial(spec, schedule):
    """Bounded shared scores: one K pass, one softmax, one coalesced V pass."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector
    from akas.ops.attention.kernel import cache_reader

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group, splits = (h // kh, p.get("splits", 128))
    granule, lanes = (p.get("granule", 128), p.get("key_lanes", 8))
    unroll = p.get("value_unroll", 8)
    chains = p.get("value_chains", 4)
    cached = p.get("stage_cache", False)
    bk = p.get("cache_rows", 64)
    cache_dtype = p.get("cache_dtype", "float16")
    cache_bytes = bk * 65 * (2 if cache_dtype == "float16" else 4) if cached else 0
    extent = (cap + splits * granule - 1) // (splits * granule) * granule
    if (
        d != 64
        or h % kh
        or group not in (1, 2, 4, 8)
        or (lanes not in (4, 8, 16))
        or (unroll not in (4, 8, 16))
        or (chains not in (1, 4))
        or unroll % chains
        or (granule not in (64, 128, 512))
        or (cap > 16384 and cap % 128)
        or (
            cached and (bk not in (32, 64) or cache_dtype not in ("float16", "float32"))
        )
        or (((extent + 1) * group + group * 2) * 4 + cache_bytes > 32768)
    ):
        raise ValueError(
            "unsupported two-pass decode geometry, capacity alignment or shared storage"
        )
    if p["kv_dtype"] != "float16" or not p.get("unit_scales", False):
        raise ValueError("two-pass decode requires unit-scale half KV")
    keys_per_step, terms = (64 // lanes, d // lanes)
    storage, read = cache_reader(p)

    @T.macro
    def read(cache, metadata, slot, head, token, channel):
        return T.cast(cache[slot, head, token, channel], "float32")

    @T.macro
    def exchange(value, stride):
        return T.call_extern("float32", "subgroupShuffleXor", value, T.uint32(stride))

    @T.macro
    def query(value: T.Ref, q, slot, head, channel):
        value = q[slot, head * d + channel]

    def load_query(values, q, slot, head, lane):
        for j in range(terms):
            query(values[j,][0], q, slot, head, lane * terms + j)

    @T.macro
    def add_dot(score: T.Ref, left, right):
        score += T.call_extern("float32", "dot", left, right)

    def score_dot(score, values, kc, ks, slot, kv_head, token, lane, cache=None, key=0):
        for j in range(terms // 4):
            left = vector([values[j * 4 + k,][0] for k in range(4)])
            if cached:
                right = vector(
                    [
                        T.cast(cache[key, lane * terms + j * 4 + k], "float32")
                        for k in range(4)
                    ]
                )
            else:
                right = vector(
                    [
                        read(
                            kc,
                            ks,
                            slot,
                            kv_head,
                            T.min(token, cap - 1),
                            lane * terms + j * 4 + k,
                        )
                        for k in range(4)
                    ]
                )
            add_dot(score, left, right)

    @T.macro
    def add_value(acc: T.Ref, weight, value):
        acc += weight * T.cast(value, "float32")

    def value_step(
        accum,
        scores,
        vc,
        vs,
        slot,
        kv_head,
        head,
        channel,
        tile,
        length,
        count,
        begin,
        cache=None,
        base=0,
    ):
        for u in range(unroll):
            index = base + tile * unroll + u
            token = begin + index // granule * (splits * granule) + index % granule
            if cached:
                add_value(
                    accum[u % chains,][0],
                    scores[head, index],
                    cache[tile * unroll + u, channel],
                )
            else:
                with T.If((index < count) & (token < length)):
                    with T.Then():
                        add_value(
                            accum[u % chains,][0],
                            scores[head, index],
                            read(vc, vs, slot, kv_head, T.min(token, cap - 1), channel),
                        )

    @T.macro
    def load_cache(cache, staged, slot, kv_head, base, length):
        tx = T.get_thread_binding()
        for load in T.serial(T.ceildiv(bk * d, group * 64)):
            flat = load * (group * 64) + tx
            token, channel = (flat // d, flat % d)
            staged[token, channel] = T.if_then_else(
                base + token < length,
                T.cast(
                    cache[slot, kv_head, T.min(base + token, cap - 1), channel],
                    cache_dtype,
                ),
                0,
            )

    @T.macro
    def sum_values(value: T.Ref, other):
        value += other

    def finish_values(accum, value):
        for chain in range(chains):
            sum_values(value, accum[chain,][0])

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
        with T.Kernel(kh, r, splits, threads=group * 64) as (kv_head, slot, split):
            tx = T.get_thread_binding()
            head, local = (tx // 64, tx % 64)
            lane = local % lanes
            length = T.if_then_else(
                enabled[slot] != 0, T.min(positions[slot] + 1, cap), 0
            )
            begin = split * granule
            count = T.ceildiv(T.max(length - begin, 0), splits * granule) * granule
            scores = T.alloc_shared((group, extent + 1), "float32")
            reductions = T.alloc_shared((group, 2), "float32")
            if cached:
                cache_tile = T.alloc_shared((bk, d + 1), cache_dtype)
            queries = registers((terms,))
            accum = registers((chains,))
            maximum = T.alloc_var("float32")
            normalizer = T.alloc_var("float32")
            result = T.alloc_var("float32")
            maximum, normalizer, result = (-T.infinity("float32"), 0, 0)
            if begin < length:
                load_query(queries, q, slot, kv_head * group + head, lane)
                if cached:
                    for tile in T.serial(T.ceildiv(count, bk)):
                        base_index = tile * bk
                        base = (
                            begin
                            + base_index // granule * (splits * granule)
                            + base_index % granule
                        )
                        load_cache(kc, cache_tile, slot, kv_head, base, length)
                        T.sync_threads()
                        for item in T.serial(bk // keys_per_step):
                            key = item * keys_per_step + local // lanes
                            index, token = (base_index + key, base + key)
                            score = T.alloc_var("float32")
                            score = 0
                            score_dot(
                                score,
                                queries,
                                kc,
                                ks,
                                slot,
                                kv_head,
                                token,
                                lane,
                                cache_tile,
                                key,
                            )
                            for step in T.unroll(lanes.bit_length() - 1):
                                score += exchange(score, lanes >> step + 1)
                            score = T.if_then_else(
                                token < length,
                                score * 0.125 * ks[slot, kv_head, 0, 0],
                                -T.infinity("float32"),
                            )
                            maximum = T.max(maximum, score)
                            if lane == 0:
                                scores[head, index] = score
                        T.sync_threads()
                else:
                    for tile in T.serial(T.ceildiv(count, keys_per_step)):
                        index = tile * keys_per_step + local // lanes
                        token = (
                            begin
                            + index // granule * (splits * granule)
                            + index % granule
                        )
                        score = T.alloc_var("float32")
                        score = 0
                        if token < length:
                            score_dot(
                                score, queries, kc, ks, slot, kv_head, token, lane
                            )
                        for step in T.unroll(lanes.bit_length() - 1):
                            score += exchange(score, lanes >> step + 1)
                        score = T.if_then_else(
                            token < length,
                            score * 0.125 * ks[slot, kv_head, 0, 0],
                            -T.infinity("float32"),
                        )
                        maximum = T.max(maximum, score)
                        if lane == 0:
                            scores[head, index] = score
                for step in T.unroll(5):
                    maximum = T.max(maximum, exchange(maximum, 16 >> step))
                if local % 32 == 0:
                    reductions[head, local // 32] = maximum
                T.sync_threads()
                maximum = T.max(reductions[head, 0], reductions[head, 1])
                for tile in T.serial(T.ceildiv(count, 64)):
                    index = tile * 64 + local
                    if index < count:
                        probability = T.exp(scores[head, index] - maximum)
                        scores[head, index] = probability
                        normalizer += probability
                for step in T.unroll(5):
                    normalizer += exchange(normalizer, 16 >> step)
                if local % 32 == 0:
                    reductions[head, local // 32] = normalizer
                T.sync_threads()
                normalizer = reductions[head, 0] + reductions[head, 1]
                if cached:
                    for tile in T.serial(T.ceildiv(count, bk)):
                        base_index = tile * bk
                        base = (
                            begin
                            + base_index // granule * (splits * granule)
                            + base_index % granule
                        )
                        load_cache(vc, cache_tile, slot, kv_head, base, length)
                        T.sync_threads()
                        for item in T.serial(bk // unroll):
                            value_step(
                                accum,
                                scores,
                                vc,
                                vs,
                                slot,
                                kv_head,
                                head,
                                local,
                                item,
                                length,
                                count,
                                begin,
                                cache_tile,
                                base_index,
                            )
                        T.sync_threads()
                else:
                    for tile in T.serial(T.ceildiv(count, unroll)):
                        value_step(
                            accum,
                            scores,
                            vc,
                            vs,
                            slot,
                            kv_head,
                            head,
                            local,
                            tile,
                            length,
                            count,
                            begin,
                        )
                finish_values(accum, result)
                result *= vs[slot, kv_head, 0, 0]
            offset = ((slot * h + kv_head * group + head) * splits + split) * 66
            out[offset + local] = result
            if local == 0:
                out[offset + 64], out[offset + 65] = (maximum, normalizer)
        return out

    return compute


def buffered_partial(spec, schedule):
    return two_pass_partial(spec, {**schedule, "stage_cache": True})


def stream_merge(spec, schedule):
    """Reduce split statistics without a splits-by-depth shared product array."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, h, d, splits = (p[n] for n in ("r", "h", "d", "splits"))
    if d != 64 or splits > 512:
        raise ValueError("streaming merge requires D64 and at most 512 splits")

    @T.macro
    def exchange(value, stride):
        return T.call_extern("float32", "subgroupShuffleXor", value, T.uint32(stride))

    @kernel
    def compute(
        parts: Tensor(r * h * splits * 66, "float32"), enabled: Tensor(r, "int32")
    ) -> Tensor(r * h * d, "float32"):
        out = output(r * h * d, "float32", position=1)
        with T.Kernel(r * h, threads=64) as head:
            tx = T.get_thread_binding()
            weights = T.alloc_shared((splits,), "float32")
            reductions = T.alloc_shared((2,), "float32")
            limits = T.alloc_shared((2,), "float32")
            active_end = T.alloc_var("float32")
            maximum, normalizer, result = (
                T.alloc_var("float32"),
                T.alloc_var("float32"),
                T.alloc_var("float32"),
            )
            maximum, normalizer, result = (-T.infinity("float32"), 0, 0)
            active_end = 0
            for tile in T.serial(T.ceildiv(splits, 64)):
                part = tile * 64 + tx
                if part < splits:
                    if parts[(head * splits + part) * 66 + 65] > 0:
                        maximum = T.max(
                            maximum, parts[(head * splits + part) * 66 + 64]
                        )
                        active_end = T.max(active_end, T.cast(part + 1, "float32"))
            for step in T.unroll(5):
                maximum = T.max(maximum, exchange(maximum, 16 >> step))
                active_end = T.max(active_end, exchange(active_end, 16 >> step))
            if tx % 32 == 0:
                reductions[tx // 32] = maximum
                limits[tx // 32] = active_end
            T.sync_threads()
            maximum = T.max(reductions[0], reductions[1])
            last = T.cast(T.max(limits[0], limits[1]), "int32")
            for tile in T.serial(T.ceildiv(last, 64)):
                part = tile * 64 + tx
                if part < last:
                    norm = parts[(head * splits + part) * 66 + 65]
                    factor = T.if_then_else(
                        norm > 0,
                        T.exp(parts[(head * splits + part) * 66 + 64] - maximum),
                        0,
                    )
                    weights[part] = factor
                    normalizer += norm * factor
            for step in T.unroll(5):
                normalizer += exchange(normalizer, 16 >> step)
            if tx % 32 == 0:
                reductions[tx // 32] = normalizer
            T.sync_threads()
            normalizer = reductions[0] + reductions[1]
            for part in T.serial(last):
                result += parts[(head * splits + part) * 66 + tx] * weights[part]
            out[head * d + tx] = T.if_then_else(
                (enabled[head // h] != 0) & (normalizer > 0), result / normalizer, 0
            )
        return out

    return compute


def cooperative_scores(spec, schedule):
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    if p.get("score_tile") == 256:
        return cooperative_scores_wide(spec, schedule)
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group = h // kh
    tile = p.get("score_tile", 64)
    key_dtype = "float32" if p.get("score_float_shared", False) else "float16"
    if tile not in (32, 64, 128) or (tile >= 64 and key_dtype == "float32"):
        raise ValueError("unsupported cooperative score tile/shared storage")
    if d not in (64, 128) or cap % tile or h % kh or (group not in (1, 2, 4, 8)):
        raise ValueError("unsupported cooperative score geometry")

    def query_vector(q, queries, row, kv_head, head, band, chain):
        if tile == 128:
            return vector(
                [
                    q[row, (kv_head * group + head) * d + band * 16 + chain * 4 + j]
                    for j in range(4)
                ]
            )
        return vector([queries[head, band * 16 + chain * 4 + j] for j in range(4)])

    def key_vector(keys, lane, band, chain):
        if tile == 128:
            return vector(
                [
                    T.cast(
                        keys[
                            band * 16 + chain * 4 + j,
                            lane ^ (band * 16 + chain * 4 + j) % tile,
                        ],
                        "float32",
                    )
                    for j in range(4)
                ]
            )
        return vector(
            [T.cast(keys[band * 16 + chain * 4 + j, lane], "float32") for j in range(4)]
        )

    @T.macro
    def dot_term(acc: T.Ref, q, queries, keys, row, kv_head, head, lane, band, chain):
        acc += T.call_extern(
            "float32",
            "dot",
            query_vector(q, queries, row, kv_head, head, band, chain),
            key_vector(keys, lane, band, chain),
        )

    def dot_terms(accum, q, queries, keys, row, kv_head, head, lane, band):
        for chain in range(4):
            dot_term(
                accum[chain,][0],
                q,
                queries,
                keys,
                row,
                kv_head,
                head,
                lane,
                band,
                chain,
            )

    bands = T.unroll if p.get("score_unroll", False) else T.serial

    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor((r, kh, cap, d), "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * cap,), "float32"):
        out = output((r * h * cap,), "float32")
        with T.Kernel(kh, cap // tile, r, threads=group * tile) as (
            kv_head,
            block,
            row,
        ):
            tx = T.get_thread_binding()
            head, lane = (tx // tile, tx % tile)
            if tile == 128:
                queries = T.alloc_local((1, 1), "float32")
                keys = T.alloc_shared((d, tile), key_dtype)
            else:
                queries = T.alloc_shared((group, d), "float32")
                keys = T.alloc_shared((d, tile + 1), key_dtype)
                for query, channel in T.Parallel(group, d):
                    queries[query, channel] = q[
                        row, (kv_head * group + query) * d + channel
                    ]
            for key, channel in T.Parallel(tile, d):
                if tile == 128:
                    keys[channel, key ^ channel % tile] = T.if_then_else(
                        (enabled[row] != 0) & (block * tile + key <= positions[row]),
                        kc[row, kv_head, block * tile + key, channel],
                        0,
                    )
                else:
                    keys[channel, key] = T.cast(
                        T.if_then_else(
                            (enabled[row] != 0)
                            & (block * tile + key <= positions[row]),
                            kc[row, kv_head, block * tile + key, channel],
                            0,
                        ),
                        key_dtype,
                    )
            T.sync_threads()
            accum = registers((4,))
            for band in bands(d // 16):
                dot_terms(accum, q, queries, keys, row, kv_head, head, lane, band)
            score = accum[0,][0] + accum[1,][0] + (accum[2,][0] + accum[3,][0])
            out[(row * h + kv_head * group + head) * cap + block * tile + lane] = (
                T.if_then_else(
                    (enabled[row] != 0) & (block * tile + lane <= positions[row]),
                    score * d ** (-0.5),
                    -1e30,
                )
            )
        return out

    return compute


def cooperative_scores_wide(spec, schedule):
    """256 keys per group; stage 64 channels at a time within 32 KiB LDS."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    group = h // kh
    if d not in (64, 128) or cap % 256 or h % kh or (group not in (1, 2, 4)):
        raise ValueError("unsupported wide cooperative score geometry")

    def query_vector(q, row, head, dimension, band, chain):
        return vector(
            [
                q[row, head * d + dimension * 64 + band * 16 + chain * 4 + j]
                for j in range(4)
            ]
        )

    def key_vector(keys, lane, band, chain):
        return vector(
            [
                T.cast(
                    keys[band * 16 + chain * 4 + j, lane ^ band * 16 + chain * 4 + j],
                    "float32",
                )
                for j in range(4)
            ]
        )

    @T.macro
    def dot_term(acc: T.Ref, q, keys, row, head, lane, dimension, band, chain):
        acc += T.call_extern(
            "float32",
            "dot",
            query_vector(q, row, head, dimension, band, chain),
            key_vector(keys, lane, band, chain),
        )

    def dot_terms(accum, q, keys, row, head, lane, dimension, band):
        for chain in range(4):
            dot_term(accum[chain,][0], q, keys, row, head, lane, dimension, band, chain)

    bands = T.unroll if p.get("score_unroll", False) else T.serial

    @kernel
    def compute(
        q: Tensor((r, h * d), "float32"),
        kc: Tensor((r, kh, cap, d), "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * cap,), "float32"):
        out = output((r * h * cap,), "float32")
        with T.Kernel(kh, cap // 256, r, threads=group * 256) as (kv_head, block, row):
            tx = T.get_thread_binding()
            head, lane = (tx // 256, tx % 256)
            keys = T.alloc_shared((64, 256), "float16")
            accum = registers((4,))
            if (enabled[row] != 0) & (block * 256 <= positions[row]):
                for dimension in T.serial(d // 64):
                    for key, channel in T.Parallel(256, 64):
                        keys[channel, key ^ channel] = T.if_then_else(
                            block * 256 + key <= positions[row],
                            kc[
                                row,
                                kv_head,
                                block * 256 + key,
                                dimension * 64 + channel,
                            ],
                            0,
                        )
                    T.sync_threads()
                    for band in bands(4):
                        dot_terms(
                            accum,
                            q,
                            keys,
                            row,
                            kv_head * group + head,
                            lane,
                            dimension,
                            band,
                        )
                    T.sync_threads()
            score = accum[0,][0] + accum[1,][0] + (accum[2,][0] + accum[3,][0])
            out[(row * h + kv_head * group + head) * cap + block * 256 + lane] = (
                T.if_then_else(
                    (enabled[row] != 0) & (block * 256 + lane <= positions[row]),
                    score * d ** (-0.5),
                    -1e30,
                )
            )
        return out

    return compute


def group_reduce(maximum):
    import tilelang.language as T

    @T.macro
    def reduce(value: T.Ref, scratch, tx, lane):
        if T.call_extern("uint32", "tensor_subgroup_size") >= 64:
            for step in T.unroll(6):
                other = T.call_extern(
                    "float32", "subgroupShuffleXor", value, T.uint32(32 >> step)
                )
                if maximum:
                    value = T.max(value, other)
                else:
                    value += other
        else:
            scratch[tx] = value
            T.sync_threads()
            for step in T.unroll(6):
                if lane < 32 >> step:
                    if maximum:
                        scratch[tx] = T.max(scratch[tx], scratch[tx + (32 >> step)])
                    else:
                        scratch[tx] += scratch[tx + (32 >> step)]
                T.sync_threads()
            value = scratch[tx - lane]

    return reduce


def cooperative_values(spec, schedule):
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    r, h, kh, d, cap, splits = (
        p[n] for n in ("r", "h", "kh", "d", "capacity", "splits")
    )
    group = h // kh
    extent = (cap + splits * 64 - 1) // (splits * 64) * 64
    value_tile = p.get("value_tile", 64)
    value_dtype = "float32" if p.get("value_float_shared", False) else "float16"
    if value_tile not in (16, 32, 64):
        raise ValueError("unsupported cooperative value tile")
    if d not in (64, 128) or cap % 64 or h % kh or (group not in (1, 2, 4, 8)):
        raise ValueError("unsupported cooperative value geometry")
    if (
        group * extent * 4
        + value_tile * d * (4 if value_dtype == "float32" else 2)
        + group * 64 * 4
        > 32768
    ):
        raise ValueError(
            "cooperative value shared storage exceeds 32 KiB; increase splits"
        )
    maximum_reduce, sum_reduce = (group_reduce(True), group_reduce(False))

    def probability_vector(probs, head, tile, band, chain):
        return vector(
            [
                probs[head, tile * value_tile + band * 16 + chain * 4 + j]
                for j in range(4)
            ]
        )

    def value_vector(values, lane, band, chain, side):
        return vector(
            [
                T.cast(values[band * 16 + chain * 4 + j, lane + side * 64], "float32")
                for j in range(4)
            ]
        )

    @T.macro
    def dot_term(acc: T.Ref, probs, values, head, lane, tile, band, chain, side):
        acc += T.call_extern(
            "float32",
            "dot",
            probability_vector(probs, head, tile, band, chain),
            value_vector(values, lane, band, chain, side),
        )

    def dot_terms(accum, probs, values, head, lane, tile, band):
        for side in range(d // 64):
            for chain in range(4):
                dot_term(
                    accum[side, chain][0],
                    probs,
                    values,
                    head,
                    lane,
                    tile,
                    band,
                    chain,
                    side,
                )

    @T.macro
    def store_value(out, value, row, kv_head, head, part, lane, side):
        offset = ((row * h + kv_head * group + head) * splits + part) * (d + 2)
        out[offset + lane + side * 64] = value

    def store_values(out, accum, row, kv_head, head, part, lane):
        for side in range(d // 64):
            value = (
                accum[side, 0][0]
                + accum[side, 1][0]
                + (accum[side, 2][0] + accum[side, 3][0])
            )
            store_value(out, value, row, kv_head, head, part, lane, side)

    @kernel
    def compute(
        scores: Tensor((r * h * cap,), "float32"),
        vc: Tensor((r, kh, cap, d), "float16"),
        positions: Tensor((r,), "int32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * splits * (d + 2),), "float32"):
        out = output((r * h * splits * (d + 2),), "float32")
        with T.Kernel(kh, r, splits, threads=group * 64) as (kv_head, row, part):
            tx = T.get_thread_binding()
            head, lane = (tx // 64, tx % 64)
            length = T.if_then_else(
                enabled[row] != 0, T.min(positions[row] + 1, cap), 0
            )
            span = T.ceildiv(T.ceildiv(length, 64), splits) * 64
            begin, end = (part * span, T.min((part + 1) * span, length))
            probs = T.alloc_shared((group, extent), "float32")
            values = T.alloc_shared((value_tile, d), value_dtype)
            scratch = T.alloc_shared((group * 64,), "float32")
            maximum, norm = (T.alloc_var("float32"), T.alloc_var("float32"))
            maximum, norm = (-1e30, 0)
            for tile in T.serial(extent // 64):
                index = tile * 64 + lane
                score = T.if_then_else(
                    begin + index < end,
                    scores[
                        (row * h + kv_head * group + head) * cap
                        + T.min(begin + index, cap - 1)
                    ],
                    -1e30,
                )
                maximum = T.max(maximum, score)
            maximum_reduce(maximum, scratch, tx, lane)
            for tile in T.serial(extent // 64):
                index = tile * 64 + lane
                score = T.if_then_else(
                    begin + index < end,
                    scores[
                        (row * h + kv_head * group + head) * cap
                        + T.min(begin + index, cap - 1)
                    ],
                    -1e30,
                )
                probability = T.if_then_else(
                    begin + index < end, T.exp(score - maximum), 0
                )
                probs[head, index] = probability
                norm += probability
            T.sync_threads()
            sum_reduce(norm, scratch, tx, lane)
            accum = registers((d // 64, 4))
            for tile in T.serial(T.ceildiv(T.max(end - begin, 0), value_tile)):
                for key, channel in T.Parallel(value_tile, d):
                    index = begin + tile * value_tile + key
                    values[key, channel] = T.cast(
                        T.if_then_else(
                            index < end,
                            vc[row, kv_head, T.min(index, cap - 1), channel],
                            0,
                        ),
                        value_dtype,
                    )
                T.sync_threads()
                for band in T.unroll(value_tile // 16):
                    dot_terms(accum, probs, values, head, lane, tile, band)
                T.sync_threads()
            store_values(out, accum, row, kv_head, head, part, lane)
            if lane == 0:
                offset = ((row * h + kv_head * group + head) * splits + part) * (d + 2)
                out[offset + d] = maximum
                out[offset + d + 1] = norm
        return out

    return compute


def cooperative_merge(spec, schedule):
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers

    p = {**spec.parameters, **schedule}
    r, h, d, splits, groups = (p[n] for n in ("r", "h", "d", "splits", "merge_splits"))
    count = splits // groups
    if splits % groups or count not in (16, 32, 64) or d not in (64, 128):
        raise ValueError("unsupported hierarchical attention merge geometry")
    from akas.kernels.reductions import subgroup_reduce

    reduce_max, reduce_sum = (subgroup_reduce(d, "max"), subgroup_reduce(d))

    @T.macro
    def product(acc: T.Ref, parts, weights, index, group, tx, part):
        acc += (
            parts[(index * splits + group * count + part) * (d + 2) + tx]
            * weights[part]
        )

    def products(accum, parts, weights, index, group, tx, band):
        for chain in range(4):
            product(
                accum[chain,][0], parts, weights, index, group, tx, band * 4 + chain
            )

    @kernel
    def compute(parts: Tensor((r * h * splits * (d + 2),), "float32")) -> Tensor(
        (r * h * groups * (d + 2),), "float32"
    ):
        out = output((r * h * groups * (d + 2),), "float32")
        with T.Kernel(r * h, groups, threads=d) as (index, group):
            tx = T.get_thread_binding()
            weights = T.alloc_shared((count,), "float32")
            scratch = T.alloc_shared((d,), "float32")
            part = tx % count
            base = (index * splits + group * count + part) * (d + 2)
            maximum, norm = (T.alloc_var("float32"), T.alloc_var("float32"))
            size = T.cast(T.call_extern("uint32", "tensor_subgroup_size"), "int32")
            if T.min(size, d) >= count:
                maximum = T.call_extern("float32", "subgroupMax", parts[base + d])
                factor = T.exp(parts[base + d] - maximum)
                norm = T.call_extern(
                    "float32", "subgroupAdd", parts[base + d + 1] * factor
                )
                norm *= T.cast(count, "float32") / T.cast(T.min(size, d), "float32")
                if tx < count:
                    weights[tx] = factor
                T.sync_threads()
            else:
                maximum = parts[base + d]
                reduce_max(scratch, tx, maximum)
                maximum = scratch[0]
                factor = T.exp(parts[base + d] - maximum)
                if tx < count:
                    weights[tx] = factor
                norm = parts[base + d + 1] * factor * T.cast(count, "float32") / d
                reduce_sum(scratch, tx, norm)
                norm = scratch[0]
            accum = registers((4,))
            for band in T.unroll(count // 4):
                products(accum, parts, weights, index, group, tx, band)
            result = accum[0,][0] + accum[1,][0] + (accum[2,][0] + accum[3,][0])
            offset = (index * groups + group) * (d + 2)
            out[offset + tx] = result
            if tx == 0:
                out[offset + d] = maximum
                out[offset + d + 1] = norm
        return out

    return compute


def projected_gate_merge(spec, schedule):
    import tilelang.language as T
    from akas.kernels.reductions import subgroup_reduce
    from akas.quantization.weights.ggml.definition import weight_storage
    from akas.quantization.storage.packing import packed_loads

    p = {**spec.parameters, **schedule}
    r, h, d, splits, k = (p[n] for n in ("r", "h", "d", "splits", "k"))
    if p["type"] != 2 or d not in (64, 128) or k % d:
        raise ValueError(
            "projected attention gate requires Q4_0 and complete D64/D128 rows"
        )
    count, _ = weight_storage(2, h * k, packed_words=True)
    lanes = min(d, k // 8)
    if k % (lanes * 8):
        raise ValueError(
            "projected attention gate requires complete packed vector tiles"
        )
    planar = p.get("weight_layout", "raw") == "planar"
    _, half_value, word_value = packed_loads()
    sum_reduce, max_reduce = (subgroup_reduce(d), subgroup_reduce(d, "max"))

    @T.macro
    def vector_product(acc: T.Ref, x, row, index, scale, packed, component):
        left = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[row * k + index + component * 16],
            x[row * k + index + component * 16 + 1],
            x[row * k + index + component * 16 + 2],
            x[row * k + index + component * 16 + 3],
        )
        right = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(packed >> component * 4 & 15, "float32") - 8,
            T.cast(packed >> 8 + component * 4 & 15, "float32") - 8,
            T.cast(packed >> 16 + component * 4 & 15, "float32") - 8,
            T.cast(packed >> 24 + component * 4 & 15, "float32") - 8,
        )
        acc += scale * T.call_extern("float32", "dot", left, right)

    @T.macro
    def packed_product(acc: T.Ref, x, w, row, head, tile, lane):
        block = head * (k // 32) + tile * (lanes // 4) + lane // 4
        if planar:
            scale = T.call_extern(
                "float32",
                "tensor_unpack_f16",
                w[h * k // 32 * 4 + block // 2] >> block % 2 * 16 & T.uint32(65535),
            )
            packed = w[block * 4 + lane % 4]
        else:
            scale = half_value(w, block * 18)
            packed = word_value(w, block * 18 + 2 + lane % 4 * 4)
        index = tile * (lanes * 8) + lane // 4 * 32 + lane % 4 * 4
        vector_product(acc, x, row, index, scale, packed, 0)
        vector_product(acc, x, row, index, scale, packed, 1)

    @kernel
    def compute(
        parts: Tensor((r * h * splits * (d + 2),), "float32"),
        x: Tensor((r * k,), "float32"),
        w: Tensor((count,), "uint32"),
        enabled: Tensor((r,), "int32"),
    ) -> Tensor((r * h * d,), "float32"):
        out = output((r * h * d,), "float32", position=3)
        with T.Kernel(r * h, threads=d) as index:
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((d,), "float32")
            weights = T.alloc_shared((splits,), "float32")
            gate, coefficient = (T.alloc_var("float32"), T.alloc_var("float32"))
            gate = 0
            if tx < lanes:
                for tile in T.serial(k // (lanes * 8)):
                    packed_product(gate, x, w, index // h, index % h, tile, tx)
            sum_reduce(scratch, tx, gate)
            coefficient = 1 / (1 + T.exp(-scratch[0]))
            maximum, norm, result = (
                T.alloc_var("float32"),
                T.alloc_var("float32"),
                T.alloc_var("float32"),
            )
            maximum, norm, result = (-1e30, 0, 0)
            subgroup = T.cast(T.call_extern("uint32", "tensor_subgroup_size"), "int32")
            if T.min(subgroup, d) >= splits:
                part = tx % splits
                base = (index * splits + part) * (d + 2)
                maximum = T.call_extern("float32", "subgroupMax", parts[base + d])
                factor = T.exp(parts[base + d] - maximum)
                norm = T.call_extern(
                    "float32", "subgroupAdd", parts[base + d + 1] * factor
                )
                norm *= T.cast(splits, "float32") / T.cast(
                    T.min(subgroup, d), "float32"
                )
                if tx < splits:
                    weights[tx] = factor
                T.sync_threads()
            else:
                T.sync_threads()
                for tile in T.serial(T.ceildiv(splits, d)):
                    split = tile * d + tx
                    if split < splits:
                        maximum = T.max(
                            maximum, parts[(index * splits + split) * (d + 2) + d]
                        )
                max_reduce(scratch, tx, maximum)
                maximum = scratch[0]
                for tile in T.serial(T.ceildiv(splits, d)):
                    split = tile * d + tx
                    if split < splits:
                        offset = (index * splits + split) * (d + 2)
                        weight = T.exp(parts[offset + d] - maximum)
                        weights[split] = weight
                        norm += parts[offset + d + 1] * weight
                T.sync_threads()
                sum_reduce(scratch, tx, norm)
                norm = scratch[0]
            for part in T.serial(splits):
                result += parts[(index * splits + part) * (d + 2) + tx] * weights[part]
            out[index * d + tx] = T.if_then_else(
                enabled[index // h] != 0, result / T.max(norm, 1e-30) * coefficient, 0
            )
        return out

    return compute


def window_prefill_g6(spec, schedule):
    """Group-6 variant of circular KV tiling for Nanbeige GQA."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, cap, chunk, window, splits = (
        p[n] for n in ("r", "h", "kh", "d", "capacity", "chunk", "window", "splits")
    )
    bm, group = (p.get("query_rows", 4), heads // kh)
    shared = 4 * bm * group * (d + 32) + 2 * d * 65
    if (
        d not in (64, 128)
        or bm not in (1, 2, 4, 8)
        or chunk % bm
        or rows % chunk
        or heads % kh
        or (group not in (1, 2, 4, 6, 8))
        or (shared > 32768)
        or (p.get("key_rows", 32) != 32)
    ):
        raise ValueError("unsupported tiled circular attention geometry")
    shape = (rows // chunk, kh, cap, d)

    @T.macro
    def set_value(value: T.Ref, source):
        value = source

    def live_end(positions, enabled, row0, first):
        last = first
        for i in range(bm):
            last = T.max(
                last,
                T.if_then_else(enabled[row0 + i] != 0, positions[row0 + i] + 1, first),
            )
        return last

    def initialize(maxima):
        for value in maxima.values():
            set_value(value[0], -1e30)

    def qvector(queries, i, head, channel):
        return vector([queries[i, head, channel * 4 + j] for j in range(4)])

    def kvector(keys, channel, lane):
        return vector(
            [T.cast(keys[channel * 4 + j, lane], "float32") for j in range(4)]
        )

    @T.macro
    def add_score(value: T.Ref, queries, right, i, head, channel):
        value += T.call_extern(
            "float32", "dot", qvector(queries, i, head, channel), right
        )

    def score_rows(dots, queries, right, head, channel):
        for i in range(bm):
            add_score(dots[i,][0], queries, right, i, head, channel)

    @T.macro
    def dot_tiles(dots, queries, keys, head, lane):
        for channel in T.serial(d // 4):
            right = T.alloc_var("float32x4")
            right = kvector(keys, channel, lane)
            score_rows(dots, queries, right, head, channel)

    def reduction(maximum):

        @T.macro
        def reduce(value: T.Ref, scratch, row, head, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
                for step in T.unroll(5):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(16 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value = value + other
            else:
                scratch[row, head, lane] = value
                T.sync_threads()
                for step in T.unroll(5):
                    if lane < 16 >> step:
                        if maximum:
                            scratch[row, head, lane] = T.max(
                                scratch[row, head, lane],
                                scratch[row, head, lane + (16 >> step)],
                            )
                        else:
                            scratch[row, head, lane] += scratch[
                                row, head, lane + (16 >> step)
                            ]
                    T.sync_threads()
                value = scratch[row, head, 0]
                T.sync_threads()

        return reduce

    reduce_max, reduce_sum = (reduction(True), reduction(False))

    @T.macro
    def probabilities(
        score: T.Ref,
        maximum: T.Ref,
        norm: T.Ref,
        factor: T.Ref,
        probs,
        positions,
        enabled,
        row0,
        base,
        head,
        lane,
        i,
    ):
        row = row0 + i
        live = (
            (enabled[row] != 0)
            & (base + lane <= positions[row])
            & (base + lane > positions[row] - window if window else True)
        )
        score = T.if_then_else(live, score * d ** (-0.5), -1e30)
        peak = T.alloc_var("float32")
        peak = score
        reduce_max(peak, probs, i, head, lane)
        next_max = T.max(maximum, peak)
        factor = T.exp(maximum - next_max)
        probability = T.if_then_else(live, T.exp(score - next_max), 0)
        total = T.alloc_var("float32")
        total = probability
        reduce_sum(total, probs, i, head, lane)
        norm = norm * factor + total
        maximum = next_max
        probs[i, head, lane] = probability

    def softmax_rows(
        dots, maxima, norms, factors, probs, positions, enabled, row0, base, head, lane
    ):
        for i in range(bm):
            probabilities(
                dots[i,][0],
                maxima[i,][0],
                norms[i,][0],
                factors[i,][0],
                probs,
                positions,
                enabled,
                row0,
                base,
                head,
                lane,
                i,
            )

    @T.macro
    def rescale(value: T.Ref, factor):
        value *= factor

    def scale_rows(accum, factors):
        for i in range(bm):
            for side in range(d // 32):
                rescale(accum[i, side][0], factors[i,][0])

    def probability_vector(probs, i, head, key):
        return vector([probs[i, head, key * 4 + j] for j in range(4)])

    def value_vector(values, key, lane, side):
        return vector(
            [T.cast(values[key * 4 + j, lane + side * 32], "float32") for j in range(4)]
        )

    @T.macro
    def add_value(value: T.Ref, probs, right, i, head, key):
        value += T.call_extern(
            "float32", "dot", probability_vector(probs, i, head, key), right
        )

    def value_rows(accum, probs, values, head, lane, key):
        for side in range(d // 32):
            right = value_vector(values, key, lane, side)
            for i in range(bm):
                add_value(accum[i, side][0], probs, right, i, head, key)

    @T.macro
    def value_tiles(accum, probs, values, head, lane):
        for key in T.serial(8):
            value_rows(accum, probs, values, head, lane, key)

    @T.macro
    def write_value(out, value, row0, head, part, lane, i, side):
        offset = (((row0 + i) * heads + head) * splits + part) * (d + 2)
        out[offset + lane + side * 32] = value

    @T.macro
    def write_stats(out, maximum, norm, row0, head, part, lane, i):
        if lane == 0:
            offset = (((row0 + i) * heads + head) * splits + part) * (d + 2)
            out[offset + d] = maximum
            out[offset + d + 1] = norm

    def store_rows(out, accum, maxima, norms, row0, head, part, lane):
        for i in range(bm):
            for side in range(d // 32):
                write_value(out, accum[i, side][0], row0, head, part, lane, i, side)
            write_stats(out, maxima[i,][0], norms[i,][0], row0, head, part, lane, i)

    @kernel
    def compute(
        q: Tensor((rows, heads * d), "float32"),
        kc: Tensor(shape, "float16"),
        vc: Tensor(shape, "float16"),
        positions: Tensor((rows,), "int32"),
        enabled: Tensor((rows,), "int32"),
    ) -> Tensor((rows * heads * splits * (d + 2),), "float32"):
        out = output((rows * heads * splits * (d + 2),), "float32")
        with T.Kernel(kh, rows // bm, splits, threads=group * 32) as (
            kv_head,
            block,
            part,
        ):
            tx = T.get_thread_binding()
            head, lane = (tx // 32, tx % 32)
            row0 = block * bm
            first = T.max(0, positions[row0] - window + 1) if window else 0
            last = live_end(positions, enabled, row0, first)
            span = T.ceildiv(T.ceildiv(T.max(last - first, 0), 32), splits) * 32
            begin, end = (first + part * span, T.min(last, first + (part + 1) * span))
            queries = T.alloc_shared((bm, group, d), "float32")
            keys = T.alloc_shared((d, 33), "float16")
            values = T.alloc_shared((32, d), "float16")
            probs = T.alloc_shared((bm, group, 32), "float32")
            maxima, norms, factors = (
                registers((bm,)),
                registers((bm,)),
                registers((bm,)),
            )
            accum = registers((bm, d // 32))
            initialize(maxima)
            for i in T.unroll(bm):
                for side in T.unroll(d // 32):
                    queries[i, head, lane + side * 32] = q[
                        row0 + i, (kv_head * group + head) * d + lane + side * 32
                    ]
            T.sync_threads()
            for tile in T.serial(T.ceildiv(T.max(end - begin, 0), 32)):
                base = begin + tile * 32
                for key, channel in T.Parallel(32, d):
                    keys[channel, key] = T.if_then_else(
                        base + key < end,
                        kc[row0 // chunk, kv_head, (base + key) % cap, channel],
                        0,
                    )
                    values[key, channel] = T.if_then_else(
                        base + key < end,
                        vc[row0 // chunk, kv_head, (base + key) % cap, channel],
                        0,
                    )
                T.sync_threads()
                dots = registers((bm,))
                dot_tiles(dots, queries, keys, head, lane)
                softmax_rows(
                    dots,
                    maxima,
                    norms,
                    factors,
                    probs,
                    positions,
                    enabled,
                    row0,
                    base,
                    head,
                    lane,
                )
                scale_rows(accum, factors)
                T.sync_threads()
                value_tiles(accum, probs, values, head, lane)
                T.sync_threads()
            store_rows(
                out, accum, maxima, norms, row0, kv_head * group + head, part, lane
            )
        return out

    return compute.with_attr("tirx.noalias", True)


def tiled_prefill_fp8(spec: KernelSpec, schedule: Mapping[str, object]):
    """Nanbeige FP8 prefill: grouped-query tiling with packed controls."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector

    p = {**spec.parameters, **schedule}
    rows, heads, kh, d, cap = (p[n] for n in ("r", "h", "kh", "d", "capacity"))
    chunk = p.get("chunk", 1)
    group = heads // kh
    splits = p.get("splits", 1)
    bk, pad = (p.get("block_k", 32), p.get("key_pad", 1))
    dot_width = p.get("dot_width", 4)
    dtype = p.get("shared_dtype", "float32")
    packed = p.get("packed_shared", False)
    quantized = (
        p.get("kv_quant") == "q8"
        and p["kv_dtype"] == "fp8"
        and (p.get("block_q", 1) == 1)
    )
    q_stride = p.get("q_stride", heads * d)
    if packed and (
        not (dtype == "float16" and p["kv_dtype"] == "float16" and p.get("unit_scales"))
    ):
        raise ValueError("packed prefill staging requires unit-scale native F16 KV")
    bm = p.get("block_q", min(8, chunk))
    if dtype not in ("float16", "float32"):
        raise ValueError("unsupported prefill staging dtype")
    scalar_bytes = 2 if dtype == "float16" else 4

    def shared_bytes(q):
        if quantized:
            buffers = 1
            return (
                4 * q * group * (d + 32 + d // 4 + 4)
                + buffers * (4 * (d // 4) * (bk + pad) + scalar_bytes * bk * d)
                + 4 * bk
            )
        return 4 * q * group * (d + 32) + scalar_bytes * (d * (bk + pad) + bk * d)

    while "block_q" not in p and bm > 4 and (shared_bytes(bm) > 32768):
        bm //= 2
    if (
        d != 128
        or group not in (1, 2, 4, 6, 8)
        or bm not in (1, 4, 8, 16)
        or chunk % bm
        or rows % chunk
        or (bk not in (16, 32))
        or (pad not in (0, 1))
        or (dot_width not in (1, 4))
        or (shared_bytes(bm) > 32768)
    ):
        raise ValueError("unsupported tiled WebGPU attention geometry")
    from akas.ops.attention.definition import cache_storage
    from akas.quantization.kv.fp8.kernel import q8_decoder

    storage = cache_storage(p)
    read = q8_decoder()
    scale_shape = storage.metadata[0].shape

    def reduction(maximum):

        @T.macro
        def reduce(value: T.Ref, scratch, row, head, lane):
            if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
                for step in T.unroll(5):
                    other = T.call_extern(
                        "float32", "subgroupShuffleXor", value, T.uint32(16 >> step)
                    )
                    if maximum:
                        value = T.max(value, other)
                    else:
                        value = value + other
            else:
                scratch[row, head, lane] = value
                T.sync_threads()
                for step in T.unroll(5):
                    if lane < 16 >> step:
                        if maximum:
                            scratch[row, head, lane] = T.max(
                                scratch[row, head, lane],
                                scratch[row, head, lane + (16 >> step)],
                            )
                        else:
                            scratch[row, head, lane] += scratch[
                                row, head, lane + (16 >> step)
                            ]
                    T.sync_threads()
                value = scratch[row, head, 0]
                T.sync_threads()

        return reduce

    maximum, total = (reduction(True), reduction(False))

    def query_vector(queries, i, warp, channel):
        return vector(
            [queries[i, warp, channel * dot_width + j] for j in range(dot_width)]
        )

    def key_vector(keys, channel, lane, buffer):
        if packed:
            return vector(
                [
                    T.call_extern(
                        "float32",
                        "tensor_unpack_f16",
                        keys[buffer, (channel * dot_width + j) // 2, lane]
                        >> (channel * dot_width + j) % 2 * 16,
                    )
                    for j in range(dot_width)
                ]
            )
        return vector(
            [
                T.cast(keys[buffer, channel * dot_width + j, lane], "float32")
                for j in range(dot_width)
            ]
        )

    def probability_vector(scores, i, warp, key):
        return vector([scores[i, warp, key * dot_width + j] for j in range(dot_width)])

    def value_vector(values, key, lane, buffer, value_scales):
        if quantized:
            return vector(
                [
                    T.cast(
                        (
                            T.cast(
                                values[buffer, lane // 4, key * dot_width + j]
                                >> lane % 4 * 8
                                & 255,
                                "int32",
                            )
                            ^ 128
                        )
                        - 128,
                        "float32",
                    )
                    * value_scales[key * dot_width + j]
                    for j in range(dot_width)
                ]
            )
        if packed:
            return vector(
                [
                    T.call_extern(
                        "float32",
                        "tensor_unpack_f16",
                        values[buffer, key * dot_width + j, lane // 2] >> lane % 2 * 16,
                    )
                    for j in range(dot_width)
                ]
            )
        return vector(
            [
                T.cast(values[buffer, key * dot_width + j, lane], "float32")
                for j in range(dot_width)
            ]
        )

    def span(controls, base):
        last = T.int32(-1)
        for i in range(bm):
            row = T.min(base + i, rows - 1)
            control = controls[row]
            position = T.cast(control * 0.5, "int32")
            enabled = T.cast(control, "int32") - 2 * position
            last = T.max(last, T.if_then_else(enabled != 0, position, -1))
        return T.max(0, T.min(last + 1, cap))

    @T.macro
    def probabilities(
        score: T.Ref,
        scores,
        controls,
        running_max: T.Ref,
        normalizer: T.Ref,
        correction: T.Ref,
        base,
        tile,
        warp,
        lane,
        i,
    ):
        row = T.min(base + i, rows - 1)
        control = controls[row]
        position = T.cast(control * 0.5, "int32")
        enabled = T.cast(control, "int32") - 2 * position
        valid = (
            base + i < rows
            and enabled != 0
            and (lane < bk)
            and (tile * bk + lane < cap)
            and (tile * bk + lane <= position)
        )
        score = T.if_then_else(valid, score * d ** (-0.5), -T.infinity("float32"))
        peak = T.alloc_var("float32")
        peak = score
        maximum(peak, scores, i, warp, lane)
        next_max = T.alloc_var("float32")
        next_max = T.max(running_max, peak)
        correction = T.if_then_else(
            running_max == -T.infinity("float32"),
            0,
            T.exp2((running_max - next_max) * 1.4426950408889634),
        )
        probability = T.alloc_var("float32")
        probability = T.if_then_else(
            valid, T.exp2((score - next_max) * 1.4426950408889634), 0
        )
        norm = T.alloc_var("float32")
        norm = probability
        total(norm, scores, i, warp, lane)
        normalizer = normalizer * correction + norm
        running_max = next_max
        scores[i, warp, lane] = probability

    def make_probabilities(
        queries,
        keys,
        scores,
        controls,
        maxima,
        norms,
        factors,
        base,
        tile,
        warp,
        lane,
        q_codes,
        q_scales,
        key_scales,
        buffer,
    ):
        dots = registers((bm,))
        dot_tiles(
            queries, keys, dots, warp, lane, q_codes, q_scales, key_scales, buffer
        )
        for i in range(bm):
            probabilities(
                dots[i,][0],
                scores,
                controls,
                maxima[i,][0],
                norms[i,][0],
                factors[i,][0],
                base,
                tile,
                warp,
                lane,
                i,
            )

    @T.macro
    def add_score(acc: T.Ref, queries, right, warp, channel, i):
        left = query_vector(queries, i, warp, channel)
        if dot_width == 1:
            acc += left * right
        else:
            acc += T.call_extern("float32", "dot", left, right)

    def score_rows(dots, queries, right, warp, channel):
        for i in range(bm):
            add_score(dots[i,][0], queries, right, warp, channel, i)

    @T.macro
    def dot_tiles_quant(
        keys, q_codes, q_scales, key_scales, dots, warp, lane, i, buffer
    ):
        for channel in T.unroll(d // dot_width):
            packed_key = keys[buffer, channel, lane]
            dots[i,][0] = (
                dots[i,][0]
                + T.cast(
                    T.call_extern(
                        "int32", "dot4I8Packed", packed_key, q_codes[i, warp, channel]
                    ),
                    "float32",
                )
                * q_scales[i, warp, channel // 8]
            )
        dots[i,][0] = dots[i,][0] * key_scales[lane]

    @T.macro
    def dot_tiles_float(queries, keys, dots, warp, lane, buffer):
        for channel in T.unroll(d // dot_width):
            right = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right = key_vector(keys, channel, lane, buffer)
            score_rows(dots, queries, right, warp, channel)

    def dot_tiles(
        queries, keys, dots, warp, lane, q_codes, q_scales, key_scales, buffer
    ):
        if quantized:
            for i in range(bm):
                dot_tiles_quant(
                    keys, q_codes, q_scales, key_scales, dots, warp, lane, i, buffer
                )
        else:
            dot_tiles_float(queries, keys, dots, warp, lane, buffer)

    @T.macro
    def rescale(acc: T.Ref, factor):
        acc *= factor

    @T.macro
    def add_value(
        acc0: T.Ref,
        acc1: T.Ref,
        acc2: T.Ref,
        acc3: T.Ref,
        scores,
        right0,
        right1,
        right2,
        right3,
        warp,
        key,
        i,
        buffer,
    ):
        left = probability_vector(scores, i, warp, key)
        if dot_width == 1:
            acc0 += left * right0
            acc1 += left * right1
            acc2 += left * right2
            acc3 += left * right3
        else:
            acc0 += T.call_extern("float32", "dot", left, right0)
            acc1 += T.call_extern("float32", "dot", left, right1)
            acc2 += T.call_extern("float32", "dot", left, right2)
            acc3 += T.call_extern("float32", "dot", left, right3)

    def value_rows(accum, scores, right0, right1, right2, right3, warp, key, buffer):
        for i in range(bm):
            add_value(
                accum[i, 0][0],
                accum[i, 1][0],
                accum[i, 2][0],
                accum[i, 3][0],
                scores,
                right0,
                right1,
                right2,
                right3,
                warp,
                key,
                i,
                buffer,
            )

    @T.macro
    def value_tiles(accum, scores, values, warp, lane, buffer, value_scales):
        for key in T.unroll(bk // dot_width):
            right0 = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right1 = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right2 = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right3 = T.alloc_var("float32x4" if dot_width == 4 else "float32")
            right0 = value_vector(values, key, lane, buffer, value_scales)
            right1 = value_vector(values, key, lane + 32, buffer, value_scales)
            right2 = value_vector(values, key, lane + 64, buffer, value_scales)
            right3 = value_vector(values, key, lane + 96, buffer, value_scales)
            value_rows(accum, scores, right0, right1, right2, right3, warp, key, buffer)

    def accumulate(accum, factors, scores, values, warp, lane, buffer, value_scales):
        for i in range(bm):
            for side in range(d // 32):
                rescale(accum[i, side][0], factors[i,][0])
        value_tiles(accum, scores, values, warp, lane, buffer, value_scales)

    @T.macro
    def store(out, controls, maximum, value, norm, base, head, lane, i, side, split):
        row = base + i
        if row < rows:
            control = controls[row]
            position = T.cast(control * 0.5, "int32")
            enabled = T.cast(control, "int32") - 2 * position
            if splits > 1:
                offset = ((row * heads + head) * splits + split) * (d + 2)
                out[offset + lane + side * 32] = value
                if lane == 0:
                    out[offset + d] = maximum
                    out[offset + d + 1] = norm
            else:
                out[(row * heads + head) * d + lane + side * 32] = T.if_then_else(
                    enabled != 0, value / T.max(norm, T.float32(1e-20)), 0
                )

    def stores(out, controls, accum, maxima, norms, base, head, lane, split):
        for i in range(bm):
            for side in range(d // 32):
                store(
                    out,
                    controls,
                    maxima[i,][0],
                    accum[i, side][0],
                    norms[i,][0],
                    base,
                    head,
                    lane,
                    i,
                    side,
                    split,
                )

    def initialize_maxima(maxima):
        for i in range(bm):
            set_maximum(maxima[i,][0])

    @T.macro
    def set_maximum(value: T.Ref):
        value = -T.infinity("float32")

    @T.macro
    def load_tile(
        kc,
        vc,
        ks,
        vs,
        keys,
        values,
        key_scales,
        value_scales,
        slot,
        kv_head,
        length,
        tile,
        buffer,
    ):
        tx = T.get_thread_binding()
        if packed:
            for load in T.serial(T.ceildiv(bk * (d // 2), group * 32)):
                flat = load * (group * 32) + tx
                key, pair = (flat // (d // 2), flat % (d // 2))
                position = tile * bk + key
                a = T.if_then_else(
                    position < length,
                    read(kc, ks, slot, kv_head, position, pair * 2),
                    0,
                )
                b = T.if_then_else(
                    position < length,
                    read(kc, ks, slot, kv_head, position, pair * 2 + 1),
                    0,
                )
                c = T.if_then_else(
                    position < length,
                    read(vc, vs, slot, kv_head, position, pair * 2),
                    0,
                )
                e = T.if_then_else(
                    position < length,
                    read(vc, vs, slot, kv_head, position, pair * 2 + 1),
                    0,
                )
                keys[buffer, pair, key] = T.call_extern(
                    "uint32",
                    "pack2x16float",
                    T.call_extern("float32x2", "vec2<f32>", a, b),
                )
                values[buffer, key, pair] = T.call_extern(
                    "uint32",
                    "pack2x16float",
                    T.call_extern("float32x2", "vec2<f32>", c, e),
                )
        elif p["kv_dtype"] == "fp8":
            words = d // 4
            for load in T.unroll(T.ceildiv(bk * words, group * 32)):
                flat = load * (group * 32) + tx
                if flat < bk * words:
                    key = flat // words
                    word = flat % words
                    position = tile * bk + key
                    k_packed = T.if_then_else(
                        position < length, kc[slot, kv_head, position, word], 0
                    )
                    v_packed = T.if_then_else(
                        position < length, vc[slot, kv_head, position, word], 0
                    )
                    key_scale = T.if_then_else(
                        position < length, ks[slot, kv_head, position, 0], 0
                    )
                    value_scale = T.if_then_else(
                        position < length, vs[slot, kv_head, position, 0], 0
                    )
                    if quantized:
                        keys[buffer, word, key] = k_packed
                        values[buffer, word, key] = v_packed
                        if word == 0:
                            key_scales[key] = key_scale
                            value_scales[key] = value_scale
                    else:
                        for i in T.serial(4):
                            k_code = T.cast(k_packed >> i * 8 & 255, "int32")
                            v_code = T.cast(v_packed >> i * 8 & 255, "int32")
                            k_value = T.cast((k_code ^ 128) - 128, "float32")
                            v_value = T.cast((v_code ^ 128) - 128, "float32")
                            keys[buffer, word * 4 + i, key] = k_value * key_scale
                            values[buffer, key, word * 4 + i] = v_value * value_scale
        else:
            for key, channel in T.Parallel(bk, d):
                position = tile * bk + key
                keys[buffer, channel, key] = T.if_then_else(
                    position < length, read(kc, ks, slot, kv_head, position, channel), 0
                )
                values[buffer, key, channel] = T.if_then_else(
                    position < length, read(vc, vs, slot, kv_head, position, channel), 0
                )

    out_width = rows * heads * (splits * (d + 2) if splits > 1 else d)

    @kernel
    def compute(
        q: Tensor((rows * q_stride,), "float32"),
        kc: Tensor(storage.values.shape, storage.values.dtype),
        vc: Tensor(storage.values.shape, storage.values.dtype),
        ks: Tensor(scale_shape, "float32"),
        vs: Tensor(scale_shape, "float32"),
        controls: Tensor((rows,), "float32"),
    ) -> Tensor((out_width,), "float32"):
        out = output((out_width,), "float32", position=5)
        with T.Kernel(kh, T.ceildiv(rows, bm), splits, threads=group * 32) as (
            kv_head,
            block,
            split,
        ):
            tx = T.get_thread_binding()
            warp, lane = (tx // 32, tx % 32)
            base = block * bm
            slot = base // chunk
            length = span(controls, base)
            if quantized:
                queries = T.alloc_shared((1,), "float32")
            else:
                queries = T.alloc_shared((bm, group, d), "float32")
            buffer_count = 1
            if quantized:
                keys = T.alloc_shared((buffer_count, d // 4, bk + pad), "uint32")
            else:
                keys = T.alloc_shared(
                    (buffer_count, d // 2 if packed else d, bk + pad),
                    "uint32" if packed else dtype,
                )
            q_codes = T.alloc_shared((bm, group, d // 4), "uint32")
            q_scales = T.alloc_shared((bm, group, 4), "float32")
            key_scales = T.alloc_shared((bk,), "float32")
            value_scales = T.alloc_shared((bk,), "float32")
            if quantized:
                values = T.alloc_shared((buffer_count, d // 4, bk + pad), "uint32")
            else:
                values = T.alloc_shared(
                    (buffer_count, bk, d // 2 if packed else d),
                    "uint32" if packed else dtype,
                )
            scores = T.alloc_shared((bm, group, 32), "float32")
            maxima, norms, factors = (
                registers((bm,)),
                registers((bm,)),
                registers((bm,)),
            )
            accum = registers((bm, d // 32))
            initialize_maxima(maxima)
            if quantized:
                for row in T.serial(bm):
                    peak = T.alloc_var("float32")
                    peak = 0
                    for component in T.serial(4):
                        peak = T.max(
                            peak,
                            T.abs(
                                q[
                                    (base + row) * q_stride
                                    + (kv_head * group + warp) * d
                                    + lane * 4
                                    + component
                                ]
                            ),
                        )
                    for step in T.unroll(3):
                        other = T.call_extern(
                            "float32", "subgroupShuffleXor", peak, T.uint32(1 << step)
                        )
                        peak = T.max(peak, other)
                    q_scale = T.max(peak, T.float32(1e-12)) / 127.0
                    if lane % 8 == 0:
                        q_scales[row, warp, lane // 8] = q_scale
                    packed_q = T.alloc_var("uint32")
                    packed_q = 0
                    for component in T.serial(4):
                        code = T.max(
                            -127,
                            T.min(
                                127,
                                T.cast(
                                    T.round(
                                        q[
                                            (base + row) * q_stride
                                            + (kv_head * group + warp) * d
                                            + lane * 4
                                            + component,
                                        ]
                                        / q_scale
                                    ),
                                    "int32",
                                ),
                            ),
                        )
                        packed_q = (
                            packed_q | T.cast(code & 255, "uint32") << component * 8
                        )
                    q_codes[row, warp, lane] = packed_q
                T.sync_threads()
            elif packed:
                for load in T.serial(T.ceildiv(bm * group * d, group * 32)):
                    flat = load * (group * 32) + tx
                    i, channel = (flat // d, flat % d)
                    if i < bm * group:
                        queries[i // group, i % group, channel] = q[
                            (base + i // group) * q_stride
                            + (kv_head * group + i % group) * d
                            + channel
                        ]
            else:
                for i, channel in T.Parallel(bm * group, d):
                    queries[i // group, i % group, channel] = q[
                        (base + i // group) * q_stride
                        + (kv_head * group + i % group) * d
                        + channel
                    ]
            T.sync_threads()
            tiles = T.truncdiv(length + bk - 1, bk)
            per_split = T.ceildiv(tiles, splits)
            active = T.ceildiv(tiles, per_split)
            if split < active:
                for tile in T.serial(
                    T.min(split * per_split, tiles),
                    T.min((split + 1) * per_split, tiles),
                ):
                    load_tile(
                        kc,
                        vc,
                        ks,
                        vs,
                        keys,
                        values,
                        key_scales,
                        value_scales,
                        slot,
                        kv_head,
                        length,
                        tile,
                        0,
                    )
                    T.sync_threads()
                    make_probabilities(
                        queries,
                        keys,
                        scores,
                        controls,
                        maxima,
                        norms,
                        factors,
                        base,
                        tile,
                        warp,
                        lane,
                        q_codes,
                        q_scales,
                        key_scales,
                        0,
                    )
                    T.sync_threads()
                    accumulate(
                        accum, factors, scores, values, warp, lane, 0, value_scales
                    )
                    T.sync_threads()
                stores(
                    out,
                    controls,
                    accum,
                    maxima,
                    norms,
                    base,
                    kv_head * group + warp,
                    lane,
                    split,
                )
        return out

    return compute.with_attr("tirx.noalias", True)
