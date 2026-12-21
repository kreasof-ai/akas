"""Shared TileLang computations for moe."""

from collections.abc import Mapping

from akas.kernels.kernel import Tensor, kernel, output
from akas.kernels.spec import KernelSpec


def tile_capacity(rows, top, experts, block_m):
    """Bound nonempty expert tiles by both route count and partition overhead."""
    if any(
        type(value) is not int or value < 1 for value in (rows, top, experts, block_m)
    ):
        raise ValueError("expert tile geometry must contain positive integers")
    routes = rows * top
    return min(routes, (routes + block_m - 1) // block_m + experts - 1)


def tile_layouts(parameters):
    """Number of power-of-two row layouts declared by a shared route map."""
    maximum = parameters.get("max_block_m", 64)
    if type(maximum) is not int or maximum not in (4, 8, 16, 32, 64, 128):
        raise ValueError(
            "expert maximum row tile must be a supported power of two from 4 through 128"
        )
    return maximum.bit_length() - 2


def expert_swiglu(spec, schedule):
    """Portable CUDA definition with the common operation factory signature."""
    return _expert_swiglu(spec, schedule, provider="cuda")


def _expert_swiglu(spec, schedule, *, provider):
    """Portable single-token gate/up/SwiGLU with independently bound codecs."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce
    from akas.quantization.weights import bind_parts

    p = {**spec.parameters, **schedule}
    depth, columns, experts, top = (p[n] for n in ("k", "o", "experts", "top"))
    if p["r"] != 1 or p.get("input_dtype", "float32") != "float32":
        raise ValueError("expert SwiGLU requires a single FP32 activation row")
    gate = bind_parts(p["weight_parts"], depth, provider=provider)
    up = bind_parts(p["up_weight_parts"], depth, provider=provider)
    if gate.storage.metadata or up.storage.metadata:
        raise ValueError("expert SwiGLU requires single embedded weight pieces")
    gw, uw = gate.storage.values, up.storage.values
    read_gate, read_up = gate.read, up.read
    threads = p.get("threads", 128)
    if threads not in (64, 128, 256):
        raise ValueError("unsupported portable expert SwiGLU thread count")
    reduce = tree_reduce(threads)
    rounded = p.get("round_inputs", False)

    @kernel
    def compute(
        x: Tensor((1, depth), "float32"),
        w: Tensor(gw.shape, gw.dtype),
        w2: Tensor(uw.shape, uw.dtype),
        ids: Tensor((1, top), "int32"),
        counts: Tensor((experts,), "int32"),
    ) -> Tensor((1, top, columns), "float32"):
        out = output((1, top, columns), "float32")
        with T.Kernel(columns, top, threads=threads) as (column, rank):
            tx = T.get_thread_binding()
            expert = ids[0, rank]
            g = T.alloc_var("float32")
            g = 0
            u = T.alloc_var("float32")
            u = 0
            gs = T.alloc_shared((threads,), "float32")
            us = T.alloc_shared((threads,), "float32")
            for tile in T.serial(T.ceildiv(depth, threads)):
                channel = tile * threads + tx
                if channel < depth:
                    a = T.alloc_var("float32")
                    b = T.alloc_var("float32")
                    value = T.alloc_var("float32")
                    a = read_gate((w,), expert * columns + column, channel)
                    b = read_up((w2,), expert * columns + column, channel)
                    value = x[0, channel]
                    if rounded:
                        a = T.cast(T.cast(a, "float16"), "float32")
                        b = T.cast(T.cast(b, "float16"), "float32")
                        value = T.cast(T.cast(value, "float16"), "float32")
                    g += value * a
                    u += value * b
            gs[tx] = g
            us[tx] = u
            T.sync_threads()
            reduce(gs, tx)
            reduce(us, tx)
            if tx == 0:
                out[0, rank, column] = T.if_then_else(
                    counts[expert] > 0, gs[0] / (1 + T.exp(-gs[0])) * us[0], 0
                )
        return out

    return compute


def expert_tile_map(spec, schedule):
    """Build compact expert-row tasks for every supported projection tile width."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, top, experts = p["r"], p["top"], p["experts"]
    capacity = (rows * top + 3) // 4 + experts

    layout_count = tile_layouts(p)

    @kernel
    def compute(
        counts: Tensor((experts,), "int32"),
    ) -> tuple[
        Tensor((layout_count, capacity), "int32"),
        Tensor((layout_count, capacity), "int32"),
    ]:
        tile_experts = output((layout_count, capacity), "int32")
        tile_rows = output((layout_count, capacity), "int32")
        with T.Kernel(layout_count, threads=32) as layout:
            if T.get_thread_binding() == 0:
                cursor = T.alloc_var("int32")
                cursor = 0
                for expert in T.serial(experts):
                    # Keep the numerator nonnegative for empty experts. This
                    # also avoids signed floor-division correction in WGSL.
                    size = T.truncdiv(counts[expert] + (4 << layout) - 1, 4 << layout)
                    for block in T.serial(size):
                        tile_experts[layout, cursor] = expert
                        tile_rows[layout, cursor] = block
                        cursor += 1
                for index in T.serial(capacity):
                    if index >= cursor:
                        tile_experts[layout, index] = -1
                        tile_rows[layout, index] = 0
        return tile_experts, tile_rows

    return compute


def quantized_routes(spec, schedule):
    """Deterministic compact token routes, shared independently of weight format."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, experts, top = (p["r"], p["experts"], p["top"])

    @kernel
    def compute(
        ids: Tensor((rows, top), "int32"), active: Tensor((rows,), "int32")
    ) -> tuple[Tensor((experts,), "int32"), Tensor((experts, rows), "int32")]:
        counts = output((experts,), "int32")
        routes = output((experts, rows), "int32")
        with T.Kernel(experts, threads=32) as expert:
            for row in T.Parallel(rows):
                routes[expert, row] = -1
            T.sync_threads()
            for lane in T.Parallel(1):
                count = T.alloc_var("int32")
                count = 0
                for row in T.serial(rows):
                    if active[row] != 0:
                        for rank in T.serial(top):
                            if ids[row, rank] == expert:
                                routes[expert, count] = row * top + rank
                                count += 1
                counts[expert] = count
        return (counts, routes)

    return compute


def biased_router(spec, schedule):
    """Select with sigmoid scores plus bias; combine with unbiased probabilities."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, experts, top = (p[name] for name in ("r", "experts", "top"))

    @kernel
    def compute(
        logits: Tensor((rows, experts), "float32"), bias: Tensor((experts,), "float32")
    ) -> tuple[Tensor((rows, top), "int32"), Tensor((rows, top), "float32")]:
        ids = output((rows, top), "int32")
        weights = output((rows, top), "float32")
        with T.Kernel(rows, threads=128) as row:
            scores = T.alloc_fragment((experts,), "float32")
            candidates = T.alloc_fragment((experts,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            first = T.alloc_fragment((1,), "float32")
            chosen = T.alloc_shared((top,), "float32")
            for i in T.Parallel(experts):
                scores[i] = 1 / (1 + T.exp(-logits[row, i])) + bias[i]
            for rank in T.serial(top):
                T.reduce_max(scores, maximum, dim=0)
                for i in T.Parallel(experts):
                    candidates[i] = T.if_then_else(
                        scores[i] == maximum[0],
                        -T.cast(i, "float32"),
                        -T.cast(experts, "float32"),
                    )
                T.reduce_max(candidates, first, dim=0)
                for i in T.Parallel(1):
                    ids[row, rank] = T.cast(-first[0], "int32")
                    chosen[rank] = 1 / (
                        1 + T.exp(-logits[row, T.cast(-first[0], "int32")])
                    )
                T.sync_threads()
                for i in T.Parallel(experts):
                    if i == T.cast(-first[0], "int32"):
                        scores[i] = -T.infinity("float32")
            for rank in T.Parallel(top):
                denominator = T.alloc_var("float32")
                denominator = 1e-6 if p.get("normalize", True) else 1
                if p.get("normalize", True):
                    for i in T.serial(top):
                        denominator += chosen[i]
                weights[row, rank] = chosen[rank] * p.get("scale", 1.0) / denominator
        return ids, weights

    return compute


def routed_combine(spec, schedule):
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, top, width = (p[name] for name in ("r", "top", "c"))
    input_dtype = p.get("input_dtype", "float32")
    if input_dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("invalid routed contribution storage")
    threads = p.get("threads", 128)
    vec = p.get("vector", 1)
    if vec > 1 or threads != 128:

        @kernel
        def compute(
            experts: Tensor((rows, top, width), input_dtype),
            weights: Tensor((rows, top), "float32"),
            active: Tensor((rows,), "int32"),
        ) -> Tensor((rows, width), "float32"):
            out = output((rows, width), "float32")
            with T.Kernel(T.ceildiv(width, threads * vec), rows, threads=threads) as (
                tile,
                row,
            ):
                T.annotate_min_blocks_per_sm(p.get("min_blocks", 1))
                acc = T.alloc_fragment((threads * vec,), "float32")
                T.clear(acc)
                if active[row] != 0:
                    for rank in T.unroll(top):
                        w = weights[row, rank]
                        for lane in T.Parallel(threads * vec):
                            column = tile * threads * vec + lane
                            if column < width:
                                acc[lane] += experts[row, rank, column] * w
                for lane in T.Parallel(threads * vec):
                    column = tile * threads * vec + lane
                    if column < width:
                        out[row, column] = acc[lane]
            return out

        return compute

    @kernel
    def compute(
        experts: Tensor((rows, top, width), input_dtype),
        weights: Tensor((rows, top), "float32"),
        active: Tensor((rows,), "int32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 128), threads=128) as (row, tile):
            for lane in T.Parallel(128):
                column = tile * 128 + lane
                if column < width:
                    value = T.alloc_var("float32")
                    value = 0
                    if active[row] != 0:
                        for rank in T.serial(top):
                            value += experts[row, rank, column] * weights[row, rank]
                    out[row, column] = value
        return out

    return compute


def portable_experts(spec, schedule):
    """Fused encoded expert projection with bounded reduction tiles on WebGPU."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.weights import bind_parts

    p = {**spec.parameters, **schedule}
    rows, top, experts, columns, depth = (
        p[name] for name in ("r", "top", "experts", "o", "k")
    )
    binding = bind_parts(p["weight_parts"], depth, provider="webgpu")
    storage, read = binding.storage.values, binding.read
    bn, bk = p.get("columns", 4), p.get("block_k", 128)
    routed = p.get("routed_input", False)
    shape = (rows, top, depth) if routed else (rows, depth)

    @T.macro
    def projection(x, w, out, expert, route, bx):
        products = T.alloc_fragment((bn, bk), "float32")
        partial = T.alloc_fragment((bn,), "float32")
        accum = T.alloc_fragment((bn,), "float32")
        T.clear(accum)
        for tile in T.serial(T.ceildiv(depth, bk)):
            for i, j in T.Parallel(bn, bk):
                column, channel = bx * bn + i, tile * bk + j
                source = T.alloc_var("float32")
                if routed:
                    source = x[route // top, route % top, T.min(channel, depth - 1)]
                else:
                    source = x[route // top, T.min(channel, depth - 1)]
                products[i, j] = T.if_then_else(
                    column < columns and channel < depth,
                    source
                    * read(
                        (w,),
                        expert * columns + T.min(column, columns - 1),
                        T.min(channel, depth - 1),
                    ),
                    0,
                )
            T.reduce_sum(products, partial, dim=1)
            for i in T.Parallel(bn):
                accum[i] += partial[i]
        for i in T.Parallel(bn):
            if bx * bn + i < columns:
                out[route // top, route % top, bx * bn + i] = accum[i]

    if rows == 1:

        @kernel
        def compute(
            x: Tensor(shape, "float32"),
            w: Tensor(storage.shape, storage.dtype),
            ids: Tensor((rows, top), "int32"),
            counts: Tensor((experts,), "int32"),
        ) -> Tensor((rows, top, columns), "float32"):
            out = output((rows, top, columns), "float32")
            with T.Kernel(T.ceildiv(columns, bn), top, threads=128) as (bx, rank):
                if counts[ids[0, rank]] > 0:
                    projection(x, w, out, ids[0, rank], rank, bx)
                else:
                    for i in T.Parallel(bn):
                        if bx * bn + i < columns:
                            out[0, rank, bx * bn + i] = 0
            return out
    else:

        @kernel
        def compute(
            x: Tensor(shape, "float32"),
            w: Tensor(storage.shape, storage.dtype),
            counts: Tensor((experts,), "int32"),
            routes: Tensor((experts, rows), "int32"),
        ) -> Tensor((rows, top, columns), "float32"):
            out = output((rows, top, columns), "float32")
            with T.Kernel(T.ceildiv(columns, bn), rows, experts, threads=128) as (
                bx,
                index,
                expert,
            ):
                if index < counts[expert]:
                    projection(x, w, out, expert, routes[expert, index], bx)
            return out

    return compute


def _packed_float_experts(spec, schedule, *, provider):
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.weights import bind_parts

    p = {**spec.parameters, **schedule}
    depth, columns, experts, top = (p[n] for n in ("k", "o", "experts", "top"))
    width, unroll = p.get("columns_per_warp", 1), p.get("unroll", 1)
    if p["r"] != 1 or p.get("input_dtype") != "float32" or p.get("round_inputs", False):
        raise ValueError("Packed F32 expert decode needs one F32 row")
    if width not in (1, 2, 4) or unroll not in (1, 2, 4) or depth % 256:
        raise ValueError("Unsupported packed F32 expert geometry")
    codec = bind_parts(p["weight_parts"], depth, provider=provider)
    storage, dot = codec.storage.values, codec.require("dot_float")
    routed = p.get("routed_input", False)
    shape = (1, top, depth) if routed else (1, depth)

    subgroup_size = (
        T.call_extern("uint32", "tensor_subgroup_size")
        if provider == "webgpu"
        else T.uint32(32)
    )

    @T.macro
    def exchange(value, offset):
        if provider == "webgpu":
            return T.call_extern(
                "float32", "subgroupShuffleXor", value, T.cast(offset, "uint32")
            )
        else:
            return T.shfl_xor(value, offset)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
        w: Tensor(storage.shape, storage.dtype),
        ids: Tensor((1, top), "int32"),
        counts: Tensor((experts,), "int32"),
    ) -> Tensor((1, top, columns), "float32"):
        out = output((1, top, columns), "float32")
        flat = T.meta_var(
            T.view(x, (top * depth if routed else depth,), dtype="float32")
        )
        with T.Kernel(T.ceildiv(columns, 4 * width), top, threads=128) as (bx, rank):
            tx = T.get_thread_binding()
            lane, warp = tx % 32, tx // 32
            expert = ids[0, rank]
            scratch = T.alloc_shared((width, 128), "float32")
            accum = T.alloc_local((width,), "float32")
            for col in T.unroll(width):
                accum[col] = 0
            for tile in T.serial(T.ceildiv(depth // 256, unroll)):
                for step in T.unroll(unroll):
                    for col in T.unroll(width):
                        column = (bx * 4 + warp) * width + col
                        if column < columns and tile * unroll + step < depth // 256:
                            accum[col] = dot(
                                (w,),
                                flat,
                                rank * depth if routed else 0,
                                tile * unroll + step,
                                lane,
                                expert * columns + column,
                                accum[col],
                            )
            for col in T.unroll(width):
                if subgroup_size >= 32:
                    for step in T.unroll(5):
                        accum[col] += exchange(accum[col], 16 >> step)
                else:
                    scratch[col, tx] = accum[col]
                    T.sync_threads()
                    for step in T.unroll(5):
                        if lane < 16 >> step:
                            scratch[col, tx] += scratch[col, tx + (16 >> step)]
                        T.sync_threads()
                    accum[col] = scratch[col, tx]
                column = (bx * 4 + warp) * width + col
                if lane == 0 and column < columns:
                    out[0, rank, column] = T.if_then_else(
                        counts[expert] > 0, accum[col], 0
                    )
        return out

    return compute


def biased_softmax_router(spec, schedule):
    """Select using biased logits and normalize the selected unbiased logits."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, experts, top = (p[name] for name in ("r", "experts", "top"))

    @kernel
    def compute(
        logits: Tensor((rows, experts), "float32"), bias: Tensor((experts,), "float32")
    ) -> tuple[Tensor((rows, top), "int32"), Tensor((rows, top), "float32")]:
        ids = output((rows, top), "int32")
        weights = output((rows, top), "float32")
        with T.Kernel(rows, threads=128) as row:
            scores = T.alloc_fragment((experts,), "float32")
            candidates = T.alloc_fragment((experts,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            winner = T.alloc_fragment((1,), "float32")
            chosen = T.alloc_shared((top,), "float32")
            peak = T.alloc_shared((1,), "float32")
            for i in T.Parallel(experts):
                scores[i] = logits[row, i] + bias[i]
            for rank in T.serial(top):
                T.reduce_max(scores, maximum, dim=0)
                for i in T.Parallel(experts):
                    candidates[i] = T.if_then_else(
                        scores[i] == maximum[0],
                        -T.cast(i, "float32"),
                        -T.cast(experts, "float32"),
                    )
                T.reduce_max(candidates, winner, dim=0)
                for i in T.Parallel(1):
                    index = T.cast(-winner[0], "int32")
                    ids[row, rank] = index
                    chosen[rank] = logits[row, index]
                T.sync_threads()
                for i in T.Parallel(experts):
                    if i == T.cast(-winner[0], "int32"):
                        scores[i] = -T.infinity("float32")
            for i in T.Parallel(1):
                peak[0] = chosen[0]
                for rank in T.serial(1, top):
                    peak[0] = T.max(peak[0], chosen[rank])
            T.sync_threads()
            for rank in T.Parallel(top):
                total = T.alloc_var("float32")
                total = 0
                for i in T.serial(top):
                    total += T.exp(chosen[i] - peak[0])
                weights[row, rank] = (
                    p.get("scale", 1.0) * T.exp(chosen[rank] - peak[0]) / total
                )
        return ids, weights

    return compute


def routed_expert_sum(spec, schedule):
    """Reduce expert contributions whose activation already included the route weight."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, top, width = (p[name] for name in ("r", "top", "c"))

    @kernel
    def compute(
        x: Tensor((rows, top, width), "float32"),
        active: Tensor((rows,), "int32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 128), threads=128) as (row, block):
            for lane in T.Parallel(128):
                col = block * 128 + lane
                if col < width:
                    total = T.alloc_var("float32")
                    total = 0
                    if active[row] != 0:
                        for rank in T.unroll(top):
                            value = T.cast(x[row, rank, col], "bfloat16")
                            total += T.cast(value, "float32")
                    out[row, col] = T.cast(T.cast(total, "bfloat16"), "float32")
        return out

    return compute


def decode_moe_combine_bf16(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    r, top, c = (p["r"], p["top"], p["c"])
    expert_dtype = p.get("expert_dtype", "float32")

    @kernel
    def compute(
        experts: Tensor((r, top, c), expert_dtype),
        weights: Tensor((r, top), "float32"),
        shared: Tensor((r, c), "float32"),
        gate: Tensor((r, 1), "float32"),
    ) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (b, tile):
            for j in T.Parallel(256):
                col = tile * 256 + j
                if col < c:
                    total = T.alloc_var("float32")
                    total = 0
                    for rank in T.serial(top):
                        total += (
                            T.cast(T.cast(experts[b, rank, col], "bfloat16"), "float32")
                            * weights[b, rank]
                        )
                    expert_total = T.cast(total, "bfloat16")
                    shared_value = T.cast(T.cast(shared[b, col], "bfloat16"), "float32")
                    shared_gate = T.cast(
                        T.cast(
                            1
                            / (
                                1
                                + T.exp(
                                    -T.cast(T.cast(gate[b, 0], "bfloat16"), "float32")
                                )
                            ),
                            "bfloat16",
                        ),
                        "float32",
                    )
                    shared_product = T.cast(
                        T.cast(shared_value, "bfloat16")
                        * T.cast(shared_gate, "float32"),
                        "bfloat16",
                    )
                    out[b, col] = T.cast(
                        T.cast(expert_total, "float32")
                        + T.cast(shared_product, "float32"),
                        "bfloat16",
                    )
        return out

    return compute


# Shared SIMT implementations. Both WebGPU and HIP register these
# portable kernels from this module.


def simt_expert_swiglu(spec, schedule, *, provider="webgpu"):
    from .kernel import _expert_swiglu as portable

    return portable(spec, schedule, provider=provider)


def register_experts(spec, schedule, *, provider="webgpu"):
    """Grouped expert tiles with warp-aligned columns and private accumulators."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import registers, vector
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.weights import bind_parts

    p = {**spec.parameters, **schedule}
    rows, top, experts, columns, depth = (
        p[n] for n in ("r", "top", "experts", "o", "k")
    )
    bm, bn, bk = (p.get("block_m", 16), p.get("columns", 32), p.get("block_k", 32))
    pad = p.get("rhs_pad", 1)
    dot_width = p.get("dot_width", 4)
    micro_cols = p.get("micro_cols", 2)
    if bm < 128 // (bn // micro_cols):
        micro_cols = 1
    nr = bn // micro_cols
    row_stride = 128 // nr
    transpose = p.get("lhs_transpose", True)
    lhs_pad = p.get("lhs_pad", 1) if transpose else 0
    if (
        bn not in (32, 64)
        or bm not in (4, 8, 16, 32)
        or bm % row_stride
        or (bk not in (32, 64))
    ):
        raise ValueError("invalid register expert tile")
    if (
        micro_cols not in (1, 2)
        or lhs_pad not in (0, 1)
        or pad not in (0, 1, 4)
        or (4 * ((bm + lhs_pad) * bk + bk * (bn + pad)) > 32768)
    ):
        raise ValueError("register expert tile exceeds portable workgroup storage")
    if dot_width not in (1, 4):
        raise ValueError("register expert dot width must be one or four")
    micro_rows = bm // row_stride
    groups = (rows * top + bm - 1) // bm + experts
    capacity = (rows * top + 3) // 4 + experts
    layout_count = tile_layouts(p)
    layout = bm.bit_length() - 3
    binding = bind_parts(p["weight_parts"], depth, provider=provider)
    storage, read = (binding.storage.values, binding.read)
    routed = p.get("routed_input", False)
    shape = (rows, top, depth) if routed else (rows, depth)
    lhs_shape = (bk, bm + lhs_pad) if transpose else (bm, bk)

    @T.macro
    def update(acc: T.Ref, left, right):
        if dot_width == 1:
            acc = acc + left * right
        else:
            acc = acc + T.call_extern("float32", "dot", left, right)

    def accumulate(lhs, rhs, accum, kk, tx):
        right = [
            T.bind(
                vector(
                    [
                        rhs[kk * dot_width + lane, tx % nr + j * nr]
                        for lane in range(dot_width)
                    ]
                )
            )
            for j in range(micro_cols)
        ]
        left = [
            T.bind(
                vector(
                    [
                        lhs[kk * dot_width + lane, tx // nr + i * row_stride]
                        if transpose
                        else lhs[tx // nr + i * row_stride, kk * dot_width + lane]
                        for lane in range(dot_width)
                    ]
                )
            )
            for i in range(micro_rows)
        ]
        for i in range(micro_rows):
            for j in range(micro_cols):
                update(accum[i, j][0], left[i], right[j])

    @T.macro
    def store(out, routes, counts, value, expert, bx, by, tx, i, j):
        index = by * bm + tx // nr + i * row_stride
        if index < counts[expert] and bx * bn + tx % nr + j * nr < columns:
            route = routes[expert, index]
            out[route // top, route % top, bx * bn + tx % nr + j * nr] = value

    def stores(out, routes, counts, accum, expert, bx, by, tx):
        for i in range(micro_rows):
            for j in range(micro_cols):
                store(out, routes, counts, accum[i, j][0], expert, bx, by, tx, i, j)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
        w: Tensor(storage.shape, storage.dtype),
        counts: Tensor((experts,), "int32"),
        routes: Tensor((experts, rows), "int32"),
        tile_experts: Tensor((layout_count, capacity), "int32"),
        tile_rows: Tensor((layout_count, capacity), "int32"),
    ) -> Tensor((rows, top, columns), "float32"):
        out = output((rows, top, columns), "float32")
        with T.Kernel(T.ceildiv(columns, bn), groups, threads=128) as (bx, group):
            expert = tile_experts[layout, group]
            by = tile_rows[layout, group]
            if expert >= 0 and by * bm < counts[expert]:
                tx = T.get_thread_binding()
                lhs = T.alloc_shared(lhs_shape, "float32")
                rhs = T.alloc_shared((bk, bn + pad), "float32")
                accum = registers((micro_rows, micro_cols))
                for tile in T.serial(T.ceildiv(depth, bk)):
                    for i, j in T.Parallel(bm, bk):
                        index = by * bm + i
                        route = T.max(routes[expert, T.min(index, rows - 1)], 0)
                        source = T.alloc_var("float32")
                        if routed:
                            source = x[
                                route // top,
                                route % top,
                                T.min(tile * bk + j, depth - 1),
                            ]
                        else:
                            source = x[route // top, T.min(tile * bk + j, depth - 1)]
                        value = T.if_then_else(
                            index < counts[expert] and tile * bk + j < depth, source, 0
                        )
                        if transpose:
                            lhs[j, i] = value
                        else:
                            lhs[i, j] = value
                    for base in T.serial(T.ceildiv(bn * bk, 128)):
                        pair = base * 128 + tx
                        if pair < bn * bk:
                            i = pair // bk
                            j = pair - i * bk
                            rhs[j, i] = T.if_then_else(
                                bx * bn + i < columns and tile * bk + j < depth,
                                read(
                                    (w,),
                                    expert * columns + T.min(bx * bn + i, columns - 1),
                                    T.min(tile * bk + j, depth - 1),
                                ),
                                0,
                            )
                    T.sync_threads()
                    for kk in T.serial(bk // dot_width):
                        accumulate(lhs, rhs, accum, kk, tx)
                    T.sync_threads()
                stores(out, routes, counts, accum, expert, bx, by, tx)
        return out

    return compute


def tiled_experts(spec, schedule, *, provider="webgpu"):
    """Reuse each decoded weight tile across compact rows of the same expert."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.weights import bind_parts

    p = {**spec.parameters, **schedule}
    rows, top, experts, columns, depth = (
        p[n] for n in ("r", "top", "experts", "o", "k")
    )
    bm, bn, bk = (p.get("block_m", 8), p.get("columns", 32), p.get("block_k", 32))
    pad = p.get("rhs_pad", 1)
    if (
        bm not in (4, 8, 16, 32)
        or bn not in (32, 64)
        or bk not in (32, 64)
        or (pad not in (0, 1, 4))
    ):
        raise ValueError("invalid grouped WebGPU expert tile")
    workgroup_bytes = 4 * (bm * bk + bk * (bn + pad) + bm * bn)
    if workgroup_bytes > 32768:
        raise ValueError("grouped WebGPU expert tile exceeds 32 KiB workgroup storage")
    binding = bind_parts(p["weight_parts"], depth, provider=provider)
    storage, read = (binding.storage.values, binding.read)
    routed = p.get("routed_input", False)
    shape = (rows, top, depth) if routed else (rows, depth)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
        w: Tensor(storage.shape, storage.dtype),
        counts: Tensor((experts,), "int32"),
        routes: Tensor((experts, rows), "int32"),
    ) -> Tensor((rows, top, columns), "float32"):
        out = output((rows, top, columns), "float32")
        with T.Kernel(
            T.ceildiv(columns, bn), T.ceildiv(rows, bm), experts, threads=128
        ) as (bx, by, expert):
            if by * bm < counts[expert]:
                lhs = T.alloc_shared((bm, bk), "float32")
                rhs = T.alloc_shared((bk, bn + pad), "float32")
                accum = T.alloc_fragment((bm, bn), "float32")
                T.clear(accum)
                for tile in T.serial(T.ceildiv(depth, bk)):
                    for i, j in T.Parallel(bm, bk):
                        index = by * bm + i
                        route = T.max(routes[expert, T.min(index, rows - 1)], 0)
                        source = T.alloc_var("float32")
                        if routed:
                            source = x[
                                route // top,
                                route % top,
                                T.min(tile * bk + j, depth - 1),
                            ]
                        else:
                            source = x[route // top, T.min(tile * bk + j, depth - 1)]
                        lhs[i, j] = T.if_then_else(
                            index < counts[expert] and tile * bk + j < depth, source, 0
                        )
                    for i, j in T.Parallel(bn, bk):
                        rhs[j, i] = T.if_then_else(
                            bx * bn + i < columns and tile * bk + j < depth,
                            read(
                                (w,),
                                expert * columns + T.min(bx * bn + i, columns - 1),
                                T.min(tile * bk + j, depth - 1),
                            ),
                            0,
                        )
                    T.sync_threads()
                    for kk in T.serial(bk):
                        for i, j in T.Parallel(bm, bn):
                            accum[i, j] += lhs[i, kk] * rhs[kk, j]
                    T.sync_threads()
                for i, j in T.Parallel(bm, bn):
                    index = by * bm + i
                    if index < counts[expert] and bx * bn + j < columns:
                        route = routes[expert, index]
                        out[route // top, route % top, bx * bn + j] = accum[i, j]
        return out

    return compute


def warp_experts(spec, schedule, *, provider="webgpu"):
    """Decode on logical 32-lane subgroups, with a shared-reduction fallback."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.weights import bind_parts

    p = {**spec.parameters, **schedule}
    top, experts, columns, depth = (p[n] for n in ("top", "experts", "o", "k"))
    binding = bind_parts(p["weight_parts"], depth, provider=provider)
    storage, read = (binding.storage.values, binding.read)
    routed = p.get("routed_input", False)
    shape = (1, top, depth) if routed else (1, depth)

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
        w: Tensor(storage.shape, storage.dtype),
        ids: Tensor((1, top), "int32"),
        counts: Tensor((experts,), "int32"),
    ) -> Tensor((1, top, columns), "float32"):
        out = output((1, top, columns), "float32")
        with T.Kernel(T.ceildiv(columns, 4), top, threads=128) as (bx, rank):
            tx = T.get_thread_binding()
            lane, warp = (tx % 32, tx // 32)
            scratch = T.alloc_shared((128,), "float32")
            accum = T.alloc_var("float32")
            accum = 0
            for tile in T.serial(T.ceildiv(depth, 32)):
                channel = tile * 32 + lane
                if channel < depth and bx * 4 + warp < columns:
                    value = T.alloc_var("float32")
                    if routed:
                        value = x[0, rank, channel]
                    else:
                        value = x[0, channel]
                    accum += value * read(
                        (w,), ids[0, rank] * columns + bx * 4 + warp, channel
                    )
            if T.call_extern("uint32", "tensor_subgroup_size") >= 32:
                accum += T.call_extern(
                    "float32", "subgroupShuffleXor", accum, T.uint32(16)
                )
                accum += T.call_extern(
                    "float32", "subgroupShuffleXor", accum, T.uint32(8)
                )
                accum += T.call_extern(
                    "float32", "subgroupShuffleXor", accum, T.uint32(4)
                )
                accum += T.call_extern(
                    "float32", "subgroupShuffleXor", accum, T.uint32(2)
                )
                accum += T.call_extern(
                    "float32", "subgroupShuffleXor", accum, T.uint32(1)
                )
            else:
                scratch[tx] = accum
                T.sync_threads()
                if lane < 16:
                    scratch[tx] += scratch[tx + 16]
                T.sync_threads()
                if lane < 8:
                    scratch[tx] += scratch[tx + 8]
                T.sync_threads()
                if lane < 4:
                    scratch[tx] += scratch[tx + 4]
                T.sync_threads()
                if lane < 2:
                    scratch[tx] += scratch[tx + 2]
                T.sync_threads()
                if lane < 1:
                    scratch[tx] += scratch[tx + 1]
                T.sync_threads()
                accum = scratch[tx]
            if lane == 0 and bx * 4 + warp < columns:
                out[0, rank, bx * 4 + warp] = T.if_then_else(
                    counts[ids[0, rank]] > 0, accum, 0
                )
        return out

    return compute


def packed_float_experts(spec, schedule, *, provider="webgpu"):
    """Decode through the codec F32 lane-product capability."""
    from .kernel import _packed_float_experts

    return _packed_float_experts(spec, schedule, provider=provider)


def simt_routed_expert_sum(spec, schedule):
    """Sum routed FP32 contributions with the reference's BF16 rounding."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.rounding import round_values

    p = {**spec.parameters, **schedule}
    rows, top, width = (p[name] for name in ("r", "top", "c"))
    rounded = round_values("bfloat16")

    @kernel
    def compute(
        x: Tensor((rows, top, width), "float32"), active: Tensor((rows,), "int32")
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 128), threads=128) as (row, block):
            for lane in T.Parallel(128):
                col = block * 128 + lane
                if col < width:
                    total = T.alloc_var("float32")
                    total = 0
                    if active[row] != 0:
                        for rank in T.unroll(top):
                            total += rounded(x[row, rank, col])
                    out[row, col] = rounded(total)
        return out

    return compute


def majorana_decode_experts(spec, schedule, *, provider="webgpu"):
    """Decode a native Majorana bank through its weight codec."""
    from akas.quantization.weights.majorana.kernel import decode

    return decode(spec, schedule, provider=provider)
