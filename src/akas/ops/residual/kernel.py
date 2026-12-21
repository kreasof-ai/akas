"""Shared TileLang computations for residual."""

from collections.abc import Mapping
from akas.kernels.spec import KernelSpec
from akas.kernels.kernel import Tensor, kernel, output


def add(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    c = p.get("c")
    r = p.get("r", 1)
    n = r * c
    input_dtype = p.get("input_dtype", "float32")
    other_dtype = p.get("other_dtype", input_dtype)
    output_dtype = p.get("output_dtype", input_dtype)
    if any(
        dtype not in ("float32", "float16", "bfloat16")
        for dtype in (input_dtype, other_dtype, output_dtype)
    ):
        raise ValueError("residual addition requires floating storage")

    @kernel
    def compute(x: Tensor((n,), input_dtype), y: Tensor((n,), other_dtype)) -> Tensor(
        (n,), output_dtype
    ):
        out = output((n,), output_dtype)
        with T.Kernel(T.ceildiv(n, 256), threads=256) as block:
            for lane in T.Parallel(256):
                i = block * 256 + lane
                if i < n:
                    out[i] = T.cast(x[i], "float32") + T.cast(y[i], "float32")
        return out

    return compute


def attention_residual(spec, schedule):
    """Append one source and attend over the valid prefix of a residual bank."""
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    p = {**spec.parameters, **schedule}
    rows, width, capacity, index, epsilon = (
        p[key] for key in ("r", "c", "capacity", "index", "eps")
    )
    threads = 128
    reduce = tree_reduce(threads)

    @kernel
    def compute(
        bank: Tensor((capacity, rows, width), "float32"),
        source: Tensor((rows, width), "float32"),
        query: Tensor((width,), "float32"),
    ) -> tuple[
        Tensor((capacity, rows, width), "float32"), Tensor((rows, width), "float32")
    ]:
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            scores = T.alloc_shared((index + 1,), "float32")
            norm = T.alloc_shared((threads,), "float32")
            score = T.alloc_shared((threads,), "float32")
            peak = T.alloc_shared((1,), "float32")
            denominator = T.alloc_shared((1,), "float32")
            for stripe in T.serial(T.ceildiv(width, threads)):
                column = stripe * threads + lane
                if column < width:
                    bank[index, row, column] = source[row, column]
            T.sync_threads()
            for i in T.serial(index + 1):
                sum_sq = T.alloc_var("float32")
                dot = T.alloc_var("float32")
                sum_sq = 0
                dot = 0
                for stripe in T.serial(T.ceildiv(width, threads)):
                    column = stripe * threads + lane
                    if column < width:
                        entry = bank[i, row, column]
                        sum_sq += entry * entry
                        dot += entry * query[column]
                norm[lane] = sum_sq
                score[lane] = dot
                T.sync_threads()
                reduce(norm, lane)
                reduce(score, lane)
                if lane == 0:
                    scores[i] = score[0] * T.rsqrt(norm[0] / width + epsilon)
                T.sync_threads()
            if lane == 0:
                peak[0] = scores[0]
                for i in T.serial(1, index + 1):
                    peak[0] = T.max(peak[0], scores[i])
                denominator[0] = 0
                for i in T.serial(index + 1):
                    scores[i] = T.exp(scores[i] - peak[0])
                    denominator[0] += scores[i]
            T.sync_threads()
            for stripe in T.serial(T.ceildiv(width, threads)):
                column = stripe * threads + lane
                if column < width:
                    total = T.alloc_var("float32")
                    total = 0
                    for i in T.serial(index + 1):
                        total += bank[i, row, column] * (scores[i] / denominator[0])
                    out[row, column] = total
        return bank, out

    return compute


def scaled_residual(spec, schedule):
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, width = p["r"], p["c"]

    @kernel
    def compute(
        residual: Tensor((rows, width), "float32"),
        mixed: Tensor((rows, width), "float32"),
        scale: Tensor((width,), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 128), threads=128) as (row, tile):
            for lane in T.Parallel(128):
                column = tile * 128 + lane
                if column < width:
                    out[row, column] = (
                        residual[row, column] + mixed[row, column] * scale[column]
                    )
        return out

    return compute


def normalized_block_mix(spec, schedule):
    """Learned-query softmax over a token's RMS-normalized residual blocks."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, width, blocks = (p[name] for name in ("r", "c", "blocks"))
    queries, index = p["queries"], p["index"]
    eps = p["eps"]
    tile = 1 << (width - 1).bit_length()

    @kernel
    def compute(
        x: Tensor((rows, blocks, width), "float32"),
        query: Tensor((queries, width), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=128) as row:
            values = T.alloc_fragment((blocks, tile), "float32")
            products = T.alloc_fragment((blocks, tile), "float32")
            norms = T.alloc_fragment((blocks,), "float32")
            scores = T.alloc_fragment((blocks,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_fragment((1,), "float32")
            mixed = T.alloc_fragment((tile,), "float32")
            for b, c in T.Parallel(blocks, tile):
                values[b, c] = T.if_then_else(c < width, x[row, b, c], 0.0)
                products[b, c] = values[b, c] * values[b, c]
            T.reduce_sum(products, norms, dim=1)
            for b, c in T.Parallel(blocks, tile):
                values[b, c] *= T.rsqrt(norms[b] / width + eps)
                products[b, c] = T.if_then_else(
                    c < width, values[b, c] * query[index, c], 0.0
                )
            T.reduce_sum(products, scores, dim=1)
            for b in T.Parallel(blocks):
                scores[b] *= width**-0.5
            T.reduce_max(scores, maximum, dim=0)
            for b in T.Parallel(blocks):
                scores[b] = T.exp(scores[b] - maximum[0])
            T.reduce_sum(scores, denominator, dim=0)
            for b, c in T.Parallel(blocks, tile):
                products[b, c] = values[b, c] * scores[b]
            T.reduce_sum(products, mixed, dim=0)
            for c in T.Parallel(tile):
                if c < width:
                    out[row, c] = mixed[c] / denominator[0]
        return out

    return compute


def block_mix_rms(spec, schedule):
    """Fuse normalized_block_mix -> rms into one decode kernel.

    Applies the learned-query softmax over the RMS-normalized residual bank
    blocks (exactly as ``normalized_block_mix``), then RMS-normalizes the mix
    against ``weight`` (exactly as ``rms``). Reads the bank as-is; the per-block
    normalization, softmax, and outer reduction preserve the reference rounding.
    """
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, width, blocks = (p[name] for name in ("r", "c", "blocks"))
    queries, index = p["queries"], p["index"]
    eps = p["eps"]
    tile = 1 << (width - 1).bit_length()
    weight_dtype = p.get("weight_dtype", "bfloat16")
    output_dtype = p.get("output_dtype", "bfloat16")

    @kernel
    def compute(
        bank: Tensor((rows, blocks, width), "float32"),
        query: Tensor((queries, width), "float32"),
        weight: Tensor((width,), weight_dtype),
    ) -> Tensor((rows, width), output_dtype):
        out = output((rows, width), output_dtype)
        with T.Kernel(rows, threads=128) as row:
            values = T.alloc_fragment((blocks, tile), "float32")
            products = T.alloc_fragment((blocks, tile), "float32")
            norms = T.alloc_fragment((blocks,), "float32")
            scores = T.alloc_fragment((blocks,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_fragment((1,), "float32")
            mixed = T.alloc_fragment((tile,), "float32")
            squares = T.alloc_fragment((tile,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for b, c in T.Parallel(blocks, tile):
                values[b, c] = T.if_then_else(c < width, bank[row, b, c], 0.0)
                products[b, c] = values[b, c] * values[b, c]
            T.reduce_sum(products, norms, dim=1)
            for b, c in T.Parallel(blocks, tile):
                values[b, c] *= T.rsqrt(norms[b] / width + eps)
                products[b, c] = T.if_then_else(
                    c < width, values[b, c] * query[index, c], 0.0
                )
            T.reduce_sum(products, scores, dim=1)
            for b in T.Parallel(blocks):
                scores[b] *= width**-0.5
            T.reduce_max(scores, maximum, dim=0)
            for b in T.Parallel(blocks):
                scores[b] = T.exp(scores[b] - maximum[0])
            T.reduce_sum(scores, denominator, dim=0)
            for b, c in T.Parallel(blocks, tile):
                products[b, c] = values[b, c] * scores[b]
            T.reduce_sum(products, mixed, dim=0)
            # Outer RMS over the mixed row.
            for c in T.Parallel(tile):
                mixed[c] = T.if_then_else(c < width, mixed[c] / denominator[0], 0.0)
                squares[c] = mixed[c] * mixed[c]
            T.reduce_sum(squares, total, dim=0)
            for c in T.Parallel(tile):
                if c < width:
                    out[row, c] = (
                        mixed[c]
                        * T.rsqrt(total[0] / width + eps)
                        * T.cast(weight[c], "float32")
                    )
        return out

    return compute


def gated_state(spec, schedule):
    """Update a recurrent state with a learned gate and candidate."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, width = (p[n] for n in ("r", "c"))

    @kernel
    def compute(
        state: Tensor((rows, width), "float32"),
        gate: Tensor((rows, width), "float32"),
        candidate: Tensor((rows, width), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 128), threads=128) as (row, tile):
            for lane in T.Parallel(128):
                column = tile * 128 + lane
                if column < width:
                    out[row, column] = candidate[row, column] + gate[row, column] * (
                        state[row, column] - candidate[row, column]
                    )
        return out

    return compute


def weighted_block_mix(spec, schedule):
    """Combine residual blocks with one scalar coefficient per block."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, blocks, width = (p[n] for n in ("r", "blocks", "c"))

    @kernel
    def compute(
        x: Tensor((rows, blocks, width), "float32"),
        weights: Tensor((blocks,), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 128), threads=128) as (row, tile):
            for lane in T.Parallel(128):
                column = tile * 128 + lane
                if column < width:
                    total = T.alloc_var("float32")
                    total = 0
                    for block in T.serial(blocks):
                        total += x[row, block, column] * weights[block]
                    out[row, column] = total
        return out

    return compute


def message_blend(spec, schedule):
    """Apply separate bounded forget and gain gates to two residual streams."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    shape = (p["r"], p["c"])

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
        message: Tensor(shape, "float32"),
        forget: Tensor(shape, "float32"),
        gain: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(shape[0], T.ceildiv(shape[1], 128), threads=128) as (r, block):
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < shape[1]:
                    out[r, c] = (1 - T.tanh(forget[r, c])) * x[r, c] + T.tanh(
                        gain[r, c]
                    ) * message[r, c]
        return out

    return compute


# Shared SIMT implementations. Both WebGPU and HIP register these
# portable kernels from this module.


def simt_normalized_block_mix(spec, schedule):
    """Learned-query block mix without wide two-dimensional fragment tiles."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, width, blocks = (p[name] for name in ("r", "c", "blocks"))
    queries, index = (p["queries"], p["index"])
    eps = p["eps"]

    @kernel
    def compute(
        x: Tensor((rows, blocks, width), "float32"),
        query: Tensor((queries, width), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=256) as row:
            products = T.alloc_fragment((width,), "float32")
            norms = T.alloc_fragment((blocks,), "float32")
            scores = T.alloc_fragment((blocks,), "float32")
            scalar = T.alloc_fragment((1,), "float32")
            for b in T.serial(blocks):
                for c in T.Parallel(width):
                    products[c] = x[row, b, c] * x[row, b, c]
                T.reduce_sum(products, scalar, dim=0)
                norms[b] = T.rsqrt(scalar[0] / width + eps)
            for b in T.serial(blocks):
                for c in T.Parallel(width):
                    products[c] = x[row, b, c] * norms[b] * query[index, c]
                T.reduce_sum(products, scalar, dim=0)
                scores[b] = scalar[0] * width ** (-0.5)
            maximum = T.alloc_fragment((1,), "float32")
            T.reduce_max(scores, maximum, dim=0)
            for b in T.Parallel(blocks):
                scores[b] = T.exp(scores[b] - maximum[0])
            denominator = T.alloc_fragment((1,), "float32")
            T.reduce_sum(scores, denominator, dim=0)
            for c in T.Parallel(width):
                total = T.alloc_var("float32")
                total = 0
                for b in T.serial(blocks):
                    total += x[row, b, c] * norms[b] * scores[b]
                out[row, c] = total / denominator[0]
        return out

    return compute
