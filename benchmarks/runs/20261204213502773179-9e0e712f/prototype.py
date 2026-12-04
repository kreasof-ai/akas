"""Offline projection and recurrent-state schedule development."""

from akas.kernels.kernel import Tensor, kernel, output


def streamed_bf16(spec, schedule):
    """Use contiguous, asynchronously staged panels for dense BF16 projections."""
    import tilelang.language as T

    rows, depth, columns = (spec.parameters[name] for name in ("r", "k", "o"))
    m, n, k = schedule.get("tile", (64, 64, 64))
    stages = schedule.get("stages", 3)
    threads = schedule.get("threads", 128)
    if depth % k:
        raise ValueError("projection depth must be tiled without a tail")

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((columns, depth), "bfloat16"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(T.ceildiv(columns, n), T.ceildiv(rows, m), threads=threads) as (
            column,
            row,
        ):
            T.use_swizzle(8)
            a = T.alloc_shared((m, k), "bfloat16")
            b = T.alloc_shared((n, k), "bfloat16")
            c = T.alloc_fragment((m, n), "float32")
            T.clear(c)
            for block in T.Pipelined(depth // k, num_stages=stages):
                T.copy(x[row * m : row * m + m, block * k : block * k + k], a)
                T.copy(w[column * n : column * n + n, block * k : block * k + k], b)
                T.gemm(a, b, c, transpose_B=True)
            T.copy(c, out[row * m : row * m + m, column * n : column * n + n])
        return out

    return compute


def skinny_bf16(spec, schedule):
    """Fill the grid even for a one-column, deep projection."""
    import tilelang.language as T

    rows, depth, columns = (spec.parameters[name] for name in ("r", "k", "o"))
    threads = schedule.get("threads", 128)
    vector = schedule.get("vector", 8)
    if depth % (threads * vector):
        raise ValueError("skinny projection requires complete thread vectors")

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((columns, depth), "bfloat16"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(columns, rows, threads=threads) as (column, row):
            thread = T.get_thread_binding()
            sums = T.alloc_local((vector,), "float32")
            a = T.alloc_local((vector,), "bfloat16")
            b = T.alloc_local((vector,), "bfloat16")
            for j in T.unroll(vector):
                sums[j] = 0
            for tile in T.serial(depth // (threads * vector)):
                offset = (tile * threads + thread) * vector
                for j in T.vectorized(vector):
                    a[j] = x[row, offset + j]
                    b[j] = w[column, offset + j]
                for j in T.unroll(vector):
                    sums[j] = T.ieee_fmaf(T.cast(a[j], "float32"), T.cast(b[j], "float32"), sums[j])
            shared = T.alloc_shared((threads // 32,), "float32")
            total = T.alloc_var("float32")
            total = 0
            for j in T.unroll(vector):
                total += sums[j]
            for shift in T.unroll(5):
                total += T.shfl_down(total, 16 >> shift)
            if thread % 32 == 0:
                shared[thread // 32] = total
            T.sync_threads()
            if thread == 0:
                total = 0
                for warp in T.unroll(threads // 32):
                    total += shared[warp]
                out[row, column] = total
        return out

    return compute
