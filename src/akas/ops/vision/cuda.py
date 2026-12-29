"""CUDA specializations for aligned vision transformer panels."""

from akas.kernels.kernel import Tensor, kernel, output
from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple(c for c in _CHOICES if c.provider == "cuda")


def rgb_patches(spec, schedule):
    """Pack RGB8 directly into Qwen's 2×2 merge order, duplicating a still frame."""
    import tilelang.language as T

    side, rows = spec.parameters["side"], spec.parameters["rows"]
    if side < 32 or side % 32 or rows < 1:
        raise ValueError("expected complete 32-pixel image tiles")
    grid = side // 32
    count = rows * grid * grid * 4
    threads = schedule.get("threads", 128)

    @kernel
    def compute(rgb: Tensor((rows, side, side, 3), "uint8")) -> Tensor(
        (count, 1536), "bfloat16"
    ):
        out = output((count, 1536), "bfloat16")
        with T.Kernel(count * 3 * 256 // threads, threads=threads) as block:
            i = block * threads + T.get_thread_binding()
            patch = i // 768
            channel = i // 256 % 3
            px = i % 256
            y = patch // (4 * grid) % grid * 32 + patch // 2 % 2 * 16 + px // 16
            x = patch // 4 % grid * 32 + patch % 2 * 16 + px % 16
            value = T.cast(rgb[patch // (4 * grid * grid), y, x, channel], "float32")
            normalized = T.cast(value / 127.5 - 1.0, "bfloat16")
            out[patch, channel * 512 + px] = normalized
            out[patch, channel * 512 + 256 + px] = normalized
        return out

    return compute


def projected_bias(spec, schedule):
    """Consume the accumulator before a wide FP32 projection reaches DRAM."""
    import tilelang.language as T

    r, k, o = (spec.parameters[key] for key in ("r", "k", "o"))
    m, n, depth, stages = schedule.get("tile", (128, 128, 32, 3))
    if r % m or o % n or k % depth:
        raise ValueError("Expected whole vision projection tiles")

    @kernel
    def add(
        x: Tensor((r, k), "bfloat16"),
        w: Tensor((o, k), "bfloat16"),
        bias: Tensor((o,), "float32"),
        residual: Tensor((r, o), "float32"),
    ) -> Tensor((r, o), "float32"):
        out = output((r, o), "float32")
        with T.Kernel(o // n, r // m, threads=128) as (bx, by):
            T.use_swizzle(8)
            lhs = T.alloc_shared((m, depth), "bfloat16")
            rhs = T.alloc_shared((n, depth), "bfloat16")
            accum = T.alloc_fragment((m, n), "float32")
            T.clear(accum)
            for block in T.Pipelined(k // depth, num_stages=stages):
                T.copy(
                    x[by * m : by * m + m, block * depth : block * depth + depth], lhs
                )
                T.copy(
                    w[bx * n : bx * n + n, block * depth : block * depth + depth], rhs
                )
                T.gemm(lhs, rhs, accum, transpose_B=True)
            for i, j in T.Parallel(m, n):
                row, col = by * m + i, bx * n + j
                v = accum[i, j] + bias[col]
                out[row, col] = v + residual[row, col]
        return out

    return add


def aligned_attention(spec, schedule):
    """Dense, unmasked vision attention with register-resident probabilities."""
    import tilelang.language as T

    patches, rows, heads, d = (spec.parameters[k] for k in ("r", "rows", "heads", "d"))
    m, n, stages = schedule.get("tile", (128, 64, 2))
    if patches % m or patches % n or d != 64:
        raise ValueError("Expected whole attention tiles with 64 channels")
    size = rows * patches * heads * d
    policy = T.GemmWarpPolicy.FullRow
    scale = d**-0.5 * 1.4426950408889634

    @kernel
    def compute(
        q: Tensor((size,), "bfloat16"),
        k: Tensor((size,), "bfloat16"),
        v: Tensor((size,), "bfloat16"),
    ) -> Tensor((size,), "bfloat16"):
        out = output((size,), "bfloat16")
        with T.Kernel(patches // m, heads, rows, threads=128) as (block, head, batch):
            start = (batch * patches * heads + head) * d
            query = T.alloc_shared((m, d), "bfloat16")
            key = T.alloc_shared((n, d), "bfloat16")
            value = T.alloc_shared((n, d), "bfloat16")
            prob = T.alloc_fragment((m, n), "bfloat16")
            scores = T.alloc_fragment((m, n), "float32")
            result = T.alloc_fragment((m, d), "float32")
            maximum = T.alloc_fragment((m,), "float32")
            factor = T.alloc_fragment((m,), "float32")
            denom = T.alloc_fragment((m,), "float32")
            sums = T.alloc_fragment((m,), "float32")
            for i, j in T.Parallel(m, d):
                query[i, j] = q[start + (block * m + i) * heads * d + j]
            T.clear(result)
            T.clear(denom)
            T.fill(maximum, -1e30)
            for tile in T.Pipelined(patches // n, num_stages=stages):
                for i, j in T.Parallel(n, d):
                    offset = start + (tile * n + i) * heads * d + j
                    key[i, j] = k[offset]
                    value[i, j] = v[offset]
                T.gemm(
                    query,
                    key,
                    scores,
                    transpose_B=True,
                    clear_accum=True,
                    policy=policy,
                )
                T.copy(maximum, factor)
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(m):
                    factor[i] = T.exp2((factor[i] - maximum[i]) * scale)
                for i, j in T.Parallel(m, n):
                    scores[i, j] = T.exp2((scores[i, j] - maximum[i]) * scale)
                T.reduce_sum(scores, sums, dim=1)
                T.copy(scores, prob)
                for i in T.Parallel(m):
                    denom[i] = denom[i] * factor[i] + sums[i]
                for i, j in T.Parallel(m, d):
                    result[i, j] *= factor[i]
                T.gemm(prob, value, result, policy=policy)
            for i, j in T.Parallel(m, d):
                out[start + (block * m + i) * heads * d + j] = result[i, j] / denom[i]
        return out

    return compute
