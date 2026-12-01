"""Portable dense vision primitives using row-major activations."""

from math import prod
from akas.kernels.kernel import Tensor, kernel, output


def broadcast_binary(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    dims = (1,) * (4 - len(p["shape"])) + tuple(p["shape"])
    a, b, c, d = dims
    sa, sb, sc, sd = (0,) * (4 - len(p["xs"])) + tuple(p["xs"])
    ta, tb, tc, td = (0,) * (4 - len(p["ys"])) + tuple(p["ys"])
    n, nx, ny = prod(dims), p["nx"], p["ny"]
    kind = p["operation"]
    threads = schedule.get("threads", 128)

    @kernel
    def compute(x: Tensor((nx,), "float32"), y: Tensor((ny,), "float32")) -> Tensor(
        (n,), "float32"
    ):
        out = output((n,), "float32")
        with T.Kernel(T.ceildiv(n, threads), threads=threads) as tile:
            i = tile * threads + T.get_thread_binding()
            if i < n:
                u, v, w, z = i // (b * c * d), i // (c * d) % b, i // d % c, i % d
                l = x[u * sa + v * sb + w * sc + z * sd]
                r = y[u * ta + v * tb + w * tc + z * td]
                if kind == "add":
                    out[i] = l + r
                elif kind == "multiply":
                    out[i] = l * r
                else:
                    out[i] = l - r
        return out

    return compute


def scaled_residual(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    n, a, b = p["n"], p["a"], p["b"]
    threads = schedule.get("threads", 128)

    @kernel
    def compute(
        x: Tensor((n,), "float32"),
        y: Tensor((n,), "float32"),
        first: Tensor((a,), "float32"),
        second: Tensor((b,), "float32"),
    ) -> Tensor((n,), "float32"):
        out = output((n,), "float32")
        with T.Kernel(T.ceildiv(n, threads), threads=threads) as tile:
            i = tile * threads + T.get_thread_binding()
            if i < n:
                out[i] = x[i] * first[i % a] + y[i] * second[i % b]
        return out

    return compute


def reindex(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    size, dims, strides, offset = (
        p["size"],
        tuple(p["shape"]),
        tuple(p["strides"]),
        p["offset"],
    )
    dims = (1,) * (4 - len(dims)) + dims
    strides = (0,) * (4 - len(strides)) + strides
    a, b, c, d = dims
    sa, sb, sc, sd = strides
    count = prod(dims)

    @kernel
    def compute(x: Tensor((size,), "float32")) -> Tensor((count,), "float32"):
        out = output((count,), "float32")
        with T.Kernel(T.ceildiv(count, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < count:
                j = (
                    offset
                    + i // (b * c * d) * sa
                    + i // (c * d) % b * sb
                    + i // d % c * sc
                    + i % d * sd
                )
                out[i] = x[j]
        return out

    return compute


def concat(spec, schedule):
    import tilelang.language as T

    r, a, b = (spec.parameters[k] for k in ("r", "a", "b"))

    @kernel
    def compute(x: Tensor((r, a), "float32"), y: Tensor((r, b), "float32")) -> Tensor(
        (r, a + b), "float32"
    ):
        out = output((r, a + b), "float32")
        with T.Kernel(T.ceildiv(r * (a + b), 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r * (a + b):
                row, col = i // (a + b), i % (a + b)
                if col < a:
                    out[row, col] = x[row, col]
                else:
                    out[row, col] = y[row, col - a]
        return out

    return compute


def unary(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    n, kind = p["n"], p["operation"]
    lo, hi = p.get("lo", -65504.0), p.get("hi", 65504.0)
    scale, offset = p.get("scale", 1.0), p.get("offset", 0.0)
    eps = p.get("eps", 1e-5)

    @kernel
    def compute(x: Tensor((n,), "float32")) -> Tensor((n,), "float32"):
        out = output((n,), "float32")
        with T.Kernel(T.ceildiv(n, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < n:
                v = x[i]
                if kind == "sigmoid":
                    out[i] = 1.0 / (1.0 + T.exp(-v))
                elif kind == "silu":
                    out[i] = v / (1.0 + T.exp(-v))
                elif kind == "relu":
                    out[i] = T.max(v, 0.0)
                elif kind == "clamp":
                    out[i] = T.max(lo, T.min(hi, v))
                elif kind == "logit":
                    z = T.max(0.0, T.min(1.0, v))
                    out[i] = T.log(T.max(z, eps) / T.max(1.0 - z, eps))
                else:
                    out[i] = v * scale + offset
        return out

    return compute


def resize(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    h, w, c, oh, ow = (p[k] for k in ("h", "w", "c", "oh", "ow"))
    nearest = p["nearest"]

    @kernel
    def compute(x: Tensor((h, w, c), "float32")) -> Tensor((oh, ow, c), "float32"):
        out = output((oh, ow, c), "float32")
        with T.Kernel(T.ceildiv(oh * ow * c, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < oh * ow * c:
                y, z, ch = i // (ow * c), i // c % ow, i % c
                if nearest:
                    out[y, z, ch] = x[y * h // oh, z * w // ow, ch]
                else:
                    sy = T.max(
                        0.0, T.min(h - 1.0, (T.cast(y, "float32") + 0.5) * h / oh - 0.5)
                    )
                    sx = T.max(
                        0.0, T.min(w - 1.0, (T.cast(z, "float32") + 0.5) * w / ow - 0.5)
                    )
                    y0, x0 = T.cast(T.floor(sy), "int32"), T.cast(T.floor(sx), "int32")
                    y1, x1 = T.min(y0 + 1, h - 1), T.min(x0 + 1, w - 1)
                    dy, dx = sy - y0, sx - x0
                    out[y, z, ch] = (1 - dy) * (
                        (1 - dx) * x[y0, x0, ch] + dx * x[y0, x1, ch]
                    ) + dy * ((1 - dx) * x[y1, x0, ch] + dx * x[y1, x1, ch])
        return out

    return compute


def depthwise(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    h, w, c, stride = (p[k] for k in ("h", "w", "c", "stride"))
    oh, ow = (h - 1) // stride + 1, (w - 1) // stride + 1

    @kernel
    def compute(
        x: Tensor((h, w, c), "float32"),
        weight: Tensor((c, 3, 3), "float32"),
        bias: Tensor((c,), "float32"),
    ) -> Tensor((oh, ow, c), "float32"):
        out = output((oh, ow, c), "float32")
        with T.Kernel(T.ceildiv(oh * ow * c, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < oh * ow * c:
                y, z, ch = i // (ow * c), i // c % ow, i % c
                total = T.alloc_local((1,), "float32")
                total[0] = bias[ch]
                for ky, kx in T.grid(3, 3):
                    sy, sx = y * stride + ky - 1, z * stride + kx - 1
                    if sy >= 0 and sy < h and sx >= 0 and sx < w:
                        total[0] += x[sy, sx, ch] * weight[ch, ky, kx]
                out[y, z, ch] = total[0]
        return out

    return compute


def rotary(spec, schedule):
    import tilelang.language as T

    r, h, d = (spec.parameters[k] for k in ("r", "h", "d"))

    @kernel
    def compute(
        x: Tensor((r, h, d), "float32"),
        sin: Tensor((r, d), "float32"),
        cos: Tensor((r, d), "float32"),
    ) -> Tensor((r, h, d), "float32"):
        out = output((r, h, d), "float32")
        with T.Kernel(T.ceildiv(r * h * d, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r * h * d:
                row, head, k = i // (h * d), i // d % h, i % d
                other = x[row, head, (k + d // 2) % d]
                out[row, head, k] = (
                    x[row, head, k] * cos[row, k]
                    + T.if_then_else(k < d // 2, -other, other) * sin[row, k]
                )
        return out

    return compute


def qkv_rotary(spec, schedule):
    """Split a joint QKV projection while rotating Q and K in one pass."""
    import tilelang.language as T

    r, h, d = (spec.parameters[k] for k in ("r", "h", "d"))
    width = h * d
    threads = schedule.get("threads", 128)
    shape = (r, width)

    @kernel
    def compute(
        x: Tensor((r, 3 * width), "float32"),
        sin: Tensor((r, d), "float32"),
        cos: Tensor((r, d), "float32"),
    ) -> tuple[
        Tensor(shape, "float32"), Tensor(shape, "float32"), Tensor(shape, "float32")
    ]:
        q = output(shape, "float32")
        k = output(shape, "float32")
        v = output(shape, "float32")
        with T.Kernel(T.ceildiv(r * width, threads), threads=threads) as tile:
            i = tile * threads + T.get_thread_binding()
            if i < r * width:
                row, col, channel = i // width, i % width, i % d
                other = col // d * d + (channel + d // 2) % d
                q_other, k_other = x[row, other], x[row, width + other]
                q[row, col] = (
                    x[row, col] * cos[row, channel]
                    + T.if_then_else(channel < d // 2, -q_other, q_other)
                    * sin[row, channel]
                )
                k[row, col] = (
                    x[row, width + col] * cos[row, channel]
                    + T.if_then_else(channel < d // 2, -k_other, k_other)
                    * sin[row, channel]
                )
                v[row, col] = x[row, 2 * width + col]
        return q, k, v

    return compute


def reduce(spec, schedule):
    import tilelang.language as T

    r, c = (spec.parameters[k] for k in ("r", "c"))
    mean = spec.parameters["mean"]

    @kernel
    def compute(x: Tensor((r, c), "float32")) -> Tensor((r,), "float32"):
        out = output((r,), "float32")
        with T.Kernel(T.ceildiv(r, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r:
                acc = T.alloc_local((1,), "float32")
                acc[0] = T.if_then_else(mean, 0.0, -3.402823e38)
                for j in T.serial(c):
                    if mean:
                        acc[0] += x[i, j]
                    else:
                        acc[0] = T.max(acc[0], x[i, j])
                out[i] = T.if_then_else(mean, acc[0] / c, acc[0])
        return out

    return compute


def gather(spec, schedule):
    import tilelang.language as T

    r, c, k = (spec.parameters[n] for n in ("r", "c", "k"))

    @kernel
    def compute(x: Tensor((r, c), "float32"), indices: Tensor((k,), "int32")) -> Tensor(
        (k, c), "float32"
    ):
        out = output((k, c), "float32")
        with T.Kernel(T.ceildiv(k * c, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < k * c:
                out[i // c, i % c] = x[indices[i // c], i % c]
        return out

    return compute


def topk(spec, schedule):
    import tilelang.language as T

    n, k = (spec.parameters[v] for v in ("n", "k"))
    threads = 128

    @kernel
    def compute(x: Tensor((n,), "float32")) -> Tensor((k,), "int32"):
        out = output((k,), "int32")
        with T.Kernel(1, threads=threads) as block:
            lane = T.get_thread_binding()
            scores = T.alloc_shared((threads,), "float32")
            ids = T.alloc_shared((threads,), "int32")
            previous = T.alloc_shared((1,), "float32")
            prev_id = T.alloc_shared((1,), "int32")
            if lane == 0:
                previous[0] = 3.402823e38
                prev_id[0] = -1
            T.sync_threads()
            for rank in T.serial(k):
                score = T.alloc_local((1,), "float32")
                pos = T.alloc_local((1,), "int32")
                score[0] = -3.402823e38
                pos[0] = n
                for j in T.serial(T.ceildiv(n, threads)):
                    i = j * threads + lane
                    if i < n:
                        v = x[i]
                        if (
                            v < previous[0] or (v == previous[0] and i > prev_id[0])
                        ) and (v > score[0] or (v == score[0] and i < pos[0])):
                            score[0] = v
                            pos[0] = i
                scores[lane] = score[0]
                ids[lane] = pos[0]
                T.sync_threads()
                for stage in T.unroll(7):
                    step = 64 >> stage
                    if lane < step:
                        if scores[lane + step] > scores[lane] or (
                            scores[lane + step] == scores[lane]
                            and ids[lane + step] < ids[lane]
                        ):
                            scores[lane] = scores[lane + step]
                            ids[lane] = ids[lane + step]
                    T.sync_threads()
                if lane == 0:
                    out[rank] = ids[0]
                    previous[0] = scores[0]
                    prev_id[0] = ids[0]
                T.sync_threads()
        return out

    return compute


def topstats(spec, schedule):
    import tilelang.language as T

    r, c = (spec.parameters[n] for n in ("r", "c"))
    softmax = spec.parameters["softmax"]

    @kernel
    def compute(x: Tensor((r, c), "float32")) -> Tensor((r, 5), "float32"):
        out = output((r, 5), "float32")
        with T.Kernel(T.ceildiv(r, 64), threads=64) as tile:
            row = tile * 64 + T.get_thread_binding()
            if row < r:
                top = T.alloc_local((4,), "float32")
                den = T.alloc_local((1,), "float32")
                for j in T.unroll(4):
                    top[j] = -3.402823e38
                for j in T.serial(c):
                    v = T.alloc_var("float32")
                    v = x[row, j]
                    for i in T.unroll(4):
                        keep = T.max(v, top[i])
                        v = T.min(v, top[i])
                        top[i] = keep
                den[0] = 1.0
                if softmax:
                    den[0] = 0.0
                    for j in T.serial(c):
                        den[0] += T.exp(x[row, j] - top[0])
                total = T.alloc_local((1,), "float32")
                total[0] = 0.0
                for j in T.unroll(4):
                    out[row, j] = T.if_then_else(
                        softmax, T.exp(top[j] - top[0]) / den[0], top[j]
                    )
                    total[0] += out[row, j]
                out[row, 4] = total[0] / 4
        return out

    return compute


def expectation(spec, schedule):
    import tilelang.language as T

    r, c = (spec.parameters[n] for n in ("r", "c"))

    @kernel
    def compute(x: Tensor((r, c), "float32"), bins: Tensor((c,), "float32")) -> Tensor(
        (r,), "float32"
    ):
        out = output((r,), "float32")
        with T.Kernel(T.ceildiv(r, 128), threads=128) as tile:
            row = tile * 128 + T.get_thread_binding()
            if row < r:
                maximum = T.alloc_local((1,), "float32")
                num = T.alloc_local((1,), "float32")
                den = T.alloc_local((1,), "float32")
                maximum[0] = -3.402823e38
                for j in T.serial(c):
                    maximum[0] = T.max(maximum[0], x[row, j])
                num[0] = 0.0
                den[0] = 0.0
                for j in T.serial(c):
                    v = T.exp(x[row, j] - maximum[0])
                    num[0] += v * bins[j]
                    den[0] += v
                out[row] = num[0] / den[0]
        return out

    return compute


def deformable(spec, schedule):
    import tilelang.language as T

    p = spec.parameters
    r, h, d, n, refs = (p[k] for k in ("r", "h", "d", "n", "refs"))
    sizes = tuple(p["sizes"])
    first, second, third = sizes
    sites = sum(v * v for v in sizes)
    p1, p2, p3 = p["points"]
    scale1, scale2, scale3 = 1 / p1, 1 / p2, 1 / p3

    @kernel
    def compute(
        memory: Tensor((sites, h, d), "float32"),
        offsets: Tensor((r, h, n, 2), "float32"),
        logits: Tensor((r, h, n), "float32"),
        reference: Tensor((r, refs), "float32"),
    ) -> Tensor((r, h, d), "float32"):
        out = output((r, h, d), "float32")
        with T.Kernel(T.ceildiv(r * h * d, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r * h * d:
                row, head, ch = i // (h * d), i // d % h, i % d
                acc = T.alloc_local((1,), "float32")
                den = T.alloc_local((1,), "float32")
                maximum = T.alloc_local((1,), "float32")
                maximum[0] = -3.402823e38
                for j in T.unroll(n):
                    maximum[0] = T.max(maximum[0], logits[row, head, j])
                acc[0] = 0.0
                den[0] = 0.0
                for j in T.unroll(n):
                    side = T.if_then_else(
                        j < p1, first, T.if_then_else(j < p1 + p2, second, third)
                    )
                    start = T.if_then_else(
                        j < p1,
                        0,
                        T.if_then_else(
                            j < p1 + p2, first * first, first * first + second * second
                        ),
                    )
                    sx = reference[row, 0]
                    sy = reference[row, 1]
                    if refs == 4:
                        scale = T.if_then_else(
                            j < p1, scale1, T.if_then_else(j < p1 + p2, scale2, scale3)
                        )
                        sx = (
                            sx
                            + offsets[row, head, j, 0] * scale * reference[row, 2] * 0.5
                        )
                        sy = (
                            sy
                            + offsets[row, head, j, 1] * scale * reference[row, 3] * 0.5
                        )
                    else:
                        sx = sx + offsets[row, head, j, 0] / side
                        sy = sy + offsets[row, head, j, 1] / side
                    sx = sx * side - 0.5
                    sy = sy * side - 0.5
                    x0, y0 = T.cast(T.floor(sx), "int32"), T.cast(T.floor(sy), "int32")
                    dx, dy = sx - x0, sy - y0
                    v = T.alloc_local((1,), "float32")
                    v[0] = 0.0
                    for yy, xx in T.grid(2, 2):
                        px, py = x0 + xx, y0 + yy
                        if px >= 0 and px < side and py >= 0 and py < side:
                            v[0] += (
                                memory[start + py * side + px, head, ch]
                                * T.if_then_else(xx == 0, 1 - dx, dx)
                                * T.if_then_else(yy == 0, 1 - dy, dy)
                            )
                    weight = T.exp(logits[row, head, j] - maximum[0])
                    acc[0] += v[0] * weight
                    den[0] += weight
                out[row, head, ch] = acc[0] / den[0]
        return out

    return compute


def deformable_scaled(spec, schedule):
    """Box-referenced deformable attention with checkpoint-provided point scales."""
    import tilelang.language as T

    p = spec.parameters
    r, h, d, n = (p[k] for k in ("r", "h", "d", "n"))
    first, second, third = p["sizes"]
    sites = first * first + second * second + third * third
    p1, p2, p3 = p["points"]
    if p["refs"] != 4 or p1 + p2 + p3 != n:
        raise ValueError(
            "scaled box attention requires four-coordinate references and all point scales"
        )
    threads = schedule.get("threads", 128)

    @kernel
    def compute(
        memory: Tensor((sites, h, d), "float32"),
        offsets: Tensor((r, h, n, 2), "float32"),
        logits: Tensor((r, h, n), "float32"),
        reference: Tensor((r, 4), "float32"),
        point_scale: Tensor((n,), "float32"),
    ) -> Tensor((r, h, d), "float32"):
        out = output((r, h, d), "float32")
        with T.Kernel(T.ceildiv(r * h * d, threads), threads=threads) as tile:
            i = tile * threads + T.get_thread_binding()
            if i < r * h * d:
                row, head, ch = i // (h * d), i // d % h, i % d
                acc = T.alloc_local((1,), "float32")
                den = T.alloc_local((1,), "float32")
                maximum = T.alloc_local((1,), "float32")
                maximum[0] = -3.402823e38
                for j in T.unroll(n):
                    maximum[0] = T.max(maximum[0], logits[row, head, j])
                acc[0] = 0.0
                den[0] = 0.0
                for j in T.unroll(n):
                    side = T.if_then_else(
                        j < p1, first, T.if_then_else(j < p1 + p2, second, third)
                    )
                    start = T.if_then_else(
                        j < p1,
                        0,
                        T.if_then_else(
                            j < p1 + p2, first * first, first * first + second * second
                        ),
                    )
                    x = (
                        reference[row, 0]
                        + offsets[row, head, j, 0]
                        * point_scale[j]
                        * reference[row, 2]
                        * 0.5
                    )
                    y = (
                        reference[row, 1]
                        + offsets[row, head, j, 1]
                        * point_scale[j]
                        * reference[row, 3]
                        * 0.5
                    )
                    sx, sy = x * side - 0.5, y * side - 0.5
                    x0, y0 = T.cast(T.floor(sx), "int32"), T.cast(T.floor(sy), "int32")
                    dx, dy = sx - x0, sy - y0
                    v = T.alloc_local((1,), "float32")
                    v[0] = 0.0
                    for yy, xx in T.grid(2, 2):
                        px, py = x0 + xx, y0 + yy
                        if px >= 0 and px < side and py >= 0 and py < side:
                            v[0] += (
                                memory[start + py * side + px, head, ch]
                                * T.if_then_else(xx == 0, 1 - dx, dx)
                                * T.if_then_else(yy == 0, 1 - dy, dy)
                            )
                    weight = T.exp(logits[row, head, j] - maximum[0])
                    acc[0] += v[0] * weight
                    den[0] += weight
                out[row, head, ch] = acc[0] / den[0]
        return out

    return compute


def expectation_reference(spec, schedule):
    """Compute a normalized softmax before the distribution dot product."""
    import tilelang.language as T

    r, c = (spec.parameters[n] for n in ("r", "c"))

    @kernel
    def compute(x: Tensor((r, c), "float32"), bins: Tensor((c,), "float32")) -> Tensor(
        (r,), "float32"
    ):
        out = output((r,), "float32")
        with T.Kernel(T.ceildiv(r, 128), threads=128) as tile:
            row = tile * 128 + T.get_thread_binding()
            if row < r:
                maximum = T.alloc_local((1,), "float32")
                den = T.alloc_local((1,), "float32")
                total = T.alloc_local((1,), "float32")
                maximum[0] = -3.402823e38
                for j in T.serial(c):
                    maximum[0] = T.max(maximum[0], x[row, j])
                den[0] = 0.0
                for j in T.serial(c):
                    den[0] += T.exp(x[row, j] - maximum[0])
                total[0] = 0.0
                for j in T.serial(c):
                    probability = T.exp(x[row, j] - maximum[0]) / den[0]
                    total[0] += probability * bins[j]
                out[row] = total[0]
        return out

    return compute


def deformable_reference(spec, schedule):
    """Preserve normalized-grid and softmax arithmetic order for box sampling."""
    import tilelang.language as T

    p = spec.parameters
    r, h, d, n = (p[k] for k in ("r", "h", "d", "n"))
    first, second, third = p["sizes"]
    sites = first * first + second * second + third * third
    p1, p2, p3 = p["points"]
    if p["refs"] != 4 or p1 + p2 + p3 != n:
        raise ValueError(
            "reference-order box attention requires four-coordinate references"
        )
    threads = schedule.get("threads", 128)

    @kernel
    def compute(
        memory: Tensor((sites, h, d), "float32"),
        offsets: Tensor((r, h, n, 2), "float32"),
        logits: Tensor((r, h, n), "float32"),
        reference: Tensor((r, 4), "float32"),
        point_scale: Tensor((n,), "float32"),
    ) -> Tensor((r, h, d), "float32"):
        out = output((r, h, d), "float32")
        with T.Kernel(T.ceildiv(r * h * d, threads), threads=threads) as tile:
            i = tile * threads + T.get_thread_binding()
            if i < r * h * d:
                row, head, ch = i // (h * d), i // d % h, i % d
                acc = T.alloc_local((1,), "float32")
                den = T.alloc_local((1,), "float32")
                maximum = T.alloc_local((1,), "float32")
                maximum[0] = -3.402823e38
                for j in T.unroll(n):
                    maximum[0] = T.max(maximum[0], logits[row, head, j])
                den[0] = 0.0
                for j in T.unroll(n):
                    den[0] += T.exp(logits[row, head, j] - maximum[0])
                acc[0] = 0.0
                for j in T.unroll(n):
                    side = T.if_then_else(
                        j < p1, first, T.if_then_else(j < p1 + p2, second, third)
                    )
                    start = T.if_then_else(
                        j < p1,
                        0,
                        T.if_then_else(
                            j < p1 + p2, first * first, first * first + second * second
                        ),
                    )
                    ox = (
                        offsets[row, head, j, 0]
                        * point_scale[j]
                        * reference[row, 2]
                        * 0.5
                    )
                    oy = (
                        offsets[row, head, j, 1]
                        * point_scale[j]
                        * reference[row, 3]
                        * 0.5
                    )
                    grid_x = (reference[row, 0] + ox) * 2 - 1
                    grid_y = (reference[row, 1] + oy) * 2 - 1
                    sx = ((grid_x + 1) * side - 1) * 0.5
                    sy = ((grid_y + 1) * side - 1) * 0.5
                    x0, y0 = T.cast(T.floor(sx), "int32"), T.cast(T.floor(sy), "int32")
                    v = T.alloc_local((1,), "float32")
                    v[0] = 0.0
                    for yy, xx in T.grid(2, 2):
                        px, py = x0 + xx, y0 + yy
                        if px >= 0 and px < side and py >= 0 and py < side:
                            wx = T.if_then_else(xx == 0, x0 + 1 - sx, sx - x0)
                            wy = T.if_then_else(yy == 0, y0 + 1 - sy, sy - y0)
                            v[0] += memory[start + py * side + px, head, ch] * (wx * wy)
                    probability = T.exp(logits[row, head, j] - maximum[0]) / den[0]
                    acc[0] += v[0] * probability
                out[row, head, ch] = acc[0]
        return out

    return compute


def sample(spec, schedule):
    import tilelang.language as T

    r, h, w, c = (spec.parameters[k] for k in ("r", "h", "w", "c"))

    @kernel
    def compute(
        x: Tensor((h, w, c), "float32"), coords: Tensor((r, 2), "float32")
    ) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(T.ceildiv(r * c, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r * c:
                row, ch = i // c, i % c
                sx, sy = coords[row, 0] * w - 0.5, coords[row, 1] * h - 0.5
                x0, y0 = T.cast(T.floor(sx), "int32"), T.cast(T.floor(sy), "int32")
                dx, dy = sx - x0, sy - y0
                total = T.alloc_local((1,), "float32")
                total[0] = 0.0
                for yy, xx in T.grid(2, 2):
                    px, py = x0 + xx, y0 + yy
                    if px >= 0 and px < w and py >= 0 and py < h:
                        total[0] += (
                            x[py, px, ch]
                            * T.if_then_else(xx == 0, 1 - dx, dx)
                            * T.if_then_else(yy == 0, 1 - dy, dy)
                        )
                out[row, ch] = total[0]
        return out

    return compute


def pose_position(spec, schedule):
    import tilelang.language as T

    r, d = (spec.parameters[k] for k in ("r", "d"))

    @kernel
    def compute(
        x: Tensor((r, 2), "float32"), frequencies: Tensor((d // 2,), "float32")
    ) -> Tensor((r, d), "float32"):
        out = output((r, d), "float32")
        with T.Kernel(T.ceildiv(r * d, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r * d:
                row, ch = i // d, i % d
                phase = (
                    x[row, 1 - ch // (d // 2)]
                    * 6.283185307179586
                    / frequencies[ch % (d // 2)]
                )
                out[row, ch] = T.if_then_else(ch % 2 == 0, T.sin(phase), T.cos(phase))
        return out

    return compute


def refine_boxes(spec, schedule):
    import tilelang.language as T

    r, scale = (spec.parameters[k] for k in ("r", "scale"))

    @kernel
    def compute(
        x: Tensor((r, 4), "float32"), delta: Tensor((r, 4), "float32")
    ) -> Tensor((r, 4), "float32"):
        out = output((r, 4), "float32")
        with T.Kernel(T.ceildiv(r, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < r:
                x1 = x[i, 0] - (0.5 * scale + delta[i, 0]) * x[i, 2] / scale
                y1 = x[i, 1] - (0.5 * scale + delta[i, 1]) * x[i, 3] / scale
                x2 = x[i, 0] + (0.5 * scale + delta[i, 2]) * x[i, 2] / scale
                y2 = x[i, 1] + (0.5 * scale + delta[i, 3]) * x[i, 3] / scale
                out[i, 0] = (x1 + x2) * 0.5
                out[i, 1] = (y1 + y2) * 0.5
                out[i, 2] = x2 - x1
                out[i, 3] = y2 - y1
        return out

    return compute
