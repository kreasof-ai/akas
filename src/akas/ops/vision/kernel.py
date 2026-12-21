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
                    if p.get("silu_reciprocal", False):
                        out[i] = v * (1.0 / (1.0 + T.exp(-v)))
                    else:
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


def topk_reference(spec, schedule):
    """PyTorch CPU top-k ordering, including its deterministic tie permutation."""
    import tilelang.language as T

    n, k = (spec.parameters[v] for v in ("n", "k"))

    @T.macro
    def swap(a, i, j, work):
        work[31] = a[i]
        a[i] = a[j]
        a[j] = work[31]

    @T.macro
    def med3(a, x, first, mid, last, work):
        if x[a[mid]] > x[a[first]]:
            swap(a, mid, first, work)
        if x[a[last]] > x[a[mid]]:
            swap(a, last, mid, work)
            if x[a[mid]] > x[a[first]]:
                swap(a, mid, first, work)

    @T.macro
    def insertion(a, x, first, last, work):
        if first != last:
            work[16] = first + 1
            while work[16] != last:
                work[17] = work[16]
                work[18] = a[work[16]]
                if x[work[18]] > x[a[first]]:
                    work[19] = work[16]
                    while work[19] > first:
                        a[work[19]] = a[work[19] - 1]
                        work[19] -= 1
                    a[first] = work[18]
                else:
                    work[20] = work[17] - 1
                    while x[work[18]] > x[a[work[20]]]:
                        a[work[17]] = a[work[20]]
                        work[17] = work[20]
                        work[20] -= 1
                    a[work[17]] = work[18]
                work[16] += 1

    @T.macro
    def guess_median(a, x, first, mid, last, work):
        work[21] = last - first
        if 40 < work[21]:
            work[22] = (work[21] + 1) >> 3
            work[23] = work[22] << 1
            med3(a, x, first, first + work[22], first + work[23], work)
            med3(a, x, mid - work[22], mid, mid + work[22], work)
            med3(a, x, last - work[23], last - work[22], last, work)
            med3(a, x, first + work[22], mid, last - work[22], work)
        else:
            med3(a, x, first, mid, last, work)

    @T.macro
    def partition_pivot(a, x, first, pfirst, last, work):
        work[0] = pfirst
        work[1] = pfirst + 1
        work[27] = 1
        while first < work[0] and work[27] == 1:
            if x[a[work[0] - 1]] > x[a[work[0]]]:
                work[27] = 0
            elif x[a[work[0]]] > x[a[work[0] - 1]]:
                work[27] = 0
            else:
                work[0] -= 1
        work[28] = 1
        while work[1] < last and work[28] == 1:
            if x[a[work[1]]] > x[a[work[0]]]:
                work[28] = 0
            elif x[a[work[0]]] > x[a[work[1]]]:
                work[28] = 0
            else:
                work[1] += 1
        work[2] = work[1]
        work[3] = work[0]
        work[24] = 1
        while work[24] == 1:
            while work[2] < last:
                if x[a[work[0]]] > x[a[work[2]]]:
                    work[2] += 1
                    continue
                elif x[a[work[2]]] > x[a[work[0]]]:
                    break
                elif work[1] != work[2]:
                    swap(a, work[1], work[2], work)
                    work[1] += 1
                else:
                    work[1] += 1
                work[2] += 1
            while first < work[3]:
                work[4] = work[3] - 1
                if x[a[work[4]]] > x[a[work[0]]]:
                    work[3] -= 1
                    continue
                elif x[a[work[0]]] > x[a[work[4]]]:
                    break
                else:
                    work[0] -= 1
                    if work[0] != work[4]:
                        swap(a, work[0], work[4], work)
                work[3] -= 1
            if work[3] == first and work[2] == last:
                break
            elif work[3] == first:
                if work[1] != work[2]:
                    swap(a, work[0], work[1], work)
                work[1] += 1
                swap(a, work[0], work[2], work)
                work[0] += 1
                work[2] += 1
            elif work[2] == last:
                work[3] -= 1
                work[0] -= 1
                if work[3] != work[0]:
                    swap(a, work[3], work[0], work)
                work[1] -= 1
                swap(a, work[0], work[1], work)
            else:
                work[3] -= 1
                swap(a, work[2], work[3], work)
                work[2] += 1

    @T.macro
    def nth_element(a, x, nth, count, work):
        work[6] = 0
        work[7] = count
        work[8] = count
        work[25] = 1
        while work[25] == 1:
            work[9] = work[7] - work[6]
            if work[9] <= 32:
                insertion(a, x, work[6], work[7], work)
                break
            guess_median(
                a,
                x,
                work[6],
                work[6] + (work[9] >> 1),
                work[7] - 1,
                work,
            )
            partition_pivot(
                a,
                x,
                work[6],
                work[6] + (work[9] >> 1),
                work[7],
                work,
            )
            work[10] = work[0]
            work[11] = work[1]
            if work[11] <= nth:
                work[6] = work[11]
            elif work[10] <= nth:
                break
            else:
                work[7] = work[10]
            work[8] = (work[8] >> 1) + (work[8] >> 2)

    @T.macro
    def sort_range(a, x, first, last, ideal, work, stack):
        work[12] = 1
        stack[0] = first
        stack[1] = last
        stack[2] = ideal
        while work[12] > 0:
            work[12] -= 1
            work[13] = stack[work[12] * 3]
            work[14] = stack[work[12] * 3 + 1]
            work[15] = stack[work[12] * 3 + 2]
            work[26] = 1
            while work[26] == 1:
                if work[14] - work[13] <= 32:
                    insertion(a, x, work[13], work[14], work)
                    break
                if work[15] <= 0:
                    insertion(a, x, work[13], work[14], work)
                    break
                guess_median(
                    a,
                    x,
                    work[13],
                    work[13] + ((work[14] - work[13]) >> 1),
                    work[14] - 1,
                    work,
                )
                partition_pivot(
                    a,
                    x,
                    work[13],
                    work[13] + ((work[14] - work[13]) >> 1),
                    work[14],
                    work,
                )
                work[10] = work[0]
                work[11] = work[1]
                work[15] = (work[15] >> 1) + (work[15] >> 2)
                if work[10] - work[13] < work[14] - work[11]:
                    stack[work[12] * 3] = work[11]
                    stack[work[12] * 3 + 1] = work[14]
                    stack[work[12] * 3 + 2] = work[15]
                    work[12] += 1
                    work[14] = work[10]
                else:
                    stack[work[12] * 3] = work[13]
                    stack[work[12] * 3 + 1] = work[10]
                    stack[work[12] * 3 + 2] = work[15]
                    work[12] += 1
                    work[13] = work[11]

    @kernel
    def compute(
        x: Tensor((n,), "float32"),
    ) -> tuple[
        Tensor((k,), "int32"),
        Tensor((n,), "int32"),
        Tensor((32,), "int32"),
        Tensor((384,), "int32"),
    ]:
        out = output((k,), "int32")
        ids = output((n,), "int32")
        work = output((32,), "int32")
        stack = output((384,), "int32")
        with T.Kernel(1, threads=128):
            lane = T.get_thread_binding()
            if lane == 0:
                for i in T.serial(n):
                    ids[i] = i
                nth_element(ids, x, k - 1, n, work)
                sort_range(ids, x, 0, k - 1, k - 1, work, stack)
                for i in T.serial(k):
                    out[i] = ids[i]
        return out, ids, work, stack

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


def attention(spec, schedule):
    """Batched non-causal vision attention with internal head-channel padding."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    patches, rows, heads, d = (p[k] for k in ("r", "rows", "heads", "d"))
    bm, bk, threads = (
        p.get("block_m", 128),
        p.get("block_k", 32),
        p.get("threads", 128),
    )
    padded = p.get("padded_depth", 96)
    scale = d**-0.5

    @kernel
    def compute(
        q: Tensor((rows * patches * heads * d,), "bfloat16"),
        k: Tensor((rows * patches * heads * d,), "bfloat16"),
        v: Tensor((rows * patches * heads * d,), "bfloat16"),
    ) -> Tensor((rows * patches * heads * d,), "bfloat16"):
        out = output((rows * patches * heads * d,), "bfloat16")
        with T.Kernel(T.ceildiv(patches, bm), rows * heads, threads=threads) as (
            query_tile,
            flat,
        ):
            batch, head = flat // heads, flat % heads
            query = T.alloc_shared((bm, padded), "bfloat16")
            keys = T.alloc_shared((bk, padded), "bfloat16")
            values = T.alloc_shared((bk, padded), "bfloat16")
            probabilities = T.alloc_shared((bm, bk), "bfloat16")
            scores = T.alloc_fragment((bm, bk), "float32")
            result = T.alloc_fragment((bm, padded), "float32")
            maximum = T.alloc_fragment((bm,), "float32")
            total = T.alloc_fragment((bm,), "float32")
            tile_max = T.alloc_fragment((bm,), "float32")
            tile_sum = T.alloc_fragment((bm,), "float32")
            T.fill(maximum, -1e30)
            T.clear(total)
            T.clear(result)
            for i, j in T.Parallel(bm, padded):
                row = query_tile * bm + i
                query[i, j] = T.if_then_else(
                    (row < patches) & (j < d),
                    T.cast(
                        q[(batch * patches + row) * heads * d + head * d + j],
                        "bfloat16",
                    ),
                    0,
                )
            T.sync_threads()
            for tile in T.serial(T.ceildiv(patches, bk)):
                key_start = tile * bk
                for i, j in T.Parallel(bk, padded):
                    row = key_start + i
                    keys[i, j] = T.if_then_else(
                        (row < patches) & (j < d),
                        T.cast(
                            k[(batch * patches + row) * heads * d + head * d + j],
                            "bfloat16",
                        ),
                        0,
                    )
                    values[i, j] = T.if_then_else(
                        (row < patches) & (j < d),
                        T.cast(
                            v[(batch * patches + row) * heads * d + head * d + j],
                            "bfloat16",
                        ),
                        0,
                    )
                T.sync_threads()
                T.gemm(query, keys, scores, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(bm, bk):
                    query_row, key_row = query_tile * bm + i, key_start + j
                    scores[i, j] = T.if_then_else(
                        (query_row < patches) & (key_row < patches),
                        scores[i, j] * scale,
                        -1e30,
                    )
                T.copy(maximum, tile_max)
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(bm):
                    tile_max[i] = T.exp2(
                        (tile_max[i] - maximum[i]) * 1.4426950408889634
                    )
                    total[i] = total[i] * tile_max[i]
                for i, j in T.Parallel(bm, bk):
                    scores[i, j] = T.exp2(
                        (scores[i, j] - maximum[i]) * 1.4426950408889634
                    )
                    probabilities[i, j] = T.cast(scores[i, j], "bfloat16")
                T.reduce_sum(scores, tile_sum, dim=1)
                for i in T.Parallel(bm):
                    total[i] = total[i] + tile_sum[i]
                for i, j in T.Parallel(bm, padded):
                    result[i, j] = result[i, j] * tile_max[i]
                T.gemm(probabilities, values, result)
                T.sync_threads()
            for i, j in T.Parallel(bm, d):
                row = query_tile * bm + i
                if row < patches:
                    out[(batch * patches + row) * heads * d + head * d + j] = (
                        result[i, j] / total[i]
                    )
        return out

    return compute


def qkv_rotary_bias(spec, schedule):
    """Split a fused QKV projection, add bias and apply axial vision RoPE."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, heads, d = (p[k] for k in ("r", "heads", "d"))
    width = heads * d
    pairs = d // 2

    @kernel
    def compute(
        x: Tensor((r, 3 * width), "float32"),
        bias: Tensor((3 * width,), "float32"),
        cosine: Tensor((r, pairs), "float32"),
        sine: Tensor((r, pairs), "float32"),
    ) -> tuple[
        Tensor((r * width,), "bfloat16"),
        Tensor((r * width,), "bfloat16"),
        Tensor((r * width,), "bfloat16"),
    ]:
        q = output((r * width,), "bfloat16")
        k = output((r * width,), "bfloat16")
        v = output((r * width,), "bfloat16")
        with T.Kernel(r, heads, threads=64) as (row, head):
            for j in T.Parallel(d):
                qv = x[row, head * d + j] + bias[head * d + j]
                kv = x[row, width + head * d + j] + bias[width + head * d + j]
                vv = x[row, 2 * width + head * d + j] + bias[2 * width + head * d + j]
                if j < pairs:
                    q_right = x[row, head * d + j + pairs] + bias[head * d + j + pairs]
                    k_right = (
                        x[row, width + head * d + j + pairs]
                        + bias[width + head * d + j + pairs]
                    )
                    c, s = cosine[row, j], sine[row, j]
                    q[row * width + head * d + j] = qv * c - q_right * s
                    k[row * width + head * d + j] = kv * c - k_right * s
                else:
                    q_left = x[row, head * d + j - pairs] + bias[head * d + j - pairs]
                    k_left = (
                        x[row, width + head * d + j - pairs]
                        + bias[width + head * d + j - pairs]
                    )
                    c, s = cosine[row, j - pairs], sine[row, j - pairs]
                    q[row * width + head * d + j] = q_left * s + qv * c
                    k[row * width + head * d + j] = k_left * s + kv * c
                v[row * width + head * d + j] = vv
        return q, k, v

    return compute


def bias_gelu_bf16(spec, schedule):
    """Fused bias and GELU followed by one BF16 rounding."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c = (p[k] for k in ("r", "c"))
    approximate = p.get("approximate", "tanh")

    @kernel
    def compute(x: Tensor((r, c), "float32"), bias: Tensor((c,), "float32")) -> Tensor(
        (r, c), "bfloat16"
    ):
        out = output((r, c), "bfloat16")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < c:
                    value = x[row, col] + bias[col]
                    if approximate == "tanh":
                        value = (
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
                    else:
                        value = 0.5 * value * (1 + T.erf(value * 0.7071067811865476))
                    out[row, col] = value
        return out

    return compute


def bias_add(spec, schedule):
    """Add a column bias and a float32 residual in one pass."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c = (p[k] for k in ("r", "c"))

    @kernel
    def compute(
        x: Tensor((r, c), "float32"),
        bias: Tensor((c,), "float32"),
        residual: Tensor((r, c), "float32"),
    ) -> Tensor((r, c), "float32"):
        out = output((r, c), "float32")
        with T.Kernel(r, T.ceildiv(c, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                col = tile * 256 + lane
                if col < c:
                    out[row, col] = x[row, col] + bias[col] + residual[row, col]
        return out

    return compute
