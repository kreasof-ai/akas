"""HIP specializations and shared bindings.

The HIP provider registers portable implementations from kernel.py. Provider-
specific specializations remain in this module.
"""

from . import kernel as _kernel
from .definition import IMPLEMENTATIONS as _CHOICES

_SHARED_KERNELS = {}


def __getattr__(name):
    if name.startswith("_kernel_"):
        return getattr(_kernel, name.removeprefix("_kernel_"))
    if name in _SHARED_KERNELS:
        return getattr(_kernel, _SHARED_KERNELS[name])
    try:
        return getattr(_kernel, name)
    except AttributeError:
        pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _kernel_resize(spec, schedule):
    """Match ATen's non-separable bilinear resize arithmetic."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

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
                    scale_y = T.float32(h / oh)
                    scale_x = T.float32(w / ow)
                    sy = T.call_extern(
                        "float32",
                        "__fmul_rn",
                        T.cast(y, "float32") + T.float32(0.5),
                        scale_y,
                    )
                    sy = T.call_extern("float32", "__fsub_rn", sy, T.float32(0.5))
                    sx = T.call_extern(
                        "float32",
                        "__fmul_rn",
                        T.cast(z, "float32") + T.float32(0.5),
                        scale_x,
                    )
                    sx = T.call_extern("float32", "__fsub_rn", sx, T.float32(0.5))
                    sy = T.max(sy, T.float32(0.0))
                    sx = T.max(sx, T.float32(0.0))
                    y0 = T.min(T.cast(T.floor(sy), "int32"), h - 1)
                    x0 = T.min(T.cast(T.floor(sx), "int32"), w - 1)
                    y1 = T.if_then_else(y0 < h - 1, y0 + 1, y0)
                    x1 = T.if_then_else(x0 < w - 1, x0 + 1, x0)
                    dy = T.call_extern(
                        "float32", "__fsub_rn", sy, T.cast(y0, "float32")
                    )
                    dx = T.call_extern(
                        "float32", "__fsub_rn", sx, T.cast(x0, "float32")
                    )
                    h0 = T.call_extern("float32", "__fsub_rn", T.float32(1.0), dy)
                    h1 = dy
                    w0 = T.call_extern("float32", "__fsub_rn", T.float32(1.0), dx)
                    w1 = dx
                    if oh > h:
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y0, x0, ch], w0
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        inner0 = product
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y0, x1, ch], w1
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        inner0 = T.call_extern("float32", "__fadd_rn", inner0, product)
                        inner0 = T.call_extern("float32", "tensor_round_f32", inner0)
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y1, x0, ch], w0
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        inner1 = product
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y1, x1, ch], w1
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        inner1 = T.call_extern("float32", "__fadd_rn", inner1, product)
                        inner1 = T.call_extern("float32", "tensor_round_f32", inner1)
                        product = T.call_extern("float32", "__fmul_rn", h0, inner0)
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        value = product
                        product = T.call_extern("float32", "__fmul_rn", h1, inner1)
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        out[y, z, ch] = T.call_extern(
                            "float32", "__fadd_rn", value, product
                        )
                    else:
                        w00 = T.call_extern("float32", "__fmul_rn", h0, w0)
                        w00 = T.call_extern("float32", "tensor_round_f32", w00)
                        w01 = T.call_extern("float32", "__fmul_rn", h0, w1)
                        w01 = T.call_extern("float32", "tensor_round_f32", w01)
                        w10 = T.call_extern("float32", "__fmul_rn", h1, w0)
                        w10 = T.call_extern("float32", "tensor_round_f32", w10)
                        w11 = T.call_extern("float32", "__fmul_rn", h1, w1)
                        w11 = T.call_extern("float32", "tensor_round_f32", w11)
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y1, x0, ch], w10
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        value = product
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y1, x1, ch], w11
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        value = T.call_extern("float32", "__fadd_rn", product, value)
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y0, x1, ch], w01
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        value = T.call_extern("float32", "__fadd_rn", product, value)
                        product = T.call_extern(
                            "float32", "__fmul_rn", x[y0, x0, ch], w00
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        out[y, z, ch] = T.call_extern(
                            "float32", "__fadd_rn", product, value
                        )
        return out

    return compute


def _kernel_expectation_reference(spec, schedule):
    """Match PyTorch's vectorized softmax and MKL SGEMV arithmetic."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.ops.activation.hip import sleef_exp

    r, c = (spec.parameters[n] for n in ("r", "c"))
    exp = sleef_exp(T)

    @kernel
    def compute(x: Tensor((r, c), "float32"), bins: Tensor((c,), "float32")) -> Tensor(
        (r,), "float32"
    ):
        out = output((r,), "float32")
        with T.Kernel(T.ceildiv(r, 128), threads=128) as tile:
            row = tile * 128 + T.get_thread_binding()
            if row < r:
                values = T.alloc_local((c,), "float32")
                maximum = T.alloc_var("float32")
                maximum = -3.402823e38
                for j in T.serial(c):
                    maximum = T.max(maximum, x[row, j])
                for j in T.serial(c):
                    centered = T.call_extern("float32", "__fsub_rn", x[row, j], maximum)
                    values[j] = exp(centered)
                lane_sums = T.alloc_local((8,), "float32")
                total_buffer = T.alloc_local((1,), "float32")
                if c < 8:
                    total_buffer[0] = 0.0
                    for j in T.serial(c):
                        total_buffer[0] = T.call_extern(
                            "float32", "__fadd_rn", total_buffer[0], values[j]
                        )
                else:
                    for lane in T.serial(8):
                        lane_sums[lane] = values[lane]
                    for start in T.serial(8, c - c % 8, 8):
                        for lane in T.serial(8):
                            lane_sums[lane] = T.call_extern(
                                "float32",
                                "__fadd_rn",
                                lane_sums[lane],
                                values[start + lane],
                            )
                    remainder = c - c % 8
                    for lane in T.serial(c % 8):
                        lane_sums[lane] = T.call_extern(
                            "float32",
                            "__fadd_rn",
                            lane_sums[lane],
                            values[remainder + lane],
                        )
                    total_buffer[0] = lane_sums[0]
                    for lane in T.serial(1, 8):
                        total_buffer[0] = T.call_extern(
                            "float32", "__fadd_rn", total_buffer[0], lane_sums[lane]
                        )
                inverse = T.call_extern(
                    "float32", "__fdiv_rn", T.float32(1.0), total_buffer[0]
                )
                for j in T.serial(c):
                    values[j] = T.call_extern(
                        "float32", "__fmul_rn", values[j], inverse
                    )
                # MKL's AVX2 SGEMV rounds the four vector-body products
                # separately before reducing the lane partial sums.
                accumulators = T.alloc_local((4,), "float32")
                for lane in T.serial(4):
                    accumulator = T.alloc_var("float32")
                    accumulator = 0.0
                    for j in T.serial(lane, c - c % 4, 4):
                        product = T.call_extern(
                            "float32", "__fmul_rn", values[j], bins[j]
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        accumulator = T.call_extern(
                            "float32", "__fadd_rn", accumulator, product
                        )
                    accumulators[lane] = accumulator
                left = T.call_extern(
                    "float32",
                    "__fadd_rn",
                    accumulators[0],
                    accumulators[2],
                )
                right = T.call_extern(
                    "float32",
                    "__fadd_rn",
                    accumulators[1],
                    accumulators[3],
                )
                value_buffer = T.alloc_local((1,), "float32")
                value_buffer[0] = T.call_extern("float32", "__fadd_rn", left, right)
                for j in T.serial(c - c % 4, c):
                    product = T.call_extern("float32", "__fmul_rn", values[j], bins[j])
                    product = T.call_extern("float32", "tensor_round_f32", product)
                    value_buffer[0] = T.call_extern(
                        "float32", "__fadd_rn", value_buffer[0], product
                    )
                out[row] = T.call_extern("float32", "tensor_round_f32", value_buffer[0])
        return out

    return compute


def _kernel_deformable_reference(spec, schedule):
    """Match PyTorch's deformable sampling, softmax, and reduction order."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.ops.activation.hip import sleef_exp

    p = spec.parameters
    r, h, d, n = (p[k] for k in ("r", "h", "d", "n"))
    first, second, third = p["sizes"]
    p1, p2, p3 = p["points"]
    sites = first * first + second * second + third * third
    if p["refs"] != 4 or p1 + p2 + p3 != n:
        raise ValueError(
            "reference-order box attention requires four-coordinate references"
        )
    threads = schedule.get("threads", 128)
    exp = sleef_exp(T)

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
                values = T.alloc_local((n,), "float32")
                lane_sums = T.alloc_local((8,), "float32")
                total_buffer = T.alloc_local((1,), "float32")
                maximum = T.alloc_var("float32")
                maximum = -3.402823e38
                for j in T.serial(n):
                    maximum = T.max(maximum, logits[row, head, j])
                for j in T.serial(n):
                    centered = T.call_extern(
                        "float32", "__fsub_rn", logits[row, head, j], maximum
                    )
                    values[j] = exp(centered)
                if n < 8:
                    total_buffer[0] = 0.0
                    for j in T.serial(n):
                        total_buffer[0] = T.call_extern(
                            "float32", "__fadd_rn", total_buffer[0], values[j]
                        )
                else:
                    for lane in T.serial(8):
                        lane_sums[lane] = values[lane]
                    for start in T.serial(8, n - n % 8, 8):
                        for lane in T.serial(8):
                            lane_sums[lane] = T.call_extern(
                                "float32",
                                "__fadd_rn",
                                lane_sums[lane],
                                values[start + lane],
                            )
                    remainder = n - n % 8
                    for lane in T.serial(n % 8):
                        lane_sums[lane] = T.call_extern(
                            "float32",
                            "__fadd_rn",
                            lane_sums[lane],
                            values[remainder + lane],
                        )
                    total_buffer[0] = lane_sums[0]
                    for lane in T.serial(1, 8):
                        total_buffer[0] = T.call_extern(
                            "float32", "__fadd_rn", total_buffer[0], lane_sums[lane]
                        )
                inverse = T.call_extern(
                    "float32", "__fdiv_rn", T.float32(1.0), total_buffer[0]
                )
                for j in T.serial(n):
                    values[j] = T.call_extern(
                        "float32", "__fmul_rn", values[j], inverse
                    )
                samples = T.alloc_local((n,), "float32")
                products = T.alloc_local((n,), "float32")
                for j in T.serial(n):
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
                    ox = T.call_extern(
                        "float32",
                        "__fmul_rn",
                        offsets[row, head, j, 0],
                        point_scale[j],
                    )
                    ox = T.call_extern("float32", "tensor_round_f32", ox)
                    ox = T.call_extern("float32", "__fmul_rn", ox, reference[row, 2])
                    ox = T.call_extern("float32", "tensor_round_f32", ox)
                    ox = T.call_extern("float32", "__fmul_rn", ox, T.float32(0.5))
                    oy = T.call_extern(
                        "float32",
                        "__fmul_rn",
                        offsets[row, head, j, 1],
                        point_scale[j],
                    )
                    oy = T.call_extern("float32", "tensor_round_f32", oy)
                    oy = T.call_extern("float32", "__fmul_rn", oy, reference[row, 3])
                    oy = T.call_extern("float32", "tensor_round_f32", oy)
                    oy = T.call_extern("float32", "__fmul_rn", oy, T.float32(0.5))
                    location_x = T.call_extern(
                        "float32", "__fadd_rn", reference[row, 0], ox
                    )
                    location_y = T.call_extern(
                        "float32", "__fadd_rn", reference[row, 1], oy
                    )
                    grid_x = T.call_extern(
                        "float32", "__fmul_rn", location_x, T.float32(2.0)
                    )
                    grid_x = T.call_extern(
                        "float32", "__fsub_rn", grid_x, T.float32(1.0)
                    )
                    grid_y = T.call_extern(
                        "float32", "__fmul_rn", location_y, T.float32(2.0)
                    )
                    grid_y = T.call_extern(
                        "float32", "__fsub_rn", grid_y, T.float32(1.0)
                    )
                    sx = T.call_extern("float32", "__fadd_rn", grid_x, T.float32(1.0))
                    sx = T.call_extern(
                        "float32", "__fmul_rn", sx, T.cast(side, "float32")
                    )
                    sx = T.call_extern("float32", "tensor_round_f32", sx)
                    sx = T.call_extern("float32", "__fsub_rn", sx, T.float32(1.0))
                    sx = T.call_extern("float32", "tensor_round_f32", sx)
                    sx = T.call_extern("float32", "__fmul_rn", sx, T.float32(0.5))
                    sy = T.call_extern("float32", "__fadd_rn", grid_y, T.float32(1.0))
                    sy = T.call_extern(
                        "float32", "__fmul_rn", sy, T.cast(side, "float32")
                    )
                    sy = T.call_extern("float32", "tensor_round_f32", sy)
                    sy = T.call_extern("float32", "__fsub_rn", sy, T.float32(1.0))
                    sy = T.call_extern("float32", "tensor_round_f32", sy)
                    sy = T.call_extern("float32", "__fmul_rn", sy, T.float32(0.5))
                    x0 = T.cast(T.floor(sx), "int32")
                    y0 = T.cast(T.floor(sy), "int32")
                    x1, y1 = x0 + 1, y0 + 1
                    dx0 = T.call_extern(
                        "float32", "__fsub_rn", T.cast(x0 + 1, "float32"), sx
                    )
                    dx1 = T.call_extern(
                        "float32", "__fsub_rn", sx, T.cast(x0, "float32")
                    )
                    dy0 = T.call_extern(
                        "float32", "__fsub_rn", T.cast(y0 + 1, "float32"), sy
                    )
                    dy1 = T.call_extern(
                        "float32", "__fsub_rn", sy, T.cast(y0, "float32")
                    )
                    nw = T.call_extern("float32", "__fmul_rn", dx0, dy0)
                    nw = T.call_extern("float32", "tensor_round_f32", nw)
                    ne = T.call_extern("float32", "__fmul_rn", dx1, dy0)
                    ne = T.call_extern("float32", "tensor_round_f32", ne)
                    sw = T.call_extern("float32", "__fmul_rn", dx0, dy1)
                    sw = T.call_extern("float32", "tensor_round_f32", sw)
                    se = T.call_extern("float32", "__fmul_rn", dx1, dy1)
                    se = T.call_extern("float32", "tensor_round_f32", se)
                    samples[j] = 0.0
                    if y0 >= 0 and y0 < side and x0 >= 0 and x0 < side:
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            memory[start + y0 * side + x0, head, ch],
                            nw,
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        samples[j] = T.call_extern(
                            "float32", "__fadd_rn", samples[j], product
                        )
                    if y0 >= 0 and y0 < side and x1 >= 0 and x1 < side:
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            memory[start + y0 * side + x1, head, ch],
                            ne,
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        samples[j] = T.call_extern(
                            "float32", "__fadd_rn", samples[j], product
                        )
                    if y1 >= 0 and y1 < side and x0 >= 0 and x0 < side:
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            memory[start + y1 * side + x0, head, ch],
                            sw,
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        samples[j] = T.call_extern(
                            "float32", "__fadd_rn", samples[j], product
                        )
                    if y1 >= 0 and y1 < side and x1 >= 0 and x1 < side:
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            memory[start + y1 * side + x1, head, ch],
                            se,
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        samples[j] = T.call_extern(
                            "float32", "__fadd_rn", samples[j], product
                        )
                    products[j] = T.call_extern(
                        "float32", "__fmul_rn", samples[j], values[j]
                    )
                    products[j] = T.call_extern(
                        "float32", "tensor_round_f32", products[j]
                    )
                weighted = T.alloc_local((1,), "float32")
                weighted[0] = 0.0
                for j in T.serial(8, n):
                    weighted[0] = T.call_extern(
                        "float32", "__fadd_rn", weighted[0], products[j]
                    )
                for j in T.serial(0, 8):
                    weighted[0] = T.call_extern(
                        "float32", "__fadd_rn", weighted[0], products[j]
                    )
                out[row, head, ch] = weighted[0]
        return out

    return compute


def _kernel_scaled_residual(spec, schedule):
    """Keep PyTorch's separately rounded LayerScale/residual arithmetic."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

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
                left = T.call_extern("float32", "__fmul_rn", x[i], first[i % a])
                left = T.call_extern("float32", "tensor_round_f32", left)
                right = T.call_extern("float32", "__fmul_rn", y[i], second[i % b])
                right = T.call_extern("float32", "tensor_round_f32", right)
                result = T.call_extern("float32", "__fadd_rn", left, right)
                out[i] = T.call_extern("float32", "tensor_round_f32", result)
        return out

    return compute


def _kernel_rotary(spec, schedule):
    """Apply RoPE with the reference's separately rounded multiply-adds."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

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
                rotated = T.if_then_else(k < d // 2, -other, other)
                left = T.call_extern(
                    "float32", "__fmul_rn", x[row, head, k], cos[row, k]
                )
                left = T.call_extern("float32", "tensor_round_f32", left)
                right = T.call_extern("float32", "__fmul_rn", rotated, sin[row, k])
                right = T.call_extern("float32", "tensor_round_f32", right)
                result = T.call_extern("float32", "__fadd_rn", left, right)
                out[row, head, k] = T.call_extern("float32", "tensor_round_f32", result)
        return out

    return compute


def _kernel_qkv_rotary(spec, schedule):
    """Split QKV and apply RoPE without fusing the reference multiply-adds."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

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
                q_rotated = T.if_then_else(channel < d // 2, -q_other, q_other)
                k_rotated = T.if_then_else(channel < d // 2, -k_other, k_other)
                q_left = T.call_extern(
                    "float32", "__fmul_rn", x[row, col], cos[row, channel]
                )
                q_left = T.call_extern("float32", "tensor_round_f32", q_left)
                q_right = T.call_extern(
                    "float32", "__fmul_rn", q_rotated, sin[row, channel]
                )
                q_right = T.call_extern("float32", "tensor_round_f32", q_right)
                q_result = T.call_extern("float32", "__fadd_rn", q_left, q_right)
                q[row, col] = T.call_extern("float32", "tensor_round_f32", q_result)
                k_left = T.call_extern(
                    "float32", "__fmul_rn", x[row, width + col], cos[row, channel]
                )
                k_left = T.call_extern("float32", "tensor_round_f32", k_left)
                k_right = T.call_extern(
                    "float32", "__fmul_rn", k_rotated, sin[row, channel]
                )
                k_right = T.call_extern("float32", "tensor_round_f32", k_right)
                k_result = T.call_extern("float32", "__fadd_rn", k_left, k_right)
                k[row, col] = T.call_extern("float32", "tensor_round_f32", k_result)
                v[row, col] = x[row, 2 * width + col]
        return q, k, v

    return compute


def svml_log_ha(T):
    """Intel SVML high-accuracy log used by MKL VML's vector path."""

    @T.macro
    def log_ha(value):
        bits = T.reinterpret("uint32", value)
        reduced = bits - T.uint32(0x3F2AAAAB)
        exponent = T.reinterpret("int32", reduced) >> 23
        n = T.cast(exponent, "float32")
        mantissa_bits = (reduced & T.uint32(0x007FFFFF)) + T.uint32(0x3F2AAAAB)
        r = T.call_extern(
            "float32",
            "__fsub_rn",
            T.reinterpret("float32", mantissa_bits),
            T.float32(1.0),
        )
        poly = T.ieee_fmaf(
            T.reinterpret("float32", T.uint32(0xBE0402C8)),
            r,
            T.reinterpret("float32", T.uint32(0x3E0F335D)),
        )
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0xBDF9889E)))
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0x3E0F6B8C)))
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0xBE2ACEE6)))
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0x3E4CE814)))
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0xBE7FFF78)))
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0x3EAAAA83)))
        poly = T.ieee_fmaf(poly, r, T.reinterpret("float32", T.uint32(0xBF000000)))
        poly = T.call_extern("float32", "__fmul_rn", poly, r)
        poly = T.ieee_fmaf(poly, r, r)
        result = T.ieee_fmaf(
            n,
            T.reinterpret("float32", T.uint32(0x35BFBE8E)),
            poly,
        )
        result = T.ieee_fmaf(
            n,
            T.reinterpret("float32", T.uint32(0x3F317200)),
            result,
        )
        return result

    return log_ha


def _kernel_unary(spec, schedule):
    """Keep ATen's vectorized activation arithmetic for vision operations."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.ops.activation.hip import sleef_exp

    p = spec.parameters
    n, kind = p["n"], p["operation"]
    lo, hi = p.get("lo", -65504.0), p.get("hi", 65504.0)
    scale, offset = p.get("scale", 1.0), p.get("offset", 0.0)
    eps = p.get("eps", 1e-5)
    exp = sleef_exp(T)
    log_ha = svml_log_ha(T)

    @kernel
    def compute(x: Tensor((n,), "float32")) -> Tensor((n,), "float32"):
        out = output((n,), "float32")
        with T.Kernel(T.ceildiv(n, 128), threads=128) as tile:
            i = tile * 128 + T.get_thread_binding()
            if i < n:
                v = x[i]
                if kind == "sigmoid":
                    out[i] = T.float32(1.0) / (T.float32(1.0) + exp(-v))
                elif kind == "silu":
                    out[i] = v / (T.float32(1.0) + exp(-v))
                elif kind == "relu":
                    out[i] = T.max(v, 0.0)
                elif kind == "clamp":
                    out[i] = T.max(lo, T.min(hi, v))
                elif kind == "logit":
                    z = T.max(0.0, T.min(1.0, v))
                    numerator = T.max(z, eps)
                    denominator = T.max(1.0 - z, eps)
                    ratio = T.call_extern(
                        "float32", "__fdiv_rn", numerator, denominator
                    )
                    out[i] = log_ha(ratio)
                else:
                    out[i] = v * scale + offset
        return out

    return compute


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
