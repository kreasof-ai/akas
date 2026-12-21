"""HIP specializations and shared bindings.

The HIP provider registers portable implementations from kernel.py. Provider-
specific specializations remain in this module.
"""

from . import kernel as _kernel
from .definition import (
    IMPLEMENTATIONS as _CHOICES,
    SHARED_KERNELS as _SHARED_KERNELS,
)


_HIP_BINDINGS = {"quantized": "quantized", "projection": "simt_projection"}


def __getattr__(name):
    target = _HIP_BINDINGS.get(name)
    if target is not None:

        def factory(spec, schedule):
            return getattr(_kernel, target)(spec, schedule, provider="hip")

        return factory
    if name.startswith("_kernel_"):
        return getattr(_kernel, name.removeprefix("_kernel_"))
    if name in _SHARED_KERNELS:
        return getattr(_kernel, _SHARED_KERNELS[name])
    try:
        return getattr(_kernel, name)
    except AttributeError:
        pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def linear_reference(spec, schedule):
    """Reference-order FP32 linear accumulation for decoder-sized projections."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.ops.activation.hip import onednn_gelu, sleef_exp

    p = spec.parameters
    r, k, o = (p[n] for n in ("r", "k", "o"))
    activation = p.get("activation", "identity")
    if activation not in ("silu", "identity", "gelu", "relu"):
        raise ValueError("reference linear supports SiLU, GELU, ReLU, and identity")
    threads = 128
    total = r * o
    exp = sleef_exp(T)
    gelu = onednn_gelu(T)
    serial_k = bool(p.get("serial_k", False))
    bias_first = bool(p.get("bias_first", False))
    k_block = int(p.get("k_block", 0))
    small_n = bool(p.get("mkl_small_n", False)) and not serial_k
    block = (
        k_block
        if serial_k and k_block > 0
        else k
        if serial_k or k <= 192
        else min(k // 2, 192)
    )
    # MKL's K-blocked SGEMM applies the bias to the first completed
    # K-block partial before adding the remaining block partials.
    bias_after_first = not serial_k and k > 192 and not p.get("bias_last", False)

    @kernel
    def compute(
        x: Tensor((r * k,), "float32"),
        w: Tensor((o * k,), "float32"),
        bias: Tensor((o,), "float32"),
    ) -> Tensor((r * o,), "float32"):
        out = output((r * o,), "float32")
        with T.Kernel(T.ceildiv(total, threads), threads=threads) as block_index:
            lane = T.get_thread_binding()
            index = block_index * threads + lane
            if index < total:
                row = index // o
                col = index - row * o
                if small_n:
                    accumulators = T.alloc_local((4,), "float32")
                    for lane_index in T.serial(4):
                        accumulator = T.alloc_var("float32")
                        accumulator = 0.0
                        for channel in T.serial(lane_index, k - k % 4, 4):
                            product = T.call_extern(
                                "float32",
                                "__fmul_rn",
                                x[row * k + channel],
                                w[col * k + channel],
                            )
                            product = T.call_extern(
                                "float32", "tensor_round_f32", product
                            )
                            accumulator = T.call_extern(
                                "float32", "__fadd_rn", accumulator, product
                            )
                        accumulators[lane_index] = accumulator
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
                    small_value = T.alloc_local((1,), "float32")
                    small_value[0] = T.call_extern("float32", "__fadd_rn", left, right)
                    for channel in T.serial(k - k % 4, k):
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            x[row * k + channel],
                            w[col * k + channel],
                        )
                        product = T.call_extern("float32", "tensor_round_f32", product)
                        small_value[0] = T.call_extern(
                            "float32", "__fadd_rn", small_value[0], product
                        )
                    value = T.call_extern(
                        "float32", "__fadd_rn", small_value[0], bias[col]
                    )
                    value = T.call_extern("float32", "tensor_round_f32", value)
                elif bias_after_first:
                    total_value = T.alloc_var("float32")
                    total_value = 0.0
                    for start in T.serial(0, k, block):
                        accumulator = T.alloc_var("float32")
                        accumulator = 0.0
                        for channel in T.serial(start, T.min(start + block, k)):
                            accumulator = T.ieee_fmaf(
                                x[row * k + channel],
                                w[col * k + channel],
                                accumulator,
                            )
                        if start == 0:
                            total_value = T.call_extern(
                                "float32", "__fadd_rn", accumulator, bias[col]
                            )
                        else:
                            total_value = T.call_extern(
                                "float32", "__fadd_rn", total_value, accumulator
                            )
                    value = T.call_extern("float32", "tensor_round_f32", total_value)
                elif bias_first:
                    total_value = T.alloc_var("float32")
                    total_value = 0.0
                    value = T.alloc_var("float32")
                    for start in T.serial(0, k, block):
                        value = T.if_then_else(start == 0, bias[col], 0.0)
                        for channel in T.serial(start, T.min(start + block, k)):
                            value = T.ieee_fmaf(
                                x[row * k + channel],
                                w[col * k + channel],
                                value,
                            )
                        total_value = T.call_extern(
                            "float32", "__fadd_rn", total_value, value
                        )
                    value = T.call_extern("float32", "tensor_round_f32", total_value)
                else:
                    total_value = T.alloc_var("float32")
                    total_value = 0.0
                    for start in T.serial(0, k, block):
                        accumulator = T.alloc_var("float32")
                        accumulator = 0.0
                        for channel in T.serial(start, T.min(start + block, k)):
                            accumulator = T.ieee_fmaf(
                                x[row * k + channel],
                                w[col * k + channel],
                                accumulator,
                            )
                        total_value = T.call_extern(
                            "float32", "__fadd_rn", total_value, accumulator
                        )
                    value = T.call_extern(
                        "float32", "__fadd_rn", total_value, bias[col]
                    )
                    value = T.call_extern("float32", "tensor_round_f32", value)
                if activation == "silu":
                    value = value / (1.0 + exp(-value))
                elif activation == "gelu":
                    value = gelu(value)
                elif activation == "relu":
                    value = T.max(value, 0.0)
                out[index] = value
        return out

    return compute


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")


def _kernel_shfl_gemv(spec, schedule):
    """Raw Q4_0 row GEMV with one packed-word load per lane.

    Adjacent lanes in each four-lane group share the two words needed for
    byte-aligned Q4_0 blocks. A shuffle supplies the second word, avoiding the
    duplicate load in the generic packed decoder.
    """
    from akas.kernels.kernel import Tensor, kernel, output
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import vector

    from akas.quantization.storage.packing import packed_loads

    p = {**spec.parameters, **schedule}
    k, o = p["k"], p["o"]
    if (
        p.get("r") != 1
        or p.get("type") != 2
        or not p.get("ggml", False)
        or k % 256
        or p.get("weight_layout", "raw") != "raw"
    ):
        raise ValueError("shuffle GEMV requires raw Q4_0 decode rows")
    lanes, threads = 32, 256
    rows = threads // lanes
    blocks = k // 32
    words = k * o // 32 * 18 // 4
    _, half_value, _ = packed_loads()

    def x4(values, index):
        return vector([values[index + j] for j in range(4)])

    def q4_values(packed, shifts):
        return vector(
            [T.cast((packed >> shift) & 15, "float32") - 8.0 for shift in shifts]
        )

    @kernel
    def compute(
        x: Tensor((k,), "float32"),
        w: Tensor((words,), "uint32"),
    ) -> Tensor((o,), "float32"):
        out = output((o,), "float32")
        with T.Kernel(T.ceildiv(o, rows), threads=threads) as bx:
            tx = T.get_thread_binding()
            row, lane = tx // lanes, tx % lanes
            group, sub = lane // 4, lane % 4
            total = T.alloc_var("float32")
            total = 0
            if bx * rows + row < o:
                for tile in T.serial(k // (lanes * 8)):
                    block = tile * (lanes // 4) + group
                    base = ((bx * rows + row) * blocks + block) * 18
                    start = base + 2 + sub * 4
                    index = start // 4
                    w0 = w[index]
                    extra = T.alloc_var("uint32")
                    extra = 0
                    if sub == 3:
                        extra = w[index + 1]
                    next_w = T.call_extern(
                        "uint32", "subgroupShuffle", w0, T.uint32(tx + 1)
                    )
                    packed = T.call_extern(
                        "uint32",
                        "tensor_byte_align_u32",
                        w0,
                        T.if_then_else(sub == 3, extra, next_w),
                        start & 3,
                    )
                    scale = half_value(w, base)
                    left0 = x4(x, tile * (lanes * 8) + group * 32 + sub * 4)
                    left1 = x4(x, tile * (lanes * 8) + group * 32 + sub * 4 + 16)
                    total += scale * T.call_extern(
                        "float32", "dot", left0, q4_values(packed, (0, 8, 16, 24))
                    )
                    total += scale * T.call_extern(
                        "float32", "dot", left1, q4_values(packed, (4, 12, 20, 28))
                    )
            for step in T.unroll(5):
                total += T.call_extern(
                    "float32", "subgroupShuffleXor", total, T.uint32(16 >> step)
                )
            if lane == 0 and bx * rows + row < o:
                out[bx * rows + row] = total
        return out

    return compute


def _kernel_shfl_gemv_add(spec, schedule):
    """Residual-add variant of the raw Q4_0 shuffle GEMV."""
    from akas.kernels.kernel import Tensor, kernel, output
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import vector

    from akas.quantization.storage.packing import packed_loads

    p = {**spec.parameters, **schedule}
    k, o = p["k"], p["o"]
    if (
        p.get("r") != 1
        or p.get("type") != 2
        or not p.get("ggml", False)
        or k % 256
        or p.get("weight_layout", "raw") != "raw"
    ):
        raise ValueError("shuffle GEMV requires raw Q4_0 decode rows")
    lanes, threads = 32, 256
    rows = threads // lanes
    blocks = k // 32
    words = k * o // 32 * 18 // 4
    _, half_value, _ = packed_loads()

    def x4(values, index):
        return vector([values[index + j] for j in range(4)])

    def q4_values(packed, shifts):
        return vector(
            [T.cast((packed >> shift) & 15, "float32") - 8.0 for shift in shifts]
        )

    @kernel
    def compute(
        x: Tensor((k,), "float32"),
        w: Tensor((words,), "uint32"),
        residual: Tensor((o,), "float32"),
    ) -> Tensor((o,), "float32"):
        out = output((o,), "float32")
        with T.Kernel(T.ceildiv(o, rows), threads=threads) as bx:
            tx = T.get_thread_binding()
            row, lane = tx // lanes, tx % lanes
            group, sub = lane // 4, lane % 4
            total = T.alloc_var("float32")
            total = 0
            if bx * rows + row < o:
                for tile in T.serial(k // (lanes * 8)):
                    block = tile * (lanes // 4) + group
                    base = ((bx * rows + row) * blocks + block) * 18
                    start = base + 2 + sub * 4
                    index = start // 4
                    w0 = w[index]
                    extra = T.alloc_var("uint32")
                    extra = 0
                    if sub == 3:
                        extra = w[index + 1]
                    next_w = T.call_extern(
                        "uint32", "subgroupShuffle", w0, T.uint32(tx + 1)
                    )
                    packed = T.call_extern(
                        "uint32",
                        "tensor_byte_align_u32",
                        w0,
                        T.if_then_else(sub == 3, extra, next_w),
                        start & 3,
                    )
                    scale = half_value(w, base)
                    left0 = x4(x, tile * (lanes * 8) + group * 32 + sub * 4)
                    left1 = x4(x, tile * (lanes * 8) + group * 32 + sub * 4 + 16)
                    total += scale * T.call_extern(
                        "float32", "dot", left0, q4_values(packed, (0, 8, 16, 24))
                    )
                    total += scale * T.call_extern(
                        "float32", "dot", left1, q4_values(packed, (4, 12, 20, 28))
                    )
            for step in T.unroll(5):
                total += T.call_extern(
                    "float32", "subgroupShuffleXor", total, T.uint32(16 >> step)
                )
            if lane == 0 and bx * rows + row < o:
                out[bx * rows + row] = total + residual[bx * rows + row]
        return out

    return compute


def exact_tiled(spec, schedule):
    """FP32 projection preserving reference accumulation order with tiled loads."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.ops.activation.hip import onednn_gelu, sleef_exp

    p = spec.parameters
    r, k, o = (p[n] for n in ("r", "k", "o"))
    activation = p.get("activation", "identity")
    serial_k = bool(p.get("serial_k", False))
    bias_first = bool(p.get("bias_first", False))
    k_block = int(p.get("k_block", 0))
    if p.get("mkl_small_n", False):
        raise ValueError("exact tiled linear does not implement MKL small-N order")
    block = (
        k_block
        if serial_k and k_block > 0
        else k
        if serial_k or k <= 192
        else min(k // 2, 192)
    )
    if block > 192:
        raise ValueError("exact tiled linear requires a bounded K block")
    bias_after_first = not serial_k and k > 192 and not p.get("bias_last", False)
    bm = int(schedule.get("block_m", 16))
    bn = int(schedule.get("block_n", 16))
    threads = bm * bn
    gelu = onednn_gelu(T)
    exp = sleef_exp(T)

    @kernel
    def compute(
        x: Tensor((r * k,), "float32"),
        w: Tensor((o * k,), "float32"),
        bias: Tensor((o,), "float32"),
    ) -> Tensor((r * o,), "float32"):
        out = output((r * o,), "float32")
        with T.Kernel(T.ceildiv(r, bm) * T.ceildiv(o, bn), threads=threads) as tile:
            tx = T.get_thread_binding()
            row = tile // T.ceildiv(o, bn) * bm + tx // bn
            col = tile % T.ceildiv(o, bn) * bn + tx % bn
            sx = T.alloc_shared((bm, 192), "float32")
            sw = T.alloc_shared((bn, 192), "float32")
            total = T.alloc_var("float32")
            total = 0.0
            for start in T.serial(0, k, block):
                width = T.min(block, k - start)
                for index in T.serial(T.ceildiv(bm * block, threads)):
                    flat = index * threads + tx
                    if flat < bm * block:
                        rr = flat // block
                        cc = flat % block
                        source_row = tile // T.ceildiv(o, bn) * bm + rr
                        source_col = start + cc
                        sx[rr, cc] = T.if_then_else(
                            source_row < r and source_col < k,
                            x[T.min(source_row, r - 1) * k + T.min(source_col, k - 1)],
                            0.0,
                        )
                for index in T.serial(T.ceildiv(bn * block, threads)):
                    flat = index * threads + tx
                    if flat < bn * block:
                        rr = flat // block
                        cc = flat % block
                        source_row = tile % T.ceildiv(o, bn) * bn + rr
                        source_col = start + cc
                        sw[rr, cc] = T.if_then_else(
                            source_row < o and source_col < k,
                            w[T.min(source_row, o - 1) * k + T.min(source_col, k - 1)],
                            0.0,
                        )
                T.sync_threads()
                if row < r and col < o:
                    partial = T.alloc_var("float32")
                    if bias_first and not bias_after_first:
                        partial = T.if_then_else(start == 0, bias[col], 0.0)
                    else:
                        partial = 0.0
                    for channel in T.serial(width):
                        partial = T.ieee_fmaf(
                            sx[tx // bn, channel],
                            sw[tx % bn, channel],
                            partial,
                        )
                    if bias_after_first:
                        if start == 0:
                            total = T.call_extern(
                                "float32", "__fadd_rn", partial, bias[col]
                            )
                        else:
                            total = T.call_extern(
                                "float32", "__fadd_rn", total, partial
                            )
                    else:
                        total = T.call_extern("float32", "__fadd_rn", total, partial)
                T.sync_threads()
            if row < r and col < o:
                if bias_first or bias_after_first:
                    value = T.call_extern("float32", "tensor_round_f32", total)
                else:
                    value = T.call_extern(
                        "float32",
                        "__fadd_rn",
                        total,
                        bias[col],
                    )
                    value = T.call_extern("float32", "tensor_round_f32", value)
                if activation == "silu":
                    value = value / (1.0 + exp(-value))
                elif activation == "gelu":
                    value = gelu(value)
                elif activation == "relu":
                    value = T.max(value, 0.0)
                out[row * o + col] = value
        return out

    return compute


def exact_tiled_blocked(spec, schedule):
    """Exact FP32 linear with independent per-thread output tiles for ILP."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.ops.activation.hip import onednn_gelu, sleef_exp

    p = spec.parameters
    r, k, o = (p[n] for n in ("r", "k", "o"))
    activation = p.get("activation", "identity")
    serial_k = bool(p.get("serial_k", False))
    bias_first = bool(p.get("bias_first", False))
    k_block = int(p.get("k_block", 0))
    if p.get("mkl_small_n", False):
        raise ValueError("exact tiled linear does not implement MKL small-N order")
    block = (
        k_block
        if serial_k and k_block > 0
        else k
        if serial_k or k <= 192
        else min(k // 2, 192)
    )
    if block > 192:
        raise ValueError("exact tiled linear requires a bounded K block")
    bias_after_first = not serial_k and k > 192 and not p.get("bias_last", False)
    bm = int(schedule.get("block_m", 32))
    bn = int(schedule.get("block_n", 32))
    tm = int(schedule.get("thread_m", 4))
    tn = int(schedule.get("thread_n", 4))
    if bm % tm or bn % tn:
        raise ValueError("thread tiles must divide block tiles")
    threads = (bm // tm) * (bn // tn)
    gelu = onednn_gelu(T)
    exp = sleef_exp(T)

    @kernel
    def compute(
        x: Tensor((r * k,), "float32"),
        w: Tensor((o * k,), "float32"),
        bias: Tensor((o,), "float32"),
    ) -> Tensor((r * o,), "float32"):
        out = output((r * o,), "float32")
        with T.Kernel(T.ceildiv(r, bm) * T.ceildiv(o, bn), threads=threads) as tile:
            tx = T.get_thread_binding()
            block_row = tile // T.ceildiv(o, bn) * bm
            block_col = tile % T.ceildiv(o, bn) * bn
            ty = tx // (bn // tn)
            tz = tx % (bn // tn)
            sx = T.alloc_shared((bm, 192), "float32")
            sw = T.alloc_shared((bn, 192), "float32")
            total = T.alloc_local((tm, tn), "float32")
            partial = T.alloc_local((tm, tn), "float32")
            for i in T.unroll(tm):
                for j in T.unroll(tn):
                    total[i, j] = 0.0
            for start in T.serial(0, k, block):
                width = T.min(block, k - start)
                for index in T.serial(T.ceildiv(bm * block, threads)):
                    flat = index * threads + tx
                    if flat < bm * block:
                        rr = flat // block
                        cc = flat % block
                        source_row = block_row + rr
                        source_col = start + cc
                        sx[rr, cc] = T.if_then_else(
                            source_row < r and source_col < k,
                            x[T.min(source_row, r - 1) * k + T.min(source_col, k - 1)],
                            0.0,
                        )
                for index in T.serial(T.ceildiv(bn * block, threads)):
                    flat = index * threads + tx
                    if flat < bn * block:
                        rr = flat // block
                        cc = flat % block
                        source_row = block_col + rr
                        source_col = start + cc
                        sw[rr, cc] = T.if_then_else(
                            source_row < o and source_col < k,
                            w[T.min(source_row, o - 1) * k + T.min(source_col, k - 1)],
                            0.0,
                        )
                T.sync_threads()
                for i in T.unroll(tm):
                    for j in T.unroll(tn):
                        if bias_first and not bias_after_first:
                            partial[i, j] = T.if_then_else(
                                start == 0,
                                bias[T.min(block_col + tz * tn + j, o - 1)],
                                0.0,
                            )
                        else:
                            partial[i, j] = 0.0
                for channel in T.serial(width):
                    for i in T.unroll(tm):
                        for j in T.unroll(tn):
                            partial[i, j] = T.ieee_fmaf(
                                sx[ty * tm + i, channel],
                                sw[tz * tn + j, channel],
                                partial[i, j],
                            )
                for i in T.unroll(tm):
                    for j in T.unroll(tn):
                        if bias_after_first:
                            if start == 0:
                                total[i, j] = T.call_extern(
                                    "float32",
                                    "__fadd_rn",
                                    partial[i, j],
                                    bias[T.min(block_col + tz * tn + j, o - 1)],
                                )
                            else:
                                total[i, j] = T.call_extern(
                                    "float32", "__fadd_rn", total[i, j], partial[i, j]
                                )
                        else:
                            total[i, j] = T.call_extern(
                                "float32", "__fadd_rn", total[i, j], partial[i, j]
                            )
                T.sync_threads()
            for i in T.unroll(tm):
                for j in T.unroll(tn):
                    row = block_row + ty * tm + i
                    col = block_col + tz * tn + j
                    if row < r and col < o:
                        if bias_first or bias_after_first:
                            value = T.call_extern(
                                "float32", "tensor_round_f32", total[i, j]
                            )
                        else:
                            value = T.call_extern(
                                "float32",
                                "__fadd_rn",
                                total[i, j],
                                bias[col],
                            )
                            value = T.call_extern("float32", "tensor_round_f32", value)
                        if activation == "silu":
                            value = value / (1.0 + exp(-value))
                        elif activation == "gelu":
                            value = gelu(value)
                        elif activation == "relu":
                            value = T.max(value, 0.0)
                        out[row * o + col] = value
        return out

    return compute
