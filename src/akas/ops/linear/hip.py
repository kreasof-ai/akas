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


def _kernel_shfl_gemv_rows(spec, schedule):
    """Raw Q4_0 multi-row GEMV with packed-weight reuse across rows.

    A warp owns a small tile of output columns and shares each packed weight
    tile across all input rows. Four-row passes keep the activation working set
    small without changing the one-row kernel's FP32 accumulation order.
    """
    from akas.kernels.kernel import Tensor, kernel, output
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import vector

    from akas.quantization.storage.packing import packed_loads

    p = {**spec.parameters, **schedule}
    batch_rows, k, o = p["r"], p["k"], p["o"]
    if (
        not 2 <= batch_rows <= 16
        or p.get("type") != 2
        or not p.get("ggml", False)
        or not p.get("exact_rows", False)
        or k % 256
        or p.get("weight_layout", "raw") != "raw"
    ):
        raise ValueError("multi-row shuffle GEMV requires exact raw Q4_0 rows")
    columns_per_warp = int(schedule.get("columns_per_warp", 4))
    rows_per_pass = next(rows for rows in (4, 3, 2, 1) if batch_rows % rows == 0)
    lanes, threads = 32, int(schedule.get("row_threads", 256))
    warps = threads // lanes
    blocks = k // 32
    words = k * o // 32 * 18 // 4
    _, half_value, _ = packed_loads()

    @kernel
    def compute(
        x: Tensor((batch_rows * k,), "float32"),
        w: Tensor((words,), "uint32"),
    ) -> Tensor((batch_rows * o,), "float32"):
        out = output((batch_rows * o,), "float32")
        with T.Kernel(T.ceildiv(o, warps * columns_per_warp), threads=threads) as bx:
            tx = T.get_thread_binding()
            warp, lane = tx // lanes, tx % lanes
            group, sub = lane // 4, lane % 4
            totals = T.alloc_local((batch_rows * columns_per_warp,), "float32")
            decoded0 = T.alloc_local((columns_per_warp, 4), "float32")
            decoded1 = T.alloc_local((columns_per_warp, 4), "float32")
            scales = T.alloc_local((columns_per_warp,), "float32")
            left0 = T.alloc_local((rows_per_pass, 4), "float32")
            left1 = T.alloc_local((rows_per_pass, 4), "float32")
            for index in T.unroll(batch_rows * columns_per_warp):
                totals[index] = 0.0
            for tile in T.serial(k // (lanes * 8)):
                for column_index in T.unroll(columns_per_warp):
                    column = (bx * warps + warp) * columns_per_warp + column_index
                    block = tile * (lanes // 4) + group
                    # All lanes participate in the shuffle, including tail warps.
                    base = (T.min(column, o - 1) * blocks + block) * 18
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
                    if column < o:
                        decoded0[column_index, 0] = (
                            T.cast((packed >> 0) & 15, "float32") - 8.0
                        )
                        decoded0[column_index, 1] = (
                            T.cast((packed >> 8) & 15, "float32") - 8.0
                        )
                        decoded0[column_index, 2] = (
                            T.cast((packed >> 16) & 15, "float32") - 8.0
                        )
                        decoded0[column_index, 3] = (
                            T.cast((packed >> 24) & 15, "float32") - 8.0
                        )
                        decoded1[column_index, 0] = (
                            T.cast((packed >> 4) & 15, "float32") - 8.0
                        )
                        decoded1[column_index, 1] = (
                            T.cast((packed >> 12) & 15, "float32") - 8.0
                        )
                        decoded1[column_index, 2] = (
                            T.cast((packed >> 20) & 15, "float32") - 8.0
                        )
                        decoded1[column_index, 3] = (
                            T.cast((packed >> 28) & 15, "float32") - 8.0
                        )
                        scales[column_index] = half_value(w, base)
                    else:
                        for component in T.unroll(4):
                            decoded0[column_index, component] = 0.0
                            decoded1[column_index, component] = 0.0
                        scales[column_index] = 0.0
                for row_group in T.unroll(batch_rows // rows_per_pass):
                    row_begin = row_group * rows_per_pass
                    for row in T.unroll(rows_per_pass):
                        offset = (
                            (row_begin + row) * k
                            + tile * (lanes * 8)
                            + group * 32
                            + sub * 4
                        )
                        left0[row, 0] = x[offset]
                        left0[row, 1] = x[offset + 1]
                        left0[row, 2] = x[offset + 2]
                        left0[row, 3] = x[offset + 3]
                        left1[row, 0] = x[offset + 16]
                        left1[row, 1] = x[offset + 17]
                        left1[row, 2] = x[offset + 18]
                        left1[row, 3] = x[offset + 19]
                    for column_index in T.unroll(columns_per_warp):
                        weight0 = vector(
                            [
                                decoded0[column_index, 0],
                                decoded0[column_index, 1],
                                decoded0[column_index, 2],
                                decoded0[column_index, 3],
                            ]
                        )
                        weight1 = vector(
                            [
                                decoded1[column_index, 0],
                                decoded1[column_index, 1],
                                decoded1[column_index, 2],
                                decoded1[column_index, 3],
                            ]
                        )
                        for row in T.unroll(rows_per_pass):
                            total_index = (
                                row_begin + row
                            ) * columns_per_warp + column_index
                            totals[total_index] += scales[column_index] * T.call_extern(
                                "float32",
                                "dot",
                                vector(
                                    [
                                        left0[row, 0],
                                        left0[row, 1],
                                        left0[row, 2],
                                        left0[row, 3],
                                    ]
                                ),
                                weight0,
                            )
                            totals[total_index] += scales[column_index] * T.call_extern(
                                "float32",
                                "dot",
                                vector(
                                    [
                                        left1[row, 0],
                                        left1[row, 1],
                                        left1[row, 2],
                                        left1[row, 3],
                                    ]
                                ),
                                weight1,
                            )
            for step in T.unroll(5):
                for index in T.unroll(batch_rows * columns_per_warp):
                    totals[index] += T.call_extern(
                        "float32",
                        "subgroupShuffleXor",
                        totals[index],
                        T.uint32(16 >> step),
                    )
            if lane == 0:
                for row in T.unroll(batch_rows):
                    for column_index in T.unroll(columns_per_warp):
                        column = (bx * warps + warp) * columns_per_warp + column_index
                        if column < o:
                            out[row * o + column] = totals[
                                row * columns_per_warp + column_index
                            ]
        return out

    return compute


def q4_i8_rows(spec, schedule):
    """One lane decodes a whole Q4_0 block and shares it across 16 Q8 rows."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.packing import packed_loads

    k, o = spec.parameters["k"], spec.parameters["o"]
    columns = int(schedule.get("wave_columns", 2))
    threads = int(schedule.get("wave_threads", 128))
    lanes = int(schedule.get("block_lanes", 16))
    width = spec.parameters.get("q4_interleave") or 1
    interleaved = width > 1
    out_dtype = spec.parameters.get("output_dtype", "float16")
    fp32_accumulate = bool(spec.parameters.get("fp32_accumulation", False))
    serial_reduction = bool(spec.parameters.get("serial_reduction", False))
    if serial_reduction and fp32_accumulate:
        raise ValueError("serial reduction is only defined for FP16 accumulation")
    accumulation_dtype = "float32" if fp32_accumulate else "float16"
    if fp32_accumulate and width != 16:
        raise ValueError("FP32 accumulation is specialized for planar16 rows")
    if interleaved:
        if lanes not in (8, 16, 32, 48, 64) or columns not in (1, 2, 4, 8):
            raise ValueError("Interleaved Q4 requires 8–64 lanes and 1–8 columns")
        threads = width * lanes // columns
        if (16 * columns) % lanes:
            raise ValueError("Q4 reduction requires a whole output row per lane group")
    if lanes not in (8, 16, 32, 48, 64) or k % 32:
        raise ValueError("Q4_0 depth must cover whole lane groups")
    padded = interleaved and k % (32 * lanes) != 0
    if not interleaved and (lanes not in (8, 16, 32) or k % (32 * lanes)):
        raise ValueError("Q4_0 depth must cover whole lane groups")
    planar = spec.parameters.get("weight_layout") in (
        "planar",
        "planar8",
        "planar16",
    )
    correction = spec.parameters.get("q8_correction", False) and not fp32_accumulate
    scale_dtype = (
        "float32" if fp32_accumulate else "uint32" if correction else "float16"
    )
    blocks = k // 32
    stripe = spec.parameters.get("q8_stripe") or blocks
    groups = threads // lanes
    stages = lanes.bit_length() - 1
    _, _, read_word = packed_loads()

    @T.macro
    def combine(acc, row, col, control):
        pair = T.call_extern(
            "uint32", "tensor_pack_half2", acc[row, col], acc[row, col + 1]
        )
        other = T.call_extern(
            "uint32", "__builtin_amdgcn_mov_dpp", pair, control, 15, 15, False
        )
        acc[row, col] += T.reinterpret("float16", T.cast(other, "uint16"))
        acc[row, col + 1] += T.reinterpret("float16", T.cast(other >> 16, "uint16"))

    @kernel
    def compute(
        packed: Tensor((16 * k // 4,), "uint32"),
        scales: Tensor((16 * blocks,), scale_dtype),
        w: Tensor((o * blocks * 18 // 4,), "uint32"),
    ) -> Tensor((16 * o,), out_dtype):
        out = output((16 * o,), out_dtype)
        with T.Kernel(T.ceildiv(o, groups * columns), threads=threads) as bx:
            tx = T.get_thread_binding()
            lane = tx * columns // width if interleaved else tx % lanes
            first = (
                bx * width + tx * columns % width
                if interleaved
                else (bx * groups + tx // lanes) * columns
            )
            total = T.alloc_local((16, columns), accumulation_dtype)
            coeff = T.alloc_local((columns, 8), "uint32")
            scale = T.alloc_local((columns,), "float16")
            for row in T.unroll(16):
                for col in T.unroll(columns):
                    total[row, col] = T.float32(0) if fp32_accumulate else T.float16(0)
            for tile in T.serial(T.ceildiv(blocks, lanes)):
                raw_block = tile * lanes + lane
                if padded:
                    valid = raw_block < blocks
                    block = T.min(raw_block, blocks - 1)
                else:
                    block = raw_block
                for col in T.unroll(columns):
                    logical = (
                        (bx * blocks + block) * width + tx * columns % width + col
                        if interleaved
                        else T.min(first + col, o - 1) * blocks + block
                    )
                    base = logical * 18
                    address = o * blocks * 16 + logical * 2 if planar else base
                    bits = w[address // 4] >> ((address % 4) * 8)
                    scale[col] = T.reinterpret("float16", T.cast(bits, "uint16"))
                    if padded:
                        scale[col] = T.if_then_else(valid, scale[col], T.float16(0))
                    for word in T.unroll(4):
                        raw = (
                            w[logical * 4 + word]
                            if planar
                            else read_word(w, base + 2 + 4 * word)
                        )
                        low = raw & T.uint32(0x0F0F0F0F)
                        high = (raw >> 4) & T.uint32(0x0F0F0F0F)
                        if correction:
                            coeff[col, word] = low
                            coeff[col, word + 4] = high
                        else:
                            coeff[col, word] = (low + T.uint32(0x78787878)) ^ T.uint32(
                                0x80808080
                            )
                            coeff[col, word + 4] = (
                                high + T.uint32(0x78787878)
                            ) ^ T.uint32(0x80808080)
                for row in T.unroll(16):
                    index = (block // stripe * 16 + row) * stripe + block % stripe
                    meta = scales[index] if correction else T.uint32(0)
                    for col in T.unroll(columns):
                        dot = T.alloc_var("int32")
                        dot = T.cast(meta, "int32") >> 16 if correction else 0
                        for word in T.unroll(8):
                            dot = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed[index * 8 + word],
                                coeff[col, word],
                                dot,
                                False,
                            )
                        # Q8 codes are clamped to [-127, 127], so the signed
                        # Q4_0 dot stays within INT16 without saturation.
                        narrow = T.cast(dot, "int16")
                        activation_scale = (
                            T.cast(scales[index], "float32")
                            if fp32_accumulate
                            else T.reinterpret("float16", T.cast(meta, "uint16"))
                            if correction
                            else scales[index]
                        )
                        if fp32_accumulate:
                            total[row, col] += (
                                T.cast(narrow, "float32")
                                * T.cast(activation_scale, "float32")
                            ) * T.cast(scale[col], "float32")
                        else:
                            total[row, col] += (
                                T.cast(narrow, "float16") * activation_scale
                            ) * scale[col]
            if width == 16 and not serial_reduction:
                sums = T.alloc_shared((16, lanes, width), accumulation_dtype)
                for row in T.unroll(16):
                    for col in T.unroll(columns):
                        sums[row, lane, tx * columns % width + col] = total[row, col]
                T.sync_threads()
                for stage in T.unroll(lanes.bit_length() - 1):
                    stride = lanes >> (stage + 1)
                    if lane < stride:
                        for row in T.unroll(16):
                            for col in T.unroll(columns):
                                sums[row, lane, tx * columns % width + col] += sums[
                                    row, lane + stride, tx * columns % width + col
                                ]
                    T.sync_threads()
                if lane == 0:
                    for row in T.unroll(16):
                        for col in T.unroll(columns):
                            out[row * o + bx * width + tx * columns % width + col] = (
                                T.cast(
                                    sums[row, 0, tx * columns % width + col],
                                    out_dtype,
                                )
                            )
            elif interleaved:
                sums = T.alloc_shared((16, lanes, width), "float16")
                for row in T.unroll(16):
                    for col in T.unroll(columns):
                        sums[row, lane, tx * columns % width + col] = total[row, col]
                T.sync_threads()
                for part in T.unroll(16 * columns // lanes):
                    row = part * (lanes // columns) + tx // width
                    result = T.alloc_var("float16")
                    result = T.float16(0)
                    for i in T.unroll(lanes):
                        result += sums[row, i, tx % width]
                    out[row * o + bx * width + tx % width] = T.cast(result, out_dtype)
            elif columns >= 2 and lanes <= 16:
                # Combine adjacent pairs, then quads, then mirrored 8/16-lane groups.
                for row in T.unroll(16):
                    for pair in T.unroll(columns // 2):
                        combine(total, row, 2 * pair, 0xB1)
                        combine(total, row, 2 * pair, 0x4E)
                        combine(total, row, 2 * pair, 0x141)
                        if lanes == 16:
                            combine(total, row, 2 * pair, 0x140)
            else:
                for step in T.unroll(stages):
                    for pair in T.unroll(8):
                        for col in T.unroll(columns):
                            row = pair * 2
                            bits = T.call_extern(
                                "uint32",
                                "tensor_pack_half2",
                                total[row, col],
                                total[row + 1, col],
                            )
                            other = T.call_extern(
                                "uint32",
                                "subgroupShuffleXor",
                                bits,
                                T.uint32((lanes // 2) >> step),
                            )
                            total[row, col] += T.reinterpret(
                                "float16", T.cast(other, "uint16")
                            )
                            total[row + 1, col] += T.reinterpret(
                                "float16", T.cast(other >> 16, "uint16")
                            )
            if not interleaved and lane == 0:
                for col in T.unroll(columns):
                    if first + col < o:
                        for row in T.unroll(16):
                            out[row * o + first + col] = T.cast(
                                total[row, col], out_dtype
                            )
        return out

    return compute


def q4_i8_rows_adaptive(spec, schedule):
    """Adaptive 2..16-row Q4_0 INT8 verification with shared weight tiles."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.packing import packed_loads

    k, o = spec.parameters["k"], spec.parameters["o"]
    rows = int(spec.parameters["r"])
    columns = int(schedule.get("wave_columns", 2))
    threads = int(schedule.get("wave_threads", 128))
    lanes = int(schedule.get("block_lanes", 16))
    width = spec.parameters.get("q4_interleave") or 1
    interleaved = width > 1
    out_dtype = spec.parameters.get("output_dtype", "float16")
    fp32_accumulate = bool(spec.parameters.get("fp32_accumulation", False))
    serial_reduction = bool(spec.parameters.get("serial_reduction", False))
    if not 2 <= rows <= 16:
        raise ValueError("adaptive Q4_0 verification requires 2..16 rows")
    if serial_reduction and fp32_accumulate:
        raise ValueError("serial reduction is only defined for FP16 accumulation")
    accumulation_dtype = "float32" if fp32_accumulate else "float16"
    if fp32_accumulate and width != 16:
        raise ValueError("FP32 accumulation is specialized for planar16 rows")
    if width != 16 or not fp32_accumulate or serial_reduction:
        raise ValueError("adaptive Q4_0 verification requires planar16 FP32 rows")
    if interleaved:
        if lanes not in (8, 16, 32, 48, 64) or columns not in (1, 2, 4, 8):
            raise ValueError("Interleaved Q4 requires 8–64 lanes and 1–8 columns")
        threads = width * lanes // columns
        if (16 * columns) % lanes:
            raise ValueError("Q4 reduction requires a whole output row per lane group")
    if lanes not in (8, 16, 32, 48, 64) or k % 32:
        raise ValueError("Q4_0 depth must cover whole lane groups")
    padded = interleaved and k % (32 * lanes) != 0
    if not interleaved and (lanes not in (8, 16, 32) or k % (32 * lanes)):
        raise ValueError("Q4_0 depth must cover whole lane groups")
    planar = spec.parameters.get("weight_layout") in (
        "planar",
        "planar8",
        "planar16",
    )
    correction = spec.parameters.get("q8_correction", False) and not fp32_accumulate
    scale_dtype = (
        "float32" if fp32_accumulate else "uint32" if correction else "float16"
    )
    blocks = k // 32
    stripe = spec.parameters.get("q8_stripe") or blocks
    groups = threads // lanes
    stages = lanes.bit_length() - 1
    _, _, read_word = packed_loads()

    @T.macro
    def combine(acc, row, col, control):
        pair = T.call_extern(
            "uint32", "tensor_pack_half2", acc[row, col], acc[row, col + 1]
        )
        other = T.call_extern(
            "uint32", "__builtin_amdgcn_mov_dpp", pair, control, 15, 15, False
        )
        acc[row, col] += T.reinterpret("float16", T.cast(other, "uint16"))
        acc[row, col + 1] += T.reinterpret("float16", T.cast(other >> 16, "uint16"))

    @kernel
    def compute(
        packed: Tensor((rows * k // 4,), "uint32"),
        scales: Tensor((rows * blocks,), scale_dtype),
        w: Tensor((o * blocks * 18 // 4,), "uint32"),
    ) -> Tensor((rows * o,), out_dtype):
        out = output((rows * o,), out_dtype)
        with T.Kernel(T.ceildiv(o, groups * columns), threads=threads) as bx:
            tx = T.get_thread_binding()
            lane = tx * columns // width if interleaved else tx % lanes
            first = (
                bx * width + tx * columns % width
                if interleaved
                else (bx * groups + tx // lanes) * columns
            )
            total = T.alloc_local((rows, columns), accumulation_dtype)
            coeff = T.alloc_local((columns, 8), "uint32")
            scale = T.alloc_local((columns,), "float16")
            for row in T.unroll(rows):
                for col in T.unroll(columns):
                    total[row, col] = T.float32(0) if fp32_accumulate else T.float16(0)
            for tile in T.serial(T.ceildiv(blocks, lanes)):
                raw_block = tile * lanes + lane
                if padded:
                    valid = raw_block < blocks
                    block = T.min(raw_block, blocks - 1)
                else:
                    block = raw_block
                for col in T.unroll(columns):
                    logical = (
                        (bx * blocks + block) * width + tx * columns % width + col
                        if interleaved
                        else T.min(first + col, o - 1) * blocks + block
                    )
                    base = logical * 18
                    address = o * blocks * 16 + logical * 2 if planar else base
                    bits = w[address // 4] >> ((address % 4) * 8)
                    scale[col] = T.reinterpret("float16", T.cast(bits, "uint16"))
                    if padded:
                        scale[col] = T.if_then_else(valid, scale[col], T.float16(0))
                    for word in T.unroll(4):
                        raw = (
                            w[logical * 4 + word]
                            if planar
                            else read_word(w, base + 2 + 4 * word)
                        )
                        low = raw & T.uint32(0x0F0F0F0F)
                        high = (raw >> 4) & T.uint32(0x0F0F0F0F)
                        if correction:
                            coeff[col, word] = low
                            coeff[col, word + 4] = high
                        else:
                            coeff[col, word] = (low + T.uint32(0x78787878)) ^ T.uint32(
                                0x80808080
                            )
                            coeff[col, word + 4] = (
                                high + T.uint32(0x78787878)
                            ) ^ T.uint32(0x80808080)
                for row in T.unroll(rows):
                    index = (block // stripe * rows + row) * stripe + block % stripe
                    meta = scales[index] if correction else T.uint32(0)
                    for col in T.unroll(columns):
                        dot = T.alloc_var("int32")
                        dot = T.cast(meta, "int32") >> 16 if correction else 0
                        for word in T.unroll(8):
                            dot = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed[index * 8 + word],
                                coeff[col, word],
                                dot,
                                False,
                            )
                        # Q8 codes are clamped to [-127, 127], so the signed
                        # Q4_0 dot stays within INT16 without saturation.
                        narrow = T.cast(dot, "int16")
                        activation_scale = (
                            T.cast(scales[index], "float32")
                            if fp32_accumulate
                            else T.reinterpret("float16", T.cast(meta, "uint16"))
                            if correction
                            else scales[index]
                        )
                        if fp32_accumulate:
                            total[row, col] += (
                                T.cast(narrow, "float32")
                                * T.cast(activation_scale, "float32")
                            ) * T.cast(scale[col], "float32")
                        else:
                            total[row, col] += (
                                T.cast(narrow, "float16") * activation_scale
                            ) * scale[col]
            if width == 16 and not serial_reduction:
                sums = T.alloc_shared((rows, lanes, width), accumulation_dtype)
                for row in T.unroll(rows):
                    for col in T.unroll(columns):
                        sums[row, lane, tx * columns % width + col] = total[row, col]
                T.sync_threads()
                for stage in T.unroll(lanes.bit_length() - 1):
                    stride = lanes >> (stage + 1)
                    if lane < stride:
                        for row in T.unroll(rows):
                            for col in T.unroll(columns):
                                sums[row, lane, tx * columns % width + col] += sums[
                                    row, lane + stride, tx * columns % width + col
                                ]
                    T.sync_threads()
                if lane == 0:
                    for row in T.unroll(rows):
                        for col in T.unroll(columns):
                            out[row * o + bx * width + tx * columns % width + col] = (
                                T.cast(
                                    sums[row, 0, tx * columns % width + col],
                                    out_dtype,
                                )
                            )
            elif interleaved:
                sums = T.alloc_shared((rows, lanes, width), "float16")
                for row in T.unroll(rows):
                    for col in T.unroll(columns):
                        sums[row, lane, tx * columns % width + col] = total[row, col]
                T.sync_threads()
                for part in T.unroll(16 * columns // lanes):
                    row = part * (lanes // columns) + tx // width
                    result = T.alloc_var("float16")
                    result = T.float16(0)
                    for i in T.unroll(lanes):
                        result += sums[row, i, tx % width]
                    out[row * o + bx * width + tx % width] = T.cast(result, out_dtype)
            elif columns >= 2 and lanes <= 16:
                # Combine adjacent pairs, then quads, then mirrored 8/16-lane groups.
                for row in T.unroll(rows):
                    for pair in T.unroll(columns // 2):
                        combine(total, row, 2 * pair, 0xB1)
                        combine(total, row, 2 * pair, 0x4E)
                        combine(total, row, 2 * pair, 0x141)
                        if lanes == 16:
                            combine(total, row, 2 * pair, 0x140)
            else:
                for step in T.unroll(stages):
                    for pair in T.unroll(8):
                        for col in T.unroll(columns):
                            row = pair * 2
                            bits = T.call_extern(
                                "uint32",
                                "tensor_pack_half2",
                                total[row, col],
                                total[row + 1, col],
                            )
                            other = T.call_extern(
                                "uint32",
                                "subgroupShuffleXor",
                                bits,
                                T.uint32((lanes // 2) >> step),
                            )
                            total[row, col] += T.reinterpret(
                                "float16", T.cast(other, "uint16")
                            )
                            total[row + 1, col] += T.reinterpret(
                                "float16", T.cast(other >> 16, "uint16")
                            )
            if not interleaved and lane == 0:
                for col in T.unroll(columns):
                    if first + col < o:
                        for row in T.unroll(rows):
                            out[row * o + first + col] = T.cast(
                                total[row, col], out_dtype
                            )
        return out

    return compute


def q4_i8_rows_residual(spec, schedule):
    """Two-plane Q8 residual Q4_0 rows: INT8 dots, INT32 accumulation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    k, o = spec.parameters["k"], spec.parameters["o"]
    fp32_accumulate = bool(spec.parameters.get("fp32_accumulation", False))
    fp32_scales = fp32_accumulate or bool(spec.parameters.get("fp32_scales", False))
    accumulation_dtype = "float32" if fp32_accumulate else "float16"
    scale_dtype = "float32" if fp32_scales else "uint32"
    layout_width = 16
    width = int(spec.parameters.get("residual_output_width", 16))
    if width not in (4, 8, 16):
        raise ValueError("residual output width must be 4, 8, or 16")
    columns = int(schedule.get("wave_columns", 2))
    lanes = int(schedule.get("block_lanes", 16))
    if width % columns:
        raise ValueError("residual output width must cover whole column groups")
    threads = width * lanes // columns
    groups = threads // lanes
    blocks = k // 32
    stripe = spec.parameters.get("q8_stripe") or blocks

    @kernel
    def compute(
        packed: Tensor((16 * k // 4,), "uint32"),
        scales: Tensor((16 * blocks,), scale_dtype),
        packed_residual: Tensor((16 * k // 4,), "uint32"),
        residual_scales: Tensor((16 * blocks,), scale_dtype),
        w: Tensor((o * blocks * 18 // 4,), "uint32"),
    ) -> Tensor((16 * o,), "float32"):
        out = output((16 * o,), "float32")
        with T.Kernel(T.ceildiv(o, groups * columns), threads=threads) as bx:
            tx = T.get_thread_binding()
            lane = tx * columns // width
            total = T.alloc_local((16, columns), accumulation_dtype)
            coeff = T.alloc_local((columns, 8), "uint32")
            scale = T.alloc_local((columns,), "float16")
            for row in T.unroll(16):
                for col in T.unroll(columns):
                    total[row, col] = T.float32(0) if fp32_accumulate else T.float16(0)
            for tile in T.serial(T.ceildiv(blocks, lanes)):
                block = tile * lanes + lane
                for col in T.unroll(columns):
                    logical = (
                        (bx * blocks + block) * layout_width
                        + tx * columns % width
                        + col
                    )
                    address = o * blocks * 16 + logical * 2
                    bits = w[address // 4] >> ((address % 4) * 8)
                    scale[col] = T.reinterpret("float16", T.cast(bits, "uint16"))
                    for word in T.unroll(4):
                        raw = w[logical * 4 + word]
                        low = raw & T.uint32(0x0F0F0F0F)
                        high = (raw >> 4) & T.uint32(0x0F0F0F0F)
                        if fp32_accumulate:
                            coeff[col, word] = (low + T.uint32(0x78787878)) ^ T.uint32(
                                0x80808080
                            )
                            coeff[col, word + 4] = (
                                high + T.uint32(0x78787878)
                            ) ^ T.uint32(0x80808080)
                        else:
                            coeff[col, word] = low
                            coeff[col, word + 4] = high
                for row in T.unroll(16):
                    index = (block // stripe * 16 + row) * stripe + block % stripe
                    meta0 = scales[index]
                    meta1 = residual_scales[index]
                    if fp32_scales:
                        scale0 = scales[index]
                        scale1 = residual_scales[index]
                    else:
                        scale0 = T.reinterpret("float16", T.cast(meta0, "uint16"))
                        scale1 = T.reinterpret("float16", T.cast(meta1, "uint16"))
                    for col in T.unroll(columns):
                        dot0 = T.alloc_var("int32")
                        dot1 = T.alloc_var("int32")
                        dot0 = 0 if fp32_scales else T.cast(meta0, "int32") >> 16
                        dot1 = 0 if fp32_scales else T.cast(meta1, "int32") >> 16
                        for word in T.unroll(8):
                            dot0 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed[index * 8 + word],
                                coeff[col, word],
                                dot0,
                                False,
                            )
                            dot1 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed_residual[index * 8 + word],
                                coeff[col, word],
                                dot1,
                                False,
                            )
                        if fp32_accumulate:
                            first = T.cast(dot0, "float32")
                            second = T.cast(dot1, "float32")
                            total[row, col] += (
                                first * scale0 + second * scale1
                            ) * T.cast(scale[col], "float32")
                        else:
                            first = T.cast(T.cast(dot0, "int16"), "float16")
                            second = T.cast(T.cast(dot1, "int16"), "float16")
                            if fp32_scales:
                                scale0 = T.cast(scale0, "float16")
                                scale1 = T.cast(scale1, "float16")
                            total[row, col] += (
                                first * scale0 + second * scale1
                            ) * scale[col]
            sums = T.alloc_shared((16, lanes, width), accumulation_dtype)
            for row in T.unroll(16):
                for col in T.unroll(columns):
                    sums[row, lane, tx * columns % width + col] = total[row, col]
            T.sync_threads()
            for stage in T.unroll(lanes.bit_length() - 1):
                stride = lanes >> (stage + 1)
                if lane < stride:
                    for row in T.unroll(16):
                        for col in T.unroll(columns):
                            sums[row, lane, tx * columns % width + col] += sums[
                                row, lane + stride, tx * columns % width + col
                            ]
                T.sync_threads()
            if lane == 0:
                for row in T.unroll(16):
                    for col in T.unroll(columns):
                        out[row * o + bx * width + tx * columns % width + col] = T.cast(
                            sums[row, 0, tx * columns % width + col], "float32"
                        )
        return out

    return compute


def q6_k_i8_rows(spec, schedule):
    """Raw Q6_K vocabulary projection: 16 INT8 rows, INT32 dots, FP16 update."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.packing import packed_loads

    k, o = spec.parameters["k"], spec.parameters["o"]
    blocks = k // 256
    lanes = 32
    out_dtype = spec.parameters.get("output_dtype", "float16")
    interleaved = spec.parameters.get("q6_interleave") == 32
    _, _, word = packed_loads()

    @T.macro
    def byte(w, address):
        return w[address // 4] >> (address % 4 * 8) & T.uint32(255)

    @T.macro
    def half(w, address):
        bits = w[address // 4] >> (address % 4 * 8) & T.uint32(65535)
        return T.reinterpret("float16", T.cast(bits, "uint16"))

    @kernel
    def compute(
        packed: Tensor((16 * k // 4,), "uint32"),
        scales: Tensor((16 * (k // 32),), "uint32"),
        w: Tensor((o * blocks * (212 if interleaved else 210) + 3) // 4, "uint32"),
    ) -> Tensor((16 * o,), out_dtype):
        out = output((16 * o,), out_dtype)
        with T.Kernel(T.ceildiv(o, lanes), threads=lanes) as bx:
            tx = T.get_thread_binding()
            channel = bx * lanes + tx
            totals = T.alloc_shared((lanes, 16), "float16")
            coeffs = T.alloc_shared((53, lanes), "uint32")
            quant = T.alloc_shared((8, lanes), "uint32")
            for row in T.serial(16):
                totals[tx, row] = T.float16(0)
            for superblock in T.serial(blocks):
                if interleaved:
                    group_base = (bx * blocks + superblock) * 32 * 212
                    for j in T.unroll(53):
                        coeffs[j, tx] = w[group_base // 4 + tx * 53 + j]
                else:
                    base = (channel * blocks + superblock) * 210
                    for j in T.unroll(53):
                        coeffs[j, tx] = word(w, base + j * 4)
                T.sync_threads()
                d = T.reinterpret("float16", T.cast(coeffs[52, tx], "uint16"))
                for group in T.unroll(8):
                    half_index = group // 4
                    sub = group % 4
                    for word_index in T.unroll(8):
                        low_word = coeffs[
                            half_index * 16 + (sub % 2) * 8 + word_index, tx
                        ]
                        high_word = coeffs[32 + half_index * 8 + word_index, tx]
                        low = (low_word >> (4 * (sub // 2))) & T.uint32(0x0F0F0F0F)
                        high = (high_word >> (2 * sub)) & T.uint32(0x03030303)
                        q = low | (high << 4)
                        quant[word_index, tx] = (q + T.uint32(0x60606060)) ^ T.uint32(
                            0x80808080
                        )
                    for row in T.unroll(16):
                        meta = scales[(row * (k // 32)) + superblock * 8 + group]
                        activation_scale = T.reinterpret(
                            "float16", T.cast(meta, "uint16")
                        )
                        part0 = T.alloc_var("float16")
                        part1 = T.alloc_var("float16")
                        part0 = T.float16(0)
                        part1 = T.float16(0)
                        for pair in T.unroll(2):
                            dot0 = T.alloc_var("int32")
                            dot1 = T.alloc_var("int32")
                            dot0 = 0
                            dot1 = 0
                            for word_index in T.unroll(2):
                                dot0 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot0,
                                    False,
                                )
                                dot1 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot1,
                                    False,
                                )
                            first = T.cast(T.cast(dot0, "int16"), "float16") + T.cast(
                                T.cast(dot1, "int16"), "float16"
                            )
                            scale_index = half_index * 8 + sub * 2 + pair
                            scale_value = T.cast(
                                T.cast(
                                    (
                                        coeffs[48 + scale_index // 4, tx]
                                        >> ((scale_index % 4) * 8)
                                    )
                                    & T.uint32(255),
                                    "int8",
                                ),
                                "float16",
                            )
                            if pair == 0:
                                part0 = first * activation_scale * (d * scale_value)
                            else:
                                part1 = first * activation_scale * (d * scale_value)
                        totals[tx, row] += part0 + part1
            for row in T.unroll(16):
                out[row * o + channel] = T.cast(totals[tx, row], out_dtype)
        return out

    return compute


def q6_k_i8_rows_residual(spec, schedule):
    """Raw Q6_K vocabulary projection: 16 INT8 rows, INT32 dots, FP16 update."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.packing import packed_loads

    k, o = spec.parameters["k"], spec.parameters["o"]
    blocks = k // 256
    lanes = 32
    out_dtype = spec.parameters.get("output_dtype", "float16")
    interleaved = spec.parameters.get("q6_interleave") == 32
    _, _, word = packed_loads()

    @T.macro
    def byte(w, address):
        return w[address // 4] >> (address % 4 * 8) & T.uint32(255)

    @T.macro
    def half(w, address):
        bits = w[address // 4] >> (address % 4 * 8) & T.uint32(65535)
        return T.reinterpret("float16", T.cast(bits, "uint16"))

    @kernel
    def compute(
        packed: Tensor((16 * k // 4,), "uint32"),
        scales: Tensor((16 * (k // 32),), "uint32"),
        packed_residual: Tensor((16 * k // 4,), "uint32"),
        residual_scales: Tensor((16 * (k // 32),), "uint32"),
        w: Tensor((o * blocks * (212 if interleaved else 210) + 3) // 4, "uint32"),
    ) -> Tensor((16 * o,), out_dtype):
        out = output((16 * o,), out_dtype)
        with T.Kernel(T.ceildiv(o, lanes), threads=lanes) as bx:
            tx = T.get_thread_binding()
            channel = bx * lanes + tx
            totals = T.alloc_shared((lanes, 16), "float16")
            coeffs = T.alloc_shared((53, lanes), "uint32")
            quant = T.alloc_shared((8, lanes), "uint32")
            for row in T.serial(16):
                totals[tx, row] = T.float16(0)
            for superblock in T.serial(blocks):
                if interleaved:
                    group_base = (bx * blocks + superblock) * 32 * 212
                    for j in T.unroll(53):
                        coeffs[j, tx] = w[group_base // 4 + tx * 53 + j]
                else:
                    base = (channel * blocks + superblock) * 210
                    for j in T.unroll(53):
                        coeffs[j, tx] = word(w, base + j * 4)
                T.sync_threads()
                d = T.reinterpret("float16", T.cast(coeffs[52, tx], "uint16"))
                for group in T.unroll(8):
                    half_index = group // 4
                    sub = group % 4
                    for word_index in T.unroll(8):
                        low_word = coeffs[
                            half_index * 16 + (sub % 2) * 8 + word_index, tx
                        ]
                        high_word = coeffs[32 + half_index * 8 + word_index, tx]
                        low = (low_word >> (4 * (sub // 2))) & T.uint32(0x0F0F0F0F)
                        high = (high_word >> (2 * sub)) & T.uint32(0x03030303)
                        q = low | (high << 4)
                        quant[word_index, tx] = (q + T.uint32(0x60606060)) ^ T.uint32(
                            0x80808080
                        )
                    for row in T.unroll(16):
                        meta = scales[(row * (k // 32)) + superblock * 8 + group]
                        residual_meta = residual_scales[
                            (row * (k // 32)) + superblock * 8 + group
                        ]
                        activation_scale = T.reinterpret(
                            "float16", T.cast(meta, "uint16")
                        )
                        residual_scale = T.reinterpret(
                            "float16", T.cast(residual_meta, "uint16")
                        )
                        part0 = T.alloc_var("float16")
                        part1 = T.alloc_var("float16")
                        part0 = T.float16(0)
                        part1 = T.float16(0)
                        for pair in T.unroll(2):
                            dot0 = T.alloc_var("int32")
                            dot1 = T.alloc_var("int32")
                            scale_index = half_index * 8 + sub * 2 + pair
                            scale_value = T.cast(
                                T.cast(
                                    (
                                        coeffs[48 + scale_index // 4, tx]
                                        >> ((scale_index % 4) * 8)
                                    )
                                    & T.uint32(255),
                                    "int8",
                                ),
                                "float16",
                            )
                            dot0 = 0
                            dot1 = 0
                            for word_index in T.unroll(2):
                                dot0 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot0,
                                    False,
                                )
                                dot1 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot1,
                                    False,
                                )
                            first = T.cast(T.cast(dot0, "int16"), "float16") + T.cast(
                                T.cast(dot1, "int16"), "float16"
                            )
                            if pair == 0:
                                part0 = first * activation_scale * (d * scale_value)
                            else:
                                part1 = first * activation_scale * (d * scale_value)
                            dot0 = 0
                            dot1 = 0
                            for word_index in T.unroll(2):
                                dot0 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot0,
                                    False,
                                )
                                dot1 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot1,
                                    False,
                                )
                            first = T.cast(T.cast(dot0, "int16"), "float16") + T.cast(
                                T.cast(dot1, "int16"), "float16"
                            )
                            if pair == 0:
                                part0 += first * residual_scale * (d * scale_value)
                            else:
                                part1 += first * residual_scale * (d * scale_value)
                        totals[tx, row] += part0 + part1
            for row in T.unroll(16):
                out[row * o + channel] = T.cast(totals[tx, row], out_dtype)
        return out

    return compute


def q6_k_i8_rows_residual_fp32(spec, schedule):
    """Two-plane Q8 residual Q6_K rows: INT8 dots, FP32 accumulation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.packing import packed_loads

    k, o = spec.parameters["k"], spec.parameters["o"]
    rows = int(spec.parameters["r"])
    if not 2 <= rows <= 16:
        raise ValueError("FP32 residual Q6_K verification requires 2..16 rows")
    if spec.parameters.get("q6_interleave") != 32:
        raise ValueError("FP32 residual Q6_K requires the interleaved head layout")
    blocks = k // 256
    lanes = 32
    fp32_scales = bool(spec.parameters.get("fp32_scales", False)) or bool(
        spec.parameters.get("fp32_accumulation", False)
    )
    scale_dtype = "float32" if fp32_scales else "uint32"
    _, _, word = packed_loads()

    @T.macro
    def half(w, address):
        bits = w[address // 4] >> (address % 4 * 8) & T.uint32(65535)
        return T.reinterpret("float16", T.cast(bits, "uint16"))

    @kernel
    def compute(
        packed: Tensor((rows * k // 4,), "uint32"),
        scales: Tensor((rows * (k // 32),), scale_dtype),
        packed_residual: Tensor((rows * k // 4,), "uint32"),
        residual_scales: Tensor((rows * (k // 32),), scale_dtype),
        w: Tensor((o * blocks * 212 + 3) // 4, "uint32"),
    ) -> Tensor((rows * o,), "float32"):
        out = output((rows * o,), "float32")
        with T.Kernel(T.ceildiv(o, lanes), threads=lanes) as bx:
            tx = T.get_thread_binding()
            channel = bx * lanes + tx
            totals = T.alloc_local((rows,), "float32")
            coeffs = T.alloc_shared((53, lanes), "uint32")
            quant = T.alloc_shared((8, lanes), "uint32")
            for row in T.serial(rows):
                totals[row] = 0.0
            for superblock in T.serial(blocks):
                group_base = (bx * blocks + superblock) * 32 * 212
                for j in T.unroll(53):
                    coeffs[j, tx] = w[group_base // 4 + tx * 53 + j]
                T.sync_threads()
                d = T.reinterpret("float16", T.cast(coeffs[52, tx], "uint16"))
                for group in T.unroll(8):
                    half_index = group // 4
                    sub = group % 4
                    for word_index in T.unroll(8):
                        low_word = coeffs[
                            half_index * 16 + (sub % 2) * 8 + word_index, tx
                        ]
                        high_word = coeffs[32 + half_index * 8 + word_index, tx]
                        low = (low_word >> (4 * (sub // 2))) & T.uint32(0x0F0F0F0F)
                        high = (high_word >> (2 * sub)) & T.uint32(0x03030303)
                        q = low | (high << 4)
                        quant[word_index, tx] = (q + T.uint32(0x60606060)) ^ T.uint32(
                            0x80808080
                        )
                    for row in T.unroll(rows):
                        index = (row * (k // 32)) + superblock * 8 + group
                        if fp32_scales:
                            scale0 = scales[index]
                            scale1 = residual_scales[index]
                        else:
                            scale0 = T.reinterpret(
                                "float16", T.cast(scales[index], "uint16")
                            )
                            scale1 = T.reinterpret(
                                "float16", T.cast(residual_scales[index], "uint16")
                            )
                        for pair in T.unroll(2):
                            dot0 = T.alloc_var("int32")
                            dot1 = T.alloc_var("int32")
                            dot2 = T.alloc_var("int32")
                            dot3 = T.alloc_var("int32")
                            dot0 = 0
                            dot1 = 0
                            dot2 = 0
                            dot3 = 0
                            for word_index in T.unroll(2):
                                dot0 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot0,
                                    False,
                                )
                                dot1 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot1,
                                    False,
                                )
                                dot2 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot2,
                                    False,
                                )
                                dot3 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot3,
                                    False,
                                )
                            scale_index = half_index * 8 + sub * 2 + pair
                            scale_value = T.cast(
                                T.cast(
                                    (
                                        coeffs[48 + scale_index // 4, tx]
                                        >> ((scale_index % 4) * 8)
                                    )
                                    & T.uint32(255),
                                    "int8",
                                ),
                                "float32",
                            )
                            totals[row] += (
                                T.cast(dot0 + dot1, "float32")
                                * T.cast(scale0, "float32")
                                + T.cast(dot2 + dot3, "float32")
                                * T.cast(scale1, "float32")
                            ) * (T.cast(d, "float32") * scale_value)
            for row in T.unroll(rows):
                out[row * o + channel] = totals[row]
        return out

    return compute


def q6_k_i8_rows_residual3_fp32(spec, schedule):
    """Three-plane Q8 residual Q6_K rows: INT8 dots, FP32 accumulation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    k, o = spec.parameters["k"], spec.parameters["o"]
    rows = int(spec.parameters["r"])
    if not 2 <= rows <= 16:
        raise ValueError("three-plane residual Q6_K requires 2..16 rows")
    if spec.parameters.get("q6_interleave") != 32:
        raise ValueError("three-plane residual Q6_K requires interleaved head layout")
    if not spec.parameters.get("fp32_accumulation", False):
        raise ValueError("three-plane residual Q6_K requires FP32 accumulation")
    blocks = k // 256
    lanes = 32

    @T.macro
    def half(w, address):
        bits = w[address // 4] >> (address % 4 * 8) & T.uint32(65535)
        return T.reinterpret("float16", T.cast(bits, "uint16"))

    @kernel
    def compute(
        packed: Tensor((rows * k // 4,), "uint32"),
        scales: Tensor((rows * (k // 32),), "float32"),
        packed_residual: Tensor((rows * k // 4,), "uint32"),
        residual_scales: Tensor((rows * (k // 32),), "float32"),
        packed_residual2: Tensor((rows * k // 4,), "uint32"),
        residual2_scales: Tensor((rows * (k // 32),), "float32"),
        w: Tensor((o * blocks * 212 + 3) // 4, "uint32"),
    ) -> Tensor((rows * o,), "float32"):
        out = output((rows * o,), "float32")
        with T.Kernel(T.ceildiv(o, lanes), threads=lanes) as bx:
            tx = T.get_thread_binding()
            channel = bx * lanes + tx
            totals = T.alloc_local((rows,), "float32")
            coeffs = T.alloc_shared((53, lanes), "uint32")
            quant = T.alloc_shared((8, lanes), "uint32")
            for row in T.serial(rows):
                totals[row] = 0.0
            for superblock in T.serial(blocks):
                group_base = (bx * blocks + superblock) * 32 * 212
                for j in T.unroll(53):
                    coeffs[j, tx] = w[group_base // 4 + tx * 53 + j]
                T.sync_threads()
                d = T.reinterpret("float16", T.cast(coeffs[52, tx], "uint16"))
                for group in T.unroll(8):
                    half_index = group // 4
                    sub = group % 4
                    for word_index in T.unroll(8):
                        low_word = coeffs[
                            half_index * 16 + (sub % 2) * 8 + word_index, tx
                        ]
                        high_word = coeffs[32 + half_index * 8 + word_index, tx]
                        low = (low_word >> (4 * (sub // 2))) & T.uint32(0x0F0F0F0F)
                        high = (high_word >> (2 * sub)) & T.uint32(0x03030303)
                        q = low | (high << 4)
                        quant[word_index, tx] = (q + T.uint32(0x60606060)) ^ T.uint32(
                            0x80808080
                        )
                    for row in T.unroll(rows):
                        index = (row * (k // 32)) + superblock * 8 + group
                        scale0 = scales[index]
                        scale1 = residual_scales[index]
                        scale2 = residual2_scales[index]
                        for pair in T.unroll(2):
                            dot0 = T.alloc_var("int32")
                            dot1 = T.alloc_var("int32")
                            dot2 = T.alloc_var("int32")
                            dot3 = T.alloc_var("int32")
                            dot4 = T.alloc_var("int32")
                            dot5 = T.alloc_var("int32")
                            dot0 = 0
                            dot1 = 0
                            dot2 = 0
                            dot3 = 0
                            dot4 = 0
                            dot5 = 0
                            for word_index in T.unroll(2):
                                dot0 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot0,
                                    False,
                                )
                                dot1 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot1,
                                    False,
                                )
                                dot2 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot2,
                                    False,
                                )
                                dot3 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot3,
                                    False,
                                )
                                dot4 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual2[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot4,
                                    False,
                                )
                                dot5 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed_residual2[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot5,
                                    False,
                                )
                            scale_index = half_index * 8 + sub * 2 + pair
                            scale_value = T.cast(
                                T.cast(
                                    (
                                        coeffs[48 + scale_index // 4, tx]
                                        >> ((scale_index % 4) * 8)
                                    )
                                    & T.uint32(255),
                                    "int8",
                                ),
                                "float32",
                            )
                            totals[row] += (
                                T.cast(dot0 + dot1, "float32")
                                * T.cast(scale0, "float32")
                                + T.cast(dot2 + dot3, "float32")
                                * T.cast(scale1, "float32")
                                + T.cast(dot4 + dot5, "float32")
                                * T.cast(scale2, "float32")
                            ) * (T.cast(d, "float32") * scale_value)
            for row in T.unroll(rows):
                out[row * o + channel] = totals[row]
        return out

    return compute


def q6_k_i8_rows_adaptive(spec, schedule):
    """Raw Q6_K vocabulary projection for adaptive 2..16-row verification."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.packing import packed_loads

    k, o = spec.parameters["k"], spec.parameters["o"]
    rows = int(spec.parameters["r"])
    if not 2 <= rows <= 16:
        raise ValueError("adaptive Q6_K verification requires 2..16 rows")
    blocks = k // 256
    lanes = 32
    out_dtype = spec.parameters.get("output_dtype", "float16")
    interleaved = spec.parameters.get("q6_interleave") == 32
    _, _, word = packed_loads()

    @T.macro
    def byte(w, address):
        return w[address // 4] >> (address % 4 * 8) & T.uint32(255)

    @T.macro
    def half(w, address):
        bits = w[address // 4] >> (address % 4 * 8) & T.uint32(65535)
        return T.reinterpret("float16", T.cast(bits, "uint16"))

    @kernel
    def compute(
        packed: Tensor((rows * k // 4,), "uint32"),
        scales: Tensor((rows * (k // 32),), "uint32"),
        w: Tensor((o * blocks * (212 if interleaved else 210) + 3) // 4, "uint32"),
    ) -> Tensor((rows * o,), out_dtype):
        out = output((rows * o,), out_dtype)
        with T.Kernel(T.ceildiv(o, lanes), threads=lanes) as bx:
            tx = T.get_thread_binding()
            channel = bx * lanes + tx
            totals = T.alloc_shared((lanes, rows), "float16")
            coeffs = T.alloc_shared((53, lanes), "uint32")
            quant = T.alloc_shared((8, lanes), "uint32")
            for row in T.serial(rows):
                totals[tx, row] = T.float16(0)
            for superblock in T.serial(blocks):
                if interleaved:
                    group_base = (bx * blocks + superblock) * 32 * 212
                    for j in T.unroll(53):
                        coeffs[j, tx] = w[group_base // 4 + tx * 53 + j]
                else:
                    base = (channel * blocks + superblock) * 210
                    for j in T.unroll(53):
                        coeffs[j, tx] = word(w, base + j * 4)
                T.sync_threads()
                d = T.reinterpret("float16", T.cast(coeffs[52, tx], "uint16"))
                for group in T.unroll(8):
                    half_index = group // 4
                    sub = group % 4
                    for word_index in T.unroll(8):
                        low_word = coeffs[
                            half_index * 16 + (sub % 2) * 8 + word_index, tx
                        ]
                        high_word = coeffs[32 + half_index * 8 + word_index, tx]
                        low = (low_word >> (4 * (sub // 2))) & T.uint32(0x0F0F0F0F)
                        high = (high_word >> (2 * sub)) & T.uint32(0x03030303)
                        q = low | (high << 4)
                        quant[word_index, tx] = (q + T.uint32(0x60606060)) ^ T.uint32(
                            0x80808080
                        )
                    for row in T.unroll(rows):
                        meta = scales[(row * (k // 32)) + superblock * 8 + group]
                        activation_scale = T.reinterpret(
                            "float16", T.cast(meta, "uint16")
                        )
                        part0 = T.alloc_var("float16")
                        part1 = T.alloc_var("float16")
                        part0 = T.float16(0)
                        part1 = T.float16(0)
                        for pair in T.unroll(2):
                            dot0 = T.alloc_var("int32")
                            dot1 = T.alloc_var("int32")
                            dot0 = 0
                            dot1 = 0
                            for word_index in T.unroll(2):
                                dot0 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + word_index
                                    ],
                                    quant[pair * 4 + word_index, tx],
                                    dot0,
                                    False,
                                )
                                dot1 = T.call_extern(
                                    "int32",
                                    "__builtin_amdgcn_sdot4",
                                    packed[
                                        (row * (k // 32) + superblock * 8 + group) * 8
                                        + pair * 4
                                        + 2
                                        + word_index
                                    ],
                                    quant[pair * 4 + 2 + word_index, tx],
                                    dot1,
                                    False,
                                )
                            first = T.cast(T.cast(dot0, "int16"), "float16") + T.cast(
                                T.cast(dot1, "int16"), "float16"
                            )
                            scale_index = half_index * 8 + sub * 2 + pair
                            scale_value = T.cast(
                                T.cast(
                                    (
                                        coeffs[48 + scale_index // 4, tx]
                                        >> ((scale_index % 4) * 8)
                                    )
                                    & T.uint32(255),
                                    "int8",
                                ),
                                "float16",
                            )
                            if pair == 0:
                                part0 = first * activation_scale * (d * scale_value)
                            else:
                                part1 = first * activation_scale * (d * scale_value)
                        totals[tx, row] += part0 + part1
            for row in T.unroll(rows):
                out[row * o + channel] = T.cast(totals[tx, row], out_dtype)
        return out

    return compute


def q4_i8_rows_residual_adaptive(spec, schedule):
    """Two-plane Q8 residual Q4_0 rows for adaptive 2..16-row verification."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    k, o = spec.parameters["k"], spec.parameters["o"]
    rows = int(spec.parameters["r"])
    if not 2 <= rows <= 16:
        raise ValueError("adaptive residual verification requires 2..16 rows")
    fp32_accumulate = bool(spec.parameters.get("fp32_accumulation", False))
    fp32_scales = fp32_accumulate or bool(spec.parameters.get("fp32_scales", False))
    accumulation_dtype = "float32" if fp32_accumulate else "float16"
    scale_dtype = "float32" if fp32_scales else "uint32"
    layout_width = 16
    width = int(spec.parameters.get("residual_output_width", 16))
    if width not in (4, 8, 16):
        raise ValueError("residual output width must be 4, 8, or 16")
    columns = int(schedule.get("wave_columns", 2))
    lanes = int(schedule.get("block_lanes", 16))
    if width % columns:
        raise ValueError("residual output width must cover whole column groups")
    threads = width * lanes // columns
    groups = threads // lanes
    blocks = k // 32
    stripe = spec.parameters.get("q8_stripe") or blocks

    @kernel
    def compute(
        packed: Tensor((rows * k // 4,), "uint32"),
        scales: Tensor((rows * blocks,), scale_dtype),
        packed_residual: Tensor((rows * k // 4,), "uint32"),
        residual_scales: Tensor((rows * blocks,), scale_dtype),
        w: Tensor((o * blocks * 18 // 4,), "uint32"),
    ) -> Tensor((rows * o,), "float32"):
        out = output((rows * o,), "float32")
        with T.Kernel(T.ceildiv(o, groups * columns), threads=threads) as bx:
            tx = T.get_thread_binding()
            lane = tx * columns // width
            total = T.alloc_local((rows, columns), accumulation_dtype)
            coeff = T.alloc_local((columns, 8), "uint32")
            scale = T.alloc_local((columns,), "float16")
            for row in T.unroll(rows):
                for col in T.unroll(columns):
                    total[row, col] = T.float32(0) if fp32_accumulate else T.float16(0)
            for tile in T.serial(T.ceildiv(blocks, lanes)):
                block = tile * lanes + lane
                for col in T.unroll(columns):
                    logical = (
                        (bx * blocks + block) * layout_width
                        + tx * columns % width
                        + col
                    )
                    address = o * blocks * 16 + logical * 2
                    bits = w[address // 4] >> ((address % 4) * 8)
                    scale[col] = T.reinterpret("float16", T.cast(bits, "uint16"))
                    for word in T.unroll(4):
                        raw = w[logical * 4 + word]
                        low = raw & T.uint32(0x0F0F0F0F)
                        high = (raw >> 4) & T.uint32(0x0F0F0F0F)
                        if fp32_accumulate:
                            coeff[col, word] = (low + T.uint32(0x78787878)) ^ T.uint32(
                                0x80808080
                            )
                            coeff[col, word + 4] = (
                                high + T.uint32(0x78787878)
                            ) ^ T.uint32(0x80808080)
                        else:
                            coeff[col, word] = low
                            coeff[col, word + 4] = high
                for row in T.unroll(rows):
                    index = (block // stripe * rows + row) * stripe + block % stripe
                    meta0 = scales[index]
                    meta1 = residual_scales[index]
                    if fp32_scales:
                        scale0 = scales[index]
                        scale1 = residual_scales[index]
                    else:
                        scale0 = T.reinterpret("float16", T.cast(meta0, "uint16"))
                        scale1 = T.reinterpret("float16", T.cast(meta1, "uint16"))
                    for col in T.unroll(columns):
                        dot0 = T.alloc_var("int32")
                        dot1 = T.alloc_var("int32")
                        dot0 = 0 if fp32_scales else T.cast(meta0, "int32") >> 16
                        dot1 = 0 if fp32_scales else T.cast(meta1, "int32") >> 16
                        for word in T.unroll(8):
                            dot0 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed[index * 8 + word],
                                coeff[col, word],
                                dot0,
                                False,
                            )
                            dot1 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed_residual[index * 8 + word],
                                coeff[col, word],
                                dot1,
                                False,
                            )
                        if fp32_accumulate:
                            first = T.cast(dot0, "float32")
                            second = T.cast(dot1, "float32")
                            total[row, col] += (
                                first * scale0 + second * scale1
                            ) * T.cast(scale[col], "float32")
                        else:
                            first = T.cast(T.cast(dot0, "int16"), "float16")
                            second = T.cast(T.cast(dot1, "int16"), "float16")
                            if fp32_scales:
                                scale0 = T.cast(scale0, "float16")
                                scale1 = T.cast(scale1, "float16")
                            total[row, col] += (
                                first * scale0 + second * scale1
                            ) * scale[col]
            sums = T.alloc_shared((rows, lanes, width), accumulation_dtype)
            for row in T.unroll(rows):
                for col in T.unroll(columns):
                    sums[row, lane, tx * columns % width + col] = total[row, col]
            T.sync_threads()
            for stage in T.unroll(lanes.bit_length() - 1):
                stride = lanes >> (stage + 1)
                if lane < stride:
                    for row in T.unroll(rows):
                        for col in T.unroll(columns):
                            sums[row, lane, tx * columns % width + col] += sums[
                                row, lane + stride, tx * columns % width + col
                            ]
                T.sync_threads()
            if lane == 0:
                for row in T.unroll(rows):
                    for col in T.unroll(columns):
                        out[row * o + bx * width + tx * columns % width + col] = T.cast(
                            sums[row, 0, tx * columns % width + col], "float32"
                        )
        return out

    return compute


def q4_i8_rows_residual3_adaptive(spec, schedule):
    """Three-plane Q8 residual Q4_0 rows: INT8 dots, FP32 accumulation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    k, o = spec.parameters["k"], spec.parameters["o"]
    rows = int(spec.parameters["r"])
    if not 2 <= rows <= 16:
        raise ValueError("three-plane residual verification requires 2..16 rows")
    if not spec.parameters.get("fp32_accumulation", False):
        raise ValueError("three-plane residual verification requires FP32 accumulation")
    layout_width = 16
    width = int(spec.parameters.get("residual_output_width", 16))
    if width not in (4, 8, 16):
        raise ValueError("residual output width must be 4, 8, or 16")
    columns = int(schedule.get("wave_columns", 2))
    lanes = int(schedule.get("block_lanes", 16))
    if width % columns:
        raise ValueError("residual output width must cover whole column groups")
    threads = width * lanes // columns
    groups = threads // lanes
    blocks = k // 32
    stripe = spec.parameters.get("q8_stripe") or blocks

    @kernel
    def compute(
        packed: Tensor((rows * k // 4,), "uint32"),
        scales: Tensor((rows * blocks,), "float32"),
        packed_residual: Tensor((rows * k // 4,), "uint32"),
        residual_scales: Tensor((rows * blocks,), "float32"),
        packed_residual2: Tensor((rows * k // 4,), "uint32"),
        residual2_scales: Tensor((rows * blocks,), "float32"),
        w: Tensor((o * blocks * 18 // 4,), "uint32"),
    ) -> Tensor((rows * o,), "float32"):
        out = output((rows * o,), "float32")
        with T.Kernel(T.ceildiv(o, groups * columns), threads=threads) as bx:
            tx = T.get_thread_binding()
            lane = tx * columns // width
            total = T.alloc_local((rows, columns), "float32")
            coeff = T.alloc_local((columns, 8), "uint32")
            scale = T.alloc_local((columns,), "float16")
            for row in T.unroll(rows):
                for col in T.unroll(columns):
                    total[row, col] = T.float32(0)
            for tile in T.serial(T.ceildiv(blocks, lanes)):
                block = tile * lanes + lane
                for col in T.unroll(columns):
                    logical = (
                        (bx * blocks + block) * layout_width
                        + tx * columns % width
                        + col
                    )
                    address = o * blocks * 16 + logical * 2
                    bits = w[address // 4] >> ((address % 4) * 8)
                    scale[col] = T.reinterpret("float16", T.cast(bits, "uint16"))
                    for word in T.unroll(4):
                        raw = w[logical * 4 + word]
                        low = raw & T.uint32(0x0F0F0F0F)
                        high = (raw >> 4) & T.uint32(0x0F0F0F0F)
                        coeff[col, word] = (low + T.uint32(0x78787878)) ^ T.uint32(
                            0x80808080
                        )
                        coeff[col, word + 4] = (high + T.uint32(0x78787878)) ^ T.uint32(
                            0x80808080
                        )
                for row in T.unroll(rows):
                    index = (block // stripe * rows + row) * stripe + block % stripe
                    scale0 = scales[index]
                    scale1 = residual_scales[index]
                    scale2 = residual2_scales[index]
                    for col in T.unroll(columns):
                        dot0 = T.alloc_var("int32")
                        dot1 = T.alloc_var("int32")
                        dot2 = T.alloc_var("int32")
                        dot0 = 0
                        dot1 = 0
                        dot2 = 0
                        for word in T.unroll(8):
                            dot0 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed[index * 8 + word],
                                coeff[col, word],
                                dot0,
                                False,
                            )
                            dot1 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed_residual[index * 8 + word],
                                coeff[col, word],
                                dot1,
                                False,
                            )
                            dot2 = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed_residual2[index * 8 + word],
                                coeff[col, word],
                                dot2,
                                False,
                            )
                        total[row, col] += (
                            T.cast(dot0, "float32") * scale0
                            + T.cast(dot1, "float32") * scale1
                            + T.cast(dot2, "float32") * scale2
                        ) * T.cast(scale[col], "float32")
            sums = T.alloc_shared((rows, lanes, width), "float32")
            for row in T.unroll(rows):
                for col in T.unroll(columns):
                    sums[row, lane, tx * columns % width + col] = total[row, col]
            T.sync_threads()
            for stage in T.unroll(lanes.bit_length() - 1):
                stride = lanes >> (stage + 1)
                if lane < stride:
                    for row in T.unroll(rows):
                        for col in T.unroll(columns):
                            sums[row, lane, tx * columns % width + col] += sums[
                                row, lane + stride, tx * columns % width + col
                            ]
                T.sync_threads()
            if lane == 0:
                for row in T.unroll(rows):
                    for col in T.unroll(columns):
                        out[row * o + bx * width + tx * columns % width + col] = sums[
                            row, 0, tx * columns % width + col
                        ]
        return out

    return compute


def q4_i8_flat(spec, schedule):
    """Wave-cooperative K loop: one activation block feeds 16 rows and C channels."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    k, o = spec.parameters["k"], spec.parameters["o"]
    width = spec.parameters["q4_interleave"]
    lanes = int(schedule.get("block_lanes", min(16, width)))
    if lanes > width or width % lanes:
        raise ValueError("Q4 channel tile must be a multiple of lane count")
    columns = width // lanes
    blocks = k // 32
    split = int(schedule.get("split_k", 1))
    if blocks % split:
        raise ValueError("Q4 K blocks must divide across split-K partitions")

    @kernel
    def compute(
        packed: Tensor((16 * k // 4,), "uint32"),
        scales: Tensor((16 * blocks,), "uint32"),
        w: Tensor((o * blocks * 18 // 4,), "uint32"),
    ) -> Tensor((split * 16 * o,), "float16"):
        out = output((split * 16 * o,), "float16")
        with T.Kernel(o // width, split, threads=lanes) as (bx, part):
            tx = T.get_thread_binding()
            total = T.alloc_local((16, columns), "float16")
            coeff = T.alloc_local((columns, 8), "uint32")
            scale = T.alloc_local((columns,), "float16")
            for row in T.unroll(16):
                for col in T.unroll(columns):
                    total[row, col] = T.float16(0)
            for tile in T.serial(blocks // split):
                block = tile * split + part
                for col in T.unroll(columns):
                    channel = tx * columns + col
                    logical = (bx * blocks + block) * width + channel
                    bits = w[o * blocks * 4 + logical // 2] >> ((logical % 2) * 16)
                    scale[col] = T.reinterpret("float16", T.cast(bits, "uint16"))
                    for word in T.unroll(4):
                        raw = w[logical * 4 + word]
                        low = raw & T.uint32(0x0F0F0F0F)
                        high = (raw >> 4) & T.uint32(0x0F0F0F0F)
                        coeff[col, word] = low
                        coeff[col, word + 4] = high
                for row in T.unroll(16):
                    meta = scales[block * 16 + row]
                    activation_scale = T.reinterpret("float16", T.cast(meta, "uint16"))
                    for col in T.unroll(columns):
                        dot = T.alloc_var("int32")
                        dot = T.cast(meta, "int32") >> 16
                        for word in T.unroll(8):
                            dot = T.call_extern(
                                "int32",
                                "__builtin_amdgcn_sdot4",
                                packed[(block * 16 + row) * 8 + word],
                                coeff[col, word],
                                dot,
                                False,
                            )
                        # Q8 codes are clamped to [-127, 127], so the exact
                        # signed dot stays within INT16 without saturation.
                        narrow = T.cast(dot, "int16")
                        total[row, col] += (
                            T.cast(narrow, "float16") * activation_scale
                        ) * scale[col]
            for row in T.unroll(16):
                for col in T.unroll(columns):
                    out[(part * 16 + row) * o + bx * width + tx * columns + col] = (
                        total[row, col]
                    )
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
