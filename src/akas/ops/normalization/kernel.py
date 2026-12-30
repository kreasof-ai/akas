"""Shared TileLang computations for normalization."""

from collections.abc import Mapping
from akas.kernels.spec import KernelSpec
from akas.kernels.kernel import Tensor, kernel, output


def add_rms(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.normalization.kernel import _fragment as rms_kernel
    from akas.ops.normalization.kernel import _parallel as parallel_rms_kernel
    from akas.ops.normalization.kernel import _serial as serial_rms_kernel

    parameters = {**spec.parameters, **schedule}
    p = dict(parameters)
    algorithm = p.pop("algorithm", "fragment")
    if algorithm == "serial-tree":
        return serial_rms_kernel({**p, "fused": True})
    if algorithm == "parallel-tree":
        return parallel_rms_kernel(p, fused=True)
    if algorithm != "fragment":
        raise ValueError("unknown normalization reduction: " + algorithm)
    return rms_kernel({**p, "fused": True})


def kvnorm(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import cache_normalization as normalization_kernel

    parameters = {**spec.parameters, **schedule}
    p = dict(parameters)
    algorithm = p.pop("algorithm", "fragment")
    return normalization_kernel(p, query=False)


def qnorm(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.attention.kernel import cache_normalization as normalization_kernel

    parameters = {**spec.parameters, **schedule}
    p = dict(parameters)
    algorithm = p.pop("algorithm", "fragment")
    return normalization_kernel(p, query=True)


def rms(spec: KernelSpec, schedule: Mapping[str, object]):
    from akas.ops.normalization.kernel import _fragment as rms_kernel
    from akas.ops.normalization.kernel import _parallel as parallel_rms_kernel
    from akas.ops.normalization.kernel import _serial as serial_rms_kernel

    parameters = {**spec.parameters, **schedule}
    p = dict(parameters)
    algorithm = p.pop("algorithm", "fragment")
    if algorithm == "serial-tree":
        return serial_rms_kernel(p)
    if algorithm == "parallel-tree":
        return parallel_rms_kernel(p, fused=False)
    if algorithm != "fragment":
        raise ValueError("unknown normalization reduction: " + algorithm)
    return rms_kernel({**p, "fused": False})


def _fragment(p):
    import tilelang.language as T

    r, c, eps = (p["r"], p["c"], p["eps"])
    flat = p.get("flat", False)
    fused = p.get("fused", False)
    separate = p.get("separate_residual", False)
    centered = p.get("zero_centered", False)
    rounded = p.get("round_inputs", False)
    source_dtype = p.get("input_dtype", "float32")
    mixed_dtype = p.get("mixed_dtype", source_dtype)
    residual_dtype = p.get("residual_dtype", source_dtype)
    output_dtype = p.get("output_dtype", source_dtype)
    weight_dtype = p.get("weight_dtype", source_dtype)
    shape = (r * c,) if flat else (r, c)

    @T.macro
    def load(buffer, row, column):
        if flat:
            return T.cast(buffer[row * c + column], "float32")
        else:
            return T.cast(buffer[row, column], "float32")

    @T.macro
    def store(buffer, row, column, value):
        if flat:
            buffer[row * c + column] = value
        else:
            buffer[row, column] = value

    threads = p.get("threads", 256)
    rpb = p.get("rows_per_block", 1)
    min_blocks = p.get("min_blocks", 1)
    if rpb > 1:

        @T.macro
        def normalize(x, other, residual, w, out):
            with T.Kernel(T.ceildiv(r, rpb), threads=threads) as block_row:
                T.annotate_min_blocks_per_sm(min_blocks)
                values = T.alloc_fragment((rpb, c), "float32")
                squares = T.alloc_fragment((rpb, c), "float32")
                total = T.alloc_fragment((rpb,), "float32")
                for i, j in T.Parallel(rpb, c):
                    row = T.min(block_row * rpb + i, r - 1)
                    if fused:
                        if rounded:
                            values[i, j] = T.cast(
                                T.cast(
                                    T.cast(load(x, row, j), residual_dtype), "float32"
                                )
                                + load(other, row, j),
                                residual_dtype,
                            )
                        else:
                            values[i, j] = T.cast(
                                load(x, row, j) + load(other, row, j), residual_dtype
                            )
                    else:
                        values[i, j] = load(x, row, j)
                    squares[i, j] = values[i, j] * values[i, j]
                T.reduce_sum(squares, total, dim=1)
                for i, j in T.Parallel(rpb, c):
                    if block_row * rpb + i < r:
                        row = block_row * rpb + i
                        if fused:
                            store(residual, row, j, values[i, j])
                        if centered:
                            store(
                                out,
                                row,
                                j,
                                values[i, j]
                                * T.rsqrt(total[i] / c + eps)
                                * (1 + T.cast(w[j], "float32")),
                            )
                        else:
                            store(
                                out,
                                row,
                                j,
                                values[i, j]
                                * T.rsqrt(total[i] / c + eps)
                                * T.cast(w[j], "float32"),
                            )
    elif threads != 256 or min_blocks > 1:

        @T.macro
        def normalize(x, other, residual, w, out):
            with T.Kernel(r, threads=threads) as row:
                T.annotate_min_blocks_per_sm(min_blocks)
                values = T.alloc_fragment((c,), "float32")
                squares = T.alloc_fragment((c,), "float32")
                total = T.alloc_fragment((1,), "float32")
                for j in T.Parallel(c):
                    if fused:
                        if rounded:
                            values[j] = T.cast(
                                T.cast(
                                    T.cast(load(x, row, j), residual_dtype), "float32"
                                )
                                + load(other, row, j),
                                residual_dtype,
                            )
                        else:
                            values[j] = T.cast(
                                load(x, row, j) + load(other, row, j), residual_dtype
                            )
                    else:
                        values[j] = load(x, row, j)
                    squares[j] = values[j] * values[j]
                T.reduce_sum(squares, total, dim=0)
                for j in T.Parallel(c):
                    if fused:
                        store(residual, row, j, values[j])
                    if centered:
                        store(
                            out,
                            row,
                            j,
                            values[j]
                            * T.rsqrt(total[0] / c + eps)
                            * (1 + T.cast(w[j], "float32")),
                        )
                    else:
                        store(
                            out,
                            row,
                            j,
                            values[j]
                            * T.rsqrt(total[0] / c + eps)
                            * T.cast(w[j], "float32"),
                        )
    else:

        @T.macro
        def normalize(x, other, residual, w, out):
            with T.Kernel(r, threads=256) as row:
                values = T.alloc_fragment((c,), "float32")
                squares = T.alloc_fragment((c,), "float32")
                total = T.alloc_fragment((1,), "float32")
                for j in T.Parallel(c):
                    if fused:
                        if rounded:
                            values[j] = T.cast(
                                T.cast(
                                    T.cast(load(x, row, j), residual_dtype), "float32"
                                )
                                + load(other, row, j),
                                residual_dtype,
                            )
                        else:
                            values[j] = T.cast(
                                load(x, row, j) + load(other, row, j), residual_dtype
                            )
                    else:
                        values[j] = load(x, row, j)
                    squares[j] = values[j] * values[j]
                T.reduce_sum(squares, total, dim=0)
                for j in T.Parallel(c):
                    if fused:
                        store(residual, row, j, values[j])
                    if centered:
                        store(
                            out,
                            row,
                            j,
                            values[j]
                            * T.rsqrt(total[0] / c + eps)
                            * (1 + T.cast(w[j], "float32")),
                        )
                    else:
                        store(
                            out,
                            row,
                            j,
                            values[j]
                            * T.rsqrt(total[0] / c + eps)
                            * T.cast(w[j], "float32"),
                        )

    @T.macro
    def ordinary(x, w, out):
        normalize(x, x, x, w, out)

    @T.macro
    def in_place(x, residual, w, out):
        normalize(x, residual, residual, w, out)

    @T.macro
    def separate_output(x, mixed, residual, w, out):
        normalize(x, mixed, residual, w, out)

    algorithm = separate_output if separate else in_place if fused else ordinary
    if fused and separate:

        @kernel(names={"x": p.get("input_name", "x")})
        def compute(
            x: Tensor(shape, source_dtype),
            mixed: Tensor(shape, mixed_dtype),
            w: Tensor((c,), weight_dtype),
        ) -> tuple[Tensor(shape, residual_dtype), Tensor(shape, output_dtype)]:
            residual = output(shape, residual_dtype, position=2)
            out = output(shape, output_dtype, position=4)
            normalize(x, mixed, residual, w, out)
            return (residual, out)

        return compute
    if fused and (not separate):

        @kernel(names={"x": p.get("input_name", "x")})
        def compute(
            x: Tensor(shape, source_dtype),
            residual: Tensor(shape, residual_dtype),
            w: Tensor((c,), weight_dtype),
        ) -> tuple[Tensor(shape, residual_dtype), Tensor(shape, output_dtype)]:
            out = output(shape, output_dtype)
            normalize(x, residual, residual, w, out)
            return (residual, out)

        return compute
    if not fused and (not separate):

        @kernel(names={"x": p.get("input_name", "x")})
        def compute(
            x: Tensor(shape, source_dtype), w: Tensor((c,), weight_dtype)
        ) -> Tensor(shape, output_dtype):
            out = output(shape, output_dtype)
            normalize(x, x, x, w, out)
            return out

        return compute


def rms_width(c):
    for width in (256, 128, 64):
        if c % width == 0:
            return width
    return 64


def _parallel(p, fused=False):
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce
    from akas.kernels.reductions import subgroup_reduce

    r, c, eps = (p.get("r", 1), p["c"], p["eps"])
    threads = rms_width(c)
    reduce = subgroup_reduce(threads) if p.get("sg") else tree_reduce(threads)

    @T.macro
    def value(x, mixed, index):
        if fused:
            return x[index] + mixed[index]
        else:
            return x[index]

    @T.macro
    def normalize(x, w, out, mixed=None, residual=None):
        with T.Kernel(r, threads=threads) as row:
            tx = T.get_thread_binding()
            total = T.alloc_var("float32")
            scratch = T.alloc_shared((threads,), "float32")
            total = 0
            for i in T.serial(c // threads):
                total = total + value(x, mixed, row * c + i * threads + tx) * value(
                    x, mixed, row * c + i * threads + tx
                )
            if p.get("sg"):
                reduce(scratch, tx, total)
            else:
                scratch[tx] = total
                T.sync_threads()
                reduce(scratch, tx)
            for i in T.serial(c // threads):
                if fused:
                    residual[row * c + i * threads + tx] = (
                        x[row * c + i * threads + tx]
                        + mixed[row * c + i * threads + tx]
                    )
                out[row * c + i * threads + tx] = (
                    value(x, mixed, row * c + i * threads + tx)
                    * T.rsqrt(scratch[0] / c + eps)
                    * w[i * threads + tx]
                )

    if fused:

        @kernel
        def compute(
            x: Tensor(r * c, "float32"),
            mixed: Tensor(r * c, "float32"),
            residual: Tensor(r * c, "float32"),
            w: Tensor(c, "float32"),
        ) -> tuple[Tensor(r * c, "float32"), Tensor(r * c, "float32")]:
            out = output(r * c, "float32")
            normalize(x, w, out, mixed, residual)
            return (residual, out)

        return compute

    @kernel
    def compute(x: Tensor(r * c, "float32"), w: Tensor(c, "float32")) -> Tensor(
        r * c, "float32"
    ):
        out = output(r * c, "float32")
        normalize(x, w, out)
        return out

    return compute


def _serial(p):
    import tilelang.language as T
    from akas.kernels.reductions import tree_reduce

    r, c, eps = (p["r"], p["c"], p["eps"])
    reduce = tree_reduce(64)
    fused, staged = p.get("fused", False), p.get("stage_values", False)
    loop = T.unroll if staged else T.serial
    source_dtype = p.get("input_dtype", "float32")
    mixed_dtype = p.get("mixed_dtype", source_dtype)
    residual_dtype = p.get("residual_dtype", source_dtype)
    output_dtype = p.get("output_dtype", source_dtype)
    weight_dtype = p.get("weight_dtype", "float32")
    if any(
        dtype not in ("float32", "float16", "bfloat16")
        for dtype in (
            source_dtype,
            mixed_dtype,
            residual_dtype,
            output_dtype,
            weight_dtype,
        )
    ):
        raise ValueError("normalization requires floating storage")

    @T.macro
    def value(x, mixed, index):
        if fused:
            return T.cast(
                T.cast(
                    T.cast(x[index], "float32") + T.cast(mixed[index], "float32"),
                    residual_dtype,
                ),
                "float32",
            )
        else:
            return T.cast(x[index], "float32")

    @T.macro
    def normalize(x, mixed, residual, w, out):
        with T.Kernel(r, threads=64) as row:
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((64,), "float32")
            if staged:
                values = T.alloc_local((T.ceildiv(c, 64),), "float32")
                for tile in T.unroll(T.ceildiv(c, 64)):
                    if tile * 64 + tx < c:
                        values[tile] = value(x, mixed, row * c + tile * 64 + tx)
            acc = T.alloc_var("float32")
            acc = 0
            for tile in loop(T.ceildiv(c, 64)):
                if tile * 64 + tx < c:
                    if staged:
                        acc += values[tile] * values[tile]
                    else:
                        acc += value(x, mixed, row * c + tile * 64 + tx) * value(
                            x, mixed, row * c + tile * 64 + tx
                        )
            scratch[tx] = acc
            T.sync_threads()
            reduce(scratch, tx)
            for tile in loop(T.ceildiv(c, 64)):
                if tile * 64 + tx < c:
                    if staged:
                        source = values[tile]
                    else:
                        source = value(x, mixed, row * c + tile * 64 + tx)
                    if fused:
                        residual[row * c + tile * 64 + tx] = source
                    out[row * c + tile * 64 + tx] = (
                        source
                        * T.rsqrt(scratch[0] / c + eps)
                        * T.cast(w[tile * 64 + tx], "float32")
                    )

    if fused:

        @kernel
        def compute(
            x: Tensor(r * c, source_dtype),
            mixed: Tensor(r * c, mixed_dtype),
            residual: Tensor(r * c, residual_dtype),
            w: Tensor(c, weight_dtype),
        ) -> tuple[Tensor(r * c, residual_dtype), Tensor(r * c, output_dtype)]:
            out = output(r * c, output_dtype)
            normalize(x, mixed, residual, w, out)
            return residual, out

        return compute

    @kernel
    def compute(
        x: Tensor((r * c,), source_dtype), w: Tensor((c,), weight_dtype)
    ) -> Tensor((r * c,), output_dtype):
        out = output((r * c,), output_dtype)
        normalize(x, x, x, w, out)
        return out

    return compute


def affine_layer_norm(spec, schedule):
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, c, eps = (p[key] for key in ("r", "c", "eps"))
    out_dtype = "bfloat16" if p.get("bf16_output") else "float32"

    @kernel
    def compute(
        x: Tensor((r, c), "float32"),
        scale: Tensor((c,), "float32"),
        bias: Tensor((c,), "float32"),
    ) -> Tensor((r, c), out_dtype):
        out = output((r, c), out_dtype)
        with T.Kernel(r, threads=128) as row:
            values = T.alloc_fragment((c,), "float32")
            squared = T.alloc_fragment((c,), "float32")
            sum_x = T.alloc_fragment((1,), "float32")
            sum_sq = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(c):
                values[j] = x[row, j]
            T.reduce_sum(values, sum_x)
            for j in T.Parallel(c):
                centered = values[j] - sum_x[0] / c
                squared[j] = centered * centered
            T.reduce_sum(squared, sum_sq)
            for j in T.Parallel(c):
                out[row, j] = (values[j] - sum_x[0] / c) * T.rsqrt(
                    sum_sq[0] / c + eps
                ) * scale[j] + bias[j]
        return out

    return compute


def projected_head_norm(spec, schedule):
    """Normalize or clip projected heads, with optional learned and position scales."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    r, heads, depth = (p[n] for n in ("r", "h", "d"))
    shape = (r, heads * depth)
    scaled, mode = p["scaled"], p["mode"]
    scale_shape = (heads, depth) if scaled else shape
    scale_dtype = p.get("scale_dtype", "bfloat16") if scaled else "float32"
    eps, clip = p["eps"], p.get("clip", 1.0)
    log_floor, log_alpha = p.get("log_floor", 1), p.get("log_alpha", 0.0)

    @T.macro
    def normalize(x, scale, positions, out):
        with T.Kernel(r, heads, threads=64) as (row, head):
            source = T.alloc_fragment((depth,), "float32")
            squared = T.alloc_fragment((depth,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(depth):
                source[j] = T.cast(
                    T.cast(x[row, head * depth + j], "bfloat16"), "float32"
                )
                if scaled:
                    source[j] *= T.cast(scale[head, j], "float32")
                squared[j] = source[j] * source[j]
            T.reduce_sum(squared, total, dim=0)
            for j in T.Parallel(depth):
                if mode == "rms":
                    gain = T.rsqrt(total[0] / depth + eps)
                else:
                    gain = T.min(clip / (T.sqrt(total[0]) + eps), 1.0)
                value = T.cast(T.cast(source[j] * gain, "bfloat16"), "float32")
                if log_alpha != 0:
                    log_scale = 1 + log_alpha * T.log(
                        T.max(T.cast(positions[row] + 1, "float32") / log_floor, 1.0)
                    )
                    value = T.cast(T.cast(value * log_scale, "bfloat16"), "float32")
                out[row, head * depth + j] = value

    if log_alpha:

        @kernel
        def compute(
            x: Tensor(shape, "float32"),
            scale: Tensor(scale_shape, scale_dtype),
            positions: Tensor((r,), "int32"),
        ) -> Tensor(shape, "float32"):
            out = output(shape, "float32")
            normalize(x, scale, positions, out)
            return out
    elif scaled:

        @kernel
        def compute(
            x: Tensor(shape, "float32"),
            scale: Tensor(scale_shape, scale_dtype),
        ) -> Tensor(shape, "float32"):
            out = output(shape, "float32")
            normalize(x, scale, x, out)
            return out
    else:

        @kernel
        def compute(x: Tensor(shape, "float32")) -> Tensor(shape, "float32"):
            out = output(shape, "float32")
            normalize(x, x, x, out)
            return out

    return compute


# Shared SIMT implementations. Both WebGPU and HIP register these
# portable kernels from this module.


def post_add_rms(spec, schedule):
    """Keep sandwich normalization and the residual in one subgroup workgroup."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import subgroup_reduce

    p = {**spec.parameters, **schedule}
    rows, width, eps = (p["r"], p["c"], p["eps"])
    threads = p.get("threads", min(256, width))
    if (
        threads not in (32, 64, 128, 256, 512, 1024)
        or width % threads
        or p.get("output_dtype", "float32") != "float32"
    ):
        raise ValueError("WebGPU sandwich normalization requires complete F32 rows")
    reduce = subgroup_reduce(threads)

    @kernel
    def compute(
        x: Tensor((rows * width,), "float32"),
        post_weight: Tensor((width,), "float32"),
        residual: Tensor((rows * width,), "float32"),
        w: Tensor((width,), "float32"),
    ) -> tuple[Tensor((rows * width,), "float32"), Tensor((rows * width,), "float32")]:
        hidden = output((rows * width,), "float32")
        out = output((rows * width,), "float32")
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            values = T.alloc_local((width // threads,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            total = T.alloc_var("float32")
            scale = T.alloc_var("float32")
            total = 0
            for i in T.unroll(width // threads):
                values[i] = x[row * width + i * threads + tx]
                total += values[i] * values[i]
            reduce(scratch, tx, total)
            scale = T.rsqrt(scratch[0] / width + eps)
            total = 0
            for i in T.unroll(width // threads):
                col = i * threads + tx
                values[i] = (
                    residual[row * width + col] + values[i] * scale * post_weight[col]
                )
                hidden[row * width + col] = values[i]
                total += values[i] * values[i]
            T.sync_threads()
            reduce(scratch, tx, total)
            scale = T.rsqrt(scratch[0] / width + eps)
            for i in T.unroll(width // threads):
                col = i * threads + tx
                out[row * width + col] = values[i] * scale * w[col]
        return (hidden, out)

    return compute


def simt_affine_layer_norm(spec, schedule):
    """Use subgroup sums for centered variance and keep a row in registers."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import subgroup_reduce

    p = {**spec.parameters, **schedule}
    rows, width, eps = (p["r"], p["c"], p["eps"])
    threads = p.get("threads", 128)
    if width % threads:
        raise ValueError(
            "layer normalization width must divide into complete lane groups"
        )
    count = width // threads
    reduce = subgroup_reduce(threads)

    @kernel
    def compute(
        x: Tensor((rows, width), "float32"),
        scale: Tensor((width,), "float32"),
        bias: Tensor((width,), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            values = T.alloc_local((count,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            total = T.alloc_var("float32")
            total = 0
            for i in T.unroll(count):
                values[i] = x[row, i * threads + tx]
                total += values[i]
            reduce(scratch, tx, total)
            mean = scratch[0] / width
            total = 0
            for i in T.unroll(count):
                values[i] -= mean
                total += values[i] * values[i]
            T.sync_threads()
            reduce(scratch, tx, total)
            inv_std = T.rsqrt(scratch[0] / width + eps)
            for i in T.unroll(count):
                column = i * threads + tx
                out[row, column] = values[i] * inv_std * scale[column] + bias[column]
        return out

    return compute


def simt_projected_head_norm(spec, schedule):
    """WebGPU head normalization with BF16 rounding kept in F32 values."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.storage.rounding import round_values

    p = {**spec.parameters, **schedule}
    r, heads, depth = (p[n] for n in ("r", "h", "d"))
    shape = (r, heads * depth)
    scaled, mode = (p["scaled"], p["mode"])
    scale_shape = (heads, depth) if scaled else shape
    scale_dtype = p.get("scale_dtype", "bfloat16") if scaled else "float32"
    eps, clip = (p["eps"], p.get("clip", 1.0))
    log_floor, log_alpha = (p.get("log_floor", 1), p.get("log_alpha", 0.0))
    rounded = round_values("bfloat16")

    @T.macro
    def normalize(x, scale, positions, out):
        with T.Kernel(r, heads, threads=64) as (row, head):
            source = T.alloc_fragment((depth,), "float32")
            squared = T.alloc_fragment((depth,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(depth):
                source[j] = rounded(x[row, head * depth + j])
                if scaled:
                    source[j] *= T.cast(scale[head, j], "float32")
                squared[j] = source[j] * source[j]
            T.reduce_sum(squared, total, dim=0)
            for j in T.Parallel(depth):
                if mode == "rms":
                    gain = T.rsqrt(total[0] / depth + eps)
                else:
                    gain = T.min(clip / (T.sqrt(total[0]) + eps), 1.0)
                value = rounded(source[j] * gain)
                if log_alpha != 0:
                    log_scale = 1 + log_alpha * T.log(
                        T.max(T.cast(positions[row] + 1, "float32") / log_floor, 1.0)
                    )
                    value = rounded(value * log_scale)
                out[row, head * depth + j] = value

    if log_alpha:

        @kernel
        def compute(
            x: Tensor(shape, "float32"),
            scale: Tensor(scale_shape, scale_dtype),
            positions: Tensor((r,), "int32"),
        ) -> Tensor(shape, "float32"):
            out = output(shape, "float32")
            normalize(x, scale, positions, out)
            return out
    elif scaled:

        @kernel
        def compute(
            x: Tensor(shape, "float32"), scale: Tensor(scale_shape, scale_dtype)
        ) -> Tensor(shape, "float32"):
            out = output(shape, "float32")
            normalize(x, scale, x, out)
            return out
    else:

        @kernel
        def compute(x: Tensor(shape, "float32")) -> Tensor(shape, "float32"):
            out = output(shape, "float32")
            normalize(x, x, x, out)
            return out

    return compute
