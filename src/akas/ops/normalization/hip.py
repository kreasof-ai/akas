"""HIP specializations and shared bindings.

The HIP provider registers portable implementations from kernel.py. Provider-
specific specializations remain in this module.
"""

from . import kernel as _kernel
from .definition import (
    IMPLEMENTATIONS as _CHOICES,
    SHARED_KERNELS as _SHARED_KERNELS,
)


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


def tree_rms(spec, schedule):
    """Preserve the original per-lane arithmetic and cross-wave tree."""
    from tensor.compiler.transforms import plan
    from akas.kernels.spec import KernelSpec

    p = spec.parameters
    source = _kernel.rms(
        KernelSpec("rms", {n: p[n] for n in ("r", "c", "eps")}),
        {"algorithm": p["norm_algorithm"], "sg": False},
    )
    tree = schedule.get("tree", "shared")
    bindings = [dict(x="x", w="w", out="out")]
    if tree != "shared":
        (dispatch,) = plan([source], bindings).wave_tree(subgroup_size=32)
        if dispatch.kernel.same_as(source) or tree not in ("shuffle", "permute"):
            raise ValueError("unsupported RMSNorm wave tree")
        source = dispatch.kernel
    reads = schedule.get("row_reads", "original")
    if reads != "original":
        (dispatch,) = plan([source], bindings).retain_inputs(
            prefetch=reads == "prefetch"
        )
        if reads not in ("retain", "prefetch") or dispatch.kernel.same_as(source):
            raise ValueError("unsupported RMSNorm row traversal")
        source = dispatch.kernel
    if tree == "permute":
        return source.with_attr("tensor.hip.shuffle_xor", "permute")
    return source


def affine_layer_norm_avx2(spec, schedule):
    """Match PyTorch's AVX2 Welford LayerNorm order for width 192."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = spec.parameters
    rows, width, eps = (p[key] for key in ("r", "c", "eps"))
    if width != 192:
        raise ValueError("AVX2 LayerNorm specialization requires width 192")
    debug = p.get("debug", "")

    @kernel
    def compute(
        x: Tensor((rows, width), "float32"),
        scale: Tensor((width,), "float32"),
        bias: Tensor((width,), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=1) as row:
            reciprocal = T.alloc_local((16,), "float32")
            for j in range(16):
                reciprocal[j] = T.float32(1.0 / (j + 1))
            first_mean = T.alloc_local((8,), "float32")
            first_var = T.alloc_local((8,), "float32")
            second_mean = T.alloc_local((8,), "float32")
            second_var = T.alloc_local((8,), "float32")
            debug_mean = T.alloc_local((8,), "float32")
            debug_var = T.alloc_local((8,), "float32")
            combined_mean = T.alloc_local((8,), "float32")
            combined_var = T.alloc_local((8,), "float32")
            second_debug_mean = T.alloc_local((8,), "float32")
            second_debug_var = T.alloc_local((8,), "float32")
            delta_debug = T.alloc_local((8,), "float32")
            scaled_debug = T.alloc_local((8,), "float32")
            sum_debug = T.alloc_local((8,), "float32")
            for lane in T.serial(8):
                first_mean[lane] = 0.0
                first_var[lane] = 0.0
            for j in T.serial(16):
                for lane in T.serial(8):
                    value = x[row, j * 8 + lane]
                    delta = value - first_mean[lane]
                    first_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, first_mean[lane]
                    )
                    residual = value - first_mean[lane]
                    first_var[lane] = T.ieee_fmaf(delta, residual, first_var[lane])
            for lane in T.serial(8):
                debug_mean[lane] = first_mean[lane]
                debug_var[lane] = first_var[lane]
            for lane in T.serial(8):
                second_mean[lane] = 0.0
                second_var[lane] = 0.0
            for j in T.serial(8):
                for lane in T.serial(8):
                    value = x[row, (16 + j) * 8 + lane]
                    delta = value - second_mean[lane]
                    second_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, second_mean[lane]
                    )
                    residual = value - second_mean[lane]
                    second_var[lane] = T.ieee_fmaf(delta, residual, second_var[lane])
            for lane in T.serial(8):
                second_debug_mean[lane] = second_mean[lane]
                second_debug_var[lane] = second_var[lane]
            combine = T.float32(8.0 / 24.0)
            for lane in T.serial(8):
                delta = second_mean[lane] - first_mean[lane]
                variance = first_var[lane] + second_var[lane]
                scaled_delta = T.call_extern("float32", "__fmul_rn", combine, delta)
                rounded_scaled = T.call_extern(
                    "float32", "tensor_round_f32", scaled_delta
                )
                delta_debug[lane] = delta
                scaled_debug[lane] = rounded_scaled
                sum_debug[lane] = T.call_extern(
                    "float32", "__fadd_rn", debug_mean[lane], rounded_scaled
                )
                first_mean[lane] = T.call_extern(
                    "float32", "__fadd_rn", first_mean[lane], rounded_scaled
                )
                first_var[lane] = T.ieee_fmaf(
                    delta * T.float32(16.0), rounded_scaled, variance
                )
                combined_mean[lane] = first_mean[lane]
                combined_var[lane] = first_var[lane]
            mean = T.alloc_var("float32")
            variance = T.alloc_var("float32")
            count = T.alloc_var("int32")
            mean = 0.0
            variance = 0.0
            count = 0
            for lane in T.serial(8):
                next_count = count + 24
                fraction = reciprocal[lane]
                delta = T.call_extern("float32", "__fadd_rn", first_mean[lane], -mean)
                product = T.call_extern("float32", "__fmul_rn", fraction, delta)
                product = T.call_extern("float32", "tensor_round_f32", product)
                mean = T.call_extern("float32", "__fadd_rn", mean, product)
                term = T.call_extern("float32", "__fmul_rn", delta, delta)
                term = T.call_extern("float32", "tensor_round_f32", term)
                term = T.call_extern("float32", "__fmul_rn", term, fraction)
                term = T.call_extern("float32", "tensor_round_f32", term)
                term = T.call_extern(
                    "float32", "__fmul_rn", term, T.cast(count, "float32")
                )
                term = T.call_extern("float32", "tensor_round_f32", term)
                subtotal = T.call_extern("float32", "__fadd_rn", first_var[lane], term)
                subtotal = T.call_extern("float32", "tensor_round_f32", subtotal)
                variance = T.call_extern("float32", "__fadd_rn", variance, subtotal)
                count = next_count
            sqrt_value = T.sqrt(variance / T.float32(width) + eps)
            inv_std = T.float32(1.0) / sqrt_value
            for j in T.serial(width):
                centered = T.call_extern("float32", "__fadd_rn", x[row, j], -mean)
                scaled = T.call_extern("float32", "__fmul_rn", centered, inv_std)
                scaled = T.call_extern("float32", "__fmul_rn", scaled, scale[j])
                scaled = T.call_extern("float32", "tensor_round_f32", scaled)
                if debug == "mean":
                    out[row, j] = T.if_then_else(
                        j == 0,
                        mean,
                        T.call_extern("float32", "__fadd_rn", scaled, bias[j]),
                    )
                elif debug == "delta":
                    out[row, j] = T.if_then_else(
                        j < 8,
                        delta_debug[j],
                        T.call_extern("float32", "__fadd_rn", scaled, bias[j]),
                    )
                elif debug == "scaled":
                    out[row, j] = T.if_then_else(
                        j < 8,
                        scaled_debug[j],
                        T.call_extern("float32", "__fadd_rn", scaled, bias[j]),
                    )
                elif debug == "sum":
                    out[row, j] = T.if_then_else(
                        j < 8,
                        sum_debug[j],
                        T.call_extern("float32", "__fadd_rn", scaled, bias[j]),
                    )
                elif debug == "combined":
                    out[row, j] = T.if_then_else(
                        j < 8,
                        combined_mean[j],
                        T.call_extern("float32", "__fadd_rn", scaled, bias[j]),
                    )
                elif debug == "combinedvar":
                    out[row, j] = T.if_then_else(
                        j < 8,
                        combined_var[j],
                        T.call_extern("float32", "__fadd_rn", scaled, bias[j]),
                    )
                else:
                    out[row, j] = T.call_extern("float32", "__fadd_rn", scaled, bias[j])
        return out

    return compute


def affine_layer_norm_avx2_wide(spec, schedule):
    """Match PyTorch's AVX2 Welford LayerNorm order for width 256."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = spec.parameters
    rows, width, eps = (p[key] for key in ("r", "c", "eps"))
    if width != 256:
        raise ValueError("AVX2 LayerNorm specialization requires width 256")

    @kernel
    def compute(
        x: Tensor((rows, width), "float32"),
        scale: Tensor((width,), "float32"),
        bias: Tensor((width,), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=1) as row:
            reciprocal = T.alloc_local((16,), "float32")
            for j in range(16):
                reciprocal[j] = T.float32(1.0 / (j + 1))
            first_mean = T.alloc_local((8,), "float32")
            first_var = T.alloc_local((8,), "float32")
            second_mean = T.alloc_local((8,), "float32")
            second_var = T.alloc_local((8,), "float32")
            for lane in T.serial(8):
                first_mean[lane] = 0.0
                first_var[lane] = 0.0
                second_mean[lane] = 0.0
                second_var[lane] = 0.0
            for j in T.serial(16):
                for lane in T.serial(8):
                    value = x[row, j * 8 + lane]
                    delta = value - first_mean[lane]
                    first_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, first_mean[lane]
                    )
                    residual = value - first_mean[lane]
                    first_var[lane] = T.ieee_fmaf(delta, residual, first_var[lane])
            for j in T.serial(16):
                for lane in T.serial(8):
                    value = x[row, (16 + j) * 8 + lane]
                    delta = value - second_mean[lane]
                    second_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, second_mean[lane]
                    )
                    residual = value - second_mean[lane]
                    second_var[lane] = T.ieee_fmaf(delta, residual, second_var[lane])
            for lane in T.serial(8):
                delta = second_mean[lane] - first_mean[lane]
                variance = first_var[lane] + second_var[lane]
                scaled_delta = T.call_extern(
                    "float32", "__fmul_rn", T.float32(0.5), delta
                )
                scaled_delta = T.call_extern(
                    "float32", "tensor_round_f32", scaled_delta
                )
                first_mean[lane] = T.call_extern(
                    "float32", "__fadd_rn", first_mean[lane], scaled_delta
                )
                first_var[lane] = T.ieee_fmaf(
                    delta * T.float32(16.0), scaled_delta, variance
                )
            mean = T.alloc_var("float32")
            variance = T.alloc_var("float32")
            count = T.alloc_var("int32")
            mean = 0.0
            variance = 0.0
            count = 0
            for lane in T.serial(8):
                next_count = count + 32
                fraction = reciprocal[lane]
                delta = T.call_extern("float32", "__fadd_rn", first_mean[lane], -mean)
                product = T.call_extern("float32", "__fmul_rn", fraction, delta)
                product = T.call_extern("float32", "tensor_round_f32", product)
                mean = T.call_extern("float32", "__fadd_rn", mean, product)
                term = T.call_extern("float32", "__fmul_rn", delta, delta)
                term = T.call_extern("float32", "tensor_round_f32", term)
                term = T.call_extern("float32", "__fmul_rn", term, fraction)
                term = T.call_extern("float32", "tensor_round_f32", term)
                term = T.call_extern(
                    "float32", "__fmul_rn", term, T.cast(count, "float32")
                )
                term = T.call_extern("float32", "tensor_round_f32", term)
                subtotal = T.call_extern("float32", "__fadd_rn", first_var[lane], term)
                subtotal = T.call_extern("float32", "tensor_round_f32", subtotal)
                variance = T.call_extern("float32", "__fadd_rn", variance, subtotal)
                count = next_count
            sqrt_value = T.sqrt(variance / T.float32(width) + eps)
            inv_std = T.float32(1.0) / sqrt_value
            for j in T.serial(width):
                centered = T.call_extern("float32", "__fadd_rn", x[row, j], -mean)
                scaled = T.call_extern("float32", "__fmul_rn", centered, inv_std)
                scaled = T.call_extern("float32", "__fmul_rn", scaled, scale[j])
                scaled = T.call_extern("float32", "tensor_round_f32", scaled)
                out[row, j] = T.call_extern("float32", "__fadd_rn", scaled, bias[j])
        return out

    return compute


def affine_layer_norm_avx2_384(spec, schedule):
    """Match PyTorch's AVX2 Welford LayerNorm order for width 384."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = spec.parameters
    rows, width, eps = (p[key] for key in ("r", "c", "eps"))
    if width != 384:
        raise ValueError("AVX2 LayerNorm specialization requires width 384")

    @kernel
    def compute(
        x: Tensor((rows, width), "float32"),
        scale: Tensor((width,), "float32"),
        bias: Tensor((width,), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=1) as row:
            reciprocal = T.alloc_local((16,), "float32")
            for j in range(16):
                reciprocal[j] = T.float32(1.0 / (j + 1))
            first_mean = T.alloc_local((8,), "float32")
            first_var = T.alloc_local((8,), "float32")
            second_mean = T.alloc_local((8,), "float32")
            second_var = T.alloc_local((8,), "float32")
            third_mean = T.alloc_local((8,), "float32")
            third_var = T.alloc_local((8,), "float32")
            for lane in T.serial(8):
                first_mean[lane] = 0.0
                first_var[lane] = 0.0
                second_mean[lane] = 0.0
                second_var[lane] = 0.0
                third_mean[lane] = 0.0
                third_var[lane] = 0.0
            for j in T.serial(16):
                for lane in T.serial(8):
                    value = x[row, j * 8 + lane]
                    delta = value - first_mean[lane]
                    first_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, first_mean[lane]
                    )
                    residual = value - first_mean[lane]
                    first_var[lane] = T.ieee_fmaf(delta, residual, first_var[lane])
            for j in T.serial(16):
                for lane in T.serial(8):
                    value = x[row, (16 + j) * 8 + lane]
                    delta = value - second_mean[lane]
                    second_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, second_mean[lane]
                    )
                    residual = value - second_mean[lane]
                    second_var[lane] = T.ieee_fmaf(delta, residual, second_var[lane])
            for j in T.serial(16):
                for lane in T.serial(8):
                    value = x[row, (32 + j) * 8 + lane]
                    delta = value - third_mean[lane]
                    third_mean[lane] = T.ieee_fmaf(
                        reciprocal[j], delta, third_mean[lane]
                    )
                    residual = value - third_mean[lane]
                    third_var[lane] = T.ieee_fmaf(delta, residual, third_var[lane])
            # PyTorch cascades complete 16-vector chunks. Width 384 has
            # three chunks, so the first two are combined before the third.
            for lane in T.serial(8):
                delta = T.call_extern(
                    "float32", "__fadd_rn", second_mean[lane], -first_mean[lane]
                )
                variance = T.call_extern(
                    "float32", "__fadd_rn", first_var[lane], second_var[lane]
                )
                scaled_delta = T.call_extern(
                    "float32", "__fmul_rn", T.float32(0.5), delta
                )
                scaled_delta = T.call_extern(
                    "float32", "tensor_round_f32", scaled_delta
                )
                offset = T.call_extern("float32", "__fmul_rn", delta, T.float32(16.0))
                first_mean[lane] = T.call_extern(
                    "float32", "__fadd_rn", first_mean[lane], scaled_delta
                )
                first_var[lane] = T.ieee_fmaf(offset, scaled_delta, variance)
            for lane in T.serial(8):
                delta = T.call_extern(
                    "float32", "__fadd_rn", first_mean[lane], -third_mean[lane]
                )
                variance = T.call_extern(
                    "float32", "__fadd_rn", third_var[lane], first_var[lane]
                )
                scaled_delta = T.call_extern(
                    "float32", "__fmul_rn", T.float32(32.0 / 48.0), delta
                )
                scaled_delta = T.call_extern(
                    "float32", "tensor_round_f32", scaled_delta
                )
                offset = T.call_extern("float32", "__fmul_rn", delta, T.float32(16.0))
                third_mean[lane] = T.call_extern(
                    "float32", "__fadd_rn", third_mean[lane], scaled_delta
                )
                third_var[lane] = T.ieee_fmaf(offset, scaled_delta, variance)
            mean = T.alloc_var("float32")
            variance = T.alloc_var("float32")
            count = T.alloc_var("int32")
            mean = 0.0
            variance = 0.0
            count = 0
            for lane in T.serial(8):
                next_count = count + 48
                fraction = reciprocal[lane]
                delta = T.call_extern("float32", "__fadd_rn", third_mean[lane], -mean)
                product = T.call_extern("float32", "__fmul_rn", fraction, delta)
                product = T.call_extern("float32", "tensor_round_f32", product)
                mean = T.call_extern("float32", "__fadd_rn", mean, product)
                term = T.call_extern("float32", "__fmul_rn", delta, delta)
                term = T.call_extern("float32", "tensor_round_f32", term)
                term = T.call_extern("float32", "__fmul_rn", term, fraction)
                term = T.call_extern("float32", "tensor_round_f32", term)
                term = T.call_extern(
                    "float32", "__fmul_rn", term, T.cast(count, "float32")
                )
                term = T.call_extern("float32", "tensor_round_f32", term)
                subtotal = T.call_extern("float32", "__fadd_rn", third_var[lane], term)
                subtotal = T.call_extern("float32", "tensor_round_f32", subtotal)
                variance = T.call_extern("float32", "__fadd_rn", variance, subtotal)
                count = next_count
            sqrt_value = T.sqrt(variance / T.float32(width) + eps)
            inv_std = T.float32(1.0) / sqrt_value
            for j in T.serial(width):
                centered = T.call_extern("float32", "__fadd_rn", x[row, j], -mean)
                scaled = T.call_extern("float32", "__fmul_rn", centered, inv_std)
                scaled = T.call_extern("float32", "__fmul_rn", scaled, scale[j])
                scaled = T.call_extern("float32", "tensor_round_f32", scaled)
                out[row, j] = T.call_extern("float32", "__fadd_rn", scaled, bias[j])
        return out

    return compute


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
