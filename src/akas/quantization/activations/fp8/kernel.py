"""Shared FP8 activations access and standalone dequantization."""


def reader(shape, *, provider):
    from akas.quantization.storage.fp8 import reader

    return reader(shape, role="activations", provider=provider)


def dequantize(spec, schedule, *, provider):
    from akas.quantization.storage.fp8 import dequantize

    return dequantize(spec, schedule, role="activations", provider=provider)


# Shared block-128 FP8 encoder used by both WebGPU and HIP.
def quantize(spec, schedule, *, provider):
    """WebGPU block-128 encoder, matching CUDA's BF16 input semantics."""
    import tilelang.language as T
    from math import prod
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce
    from akas.quantization import get
    from akas.quantization.storage.e4m3 import portable_scaling
    from akas.quantization.storage.rounding import round_values

    p = {**spec.parameters, **schedule}
    r, depth, top = p["r"], p["k"], p.get("top")
    shape = (r, top, depth) if top else (r, depth)
    rows = prod(shape[:-1])
    storage = get("activations", "fp8").storage(shape, provider=provider)
    values, scale_spec = storage.buffers
    maximum = tree_reduce(128, "max")
    rounded = round_values("bfloat16")
    scale, encode = portable_scaling()

    @kernel
    def compute(
        x: Tensor(shape, "float32"),
    ) -> tuple[
        Tensor(values.shape, values.dtype), Tensor(scale_spec.shape, scale_spec.dtype)
    ]:
        out = output(values.shape, values.dtype)
        scales = output(scale_spec.shape, scale_spec.dtype)
        with T.Kernel(rows, depth // 128, threads=128) as (row, block):
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((128,), "float32")
            source = T.alloc_shared((128,), "float32")
            factor = T.alloc_shared((1,), "float32")
            if top:
                source[tx] = rounded(x[row // top, row % top, block * 128 + tx])
            else:
                source[tx] = rounded(x[row, block * 128 + tx])
            scratch[tx] = T.abs(source[tx])
            T.sync_threads()
            maximum(scratch, tx)
            if tx == 0:
                factor[0] = scale(scratch[0])
                if top:
                    scales[row // top, row % top, block] = factor[0]
                else:
                    scales[row, block] = factor[0]
            T.sync_threads()
            if tx < 32:
                word = T.alloc_var("uint32")
                word = 0
                for component in T.unroll(4):
                    word = word | encode(source[tx * 4 + component], factor[0]) << (
                        component * 8
                    )
                if top:
                    out[row // top, row % top, block * 32 + tx] = word
                else:
                    out[row, block * 32 + tx] = word
        return out, scales

    return compute
