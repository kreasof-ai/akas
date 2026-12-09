"""WebGPU specializations and shared bindings for residual."""

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple((choice for choice in _CHOICES if choice.provider == "webgpu"))


def normalized_block_mix(spec, schedule):
    """Learned-query block mix without wide two-dimensional fragment tiles."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, width, blocks = (p[name] for name in ("r", "c", "blocks"))
    queries, index = p["queries"], p["index"]
    eps = p["eps"]

    @kernel
    def compute(
        x: Tensor((rows, blocks, width), "float32"),
        query: Tensor((queries, width), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, threads=256) as row:
            products = T.alloc_fragment((width,), "float32")
            norms = T.alloc_fragment((blocks,), "float32")
            scores = T.alloc_fragment((blocks,), "float32")
            scalar = T.alloc_fragment((1,), "float32")
            for b in T.serial(blocks):
                for c in T.Parallel(width):
                    products[c] = x[row, b, c] * x[row, b, c]
                T.reduce_sum(products, scalar, dim=0)
                norms[b] = T.rsqrt(scalar[0] / width + eps)
            for b in T.serial(blocks):
                for c in T.Parallel(width):
                    products[c] = x[row, b, c] * norms[b] * query[index, c]
                T.reduce_sum(products, scalar, dim=0)
                scores[b] = scalar[0] * width**-0.5
            maximum = T.alloc_fragment((1,), "float32")
            T.reduce_max(scores, maximum, dim=0)
            for b in T.Parallel(blocks):
                scores[b] = T.exp(scores[b] - maximum[0])
            denominator = T.alloc_fragment((1,), "float32")
            T.reduce_sum(scores, denominator, dim=0)
            for c in T.Parallel(width):
                total = T.alloc_var("float32")
                total = 0
                for b in T.serial(blocks):
                    total += x[row, b, c] * norms[b] * scores[b]
                out[row, c] = total / denominator[0]
        return out

    return compute
