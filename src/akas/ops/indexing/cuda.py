"""CUDA specializations and shared bindings for indexing."""

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple((choice for choice in _CHOICES if choice.provider == "cuda"))


def concatenate_bf16(spec, schedule):
    """Concatenate two feature matrices and round once to BF16."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, left_width, right_width = (p[n] for n in ("r", "left", "right"))
    width = left_width + right_width

    @kernel
    def compute(
        left: Tensor((rows * left_width,), "float32"),
        right: Tensor((rows * right_width,), "float32"),
    ) -> Tensor((rows, width), "bfloat16"):
        out = output((rows, width), "bfloat16")
        with T.Kernel(T.ceildiv(rows * width, 256), threads=256) as block:
            for lane in T.Parallel(256):
                index = block * 256 + lane
                if index < rows * width:
                    row, column = index // width, index % width
                    if column < left_width:
                        out[row, column] = left[row * left_width + column]
                    else:
                        out[row, column] = right[
                            row * right_width + column - left_width
                        ]
        return out

    return compute
