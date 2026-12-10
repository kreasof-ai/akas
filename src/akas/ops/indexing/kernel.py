"""Shared TileLang computations for indexing."""

from collections.abc import Mapping
from akas.kernels.spec import KernelSpec
from akas.kernels.kernel import Tensor, kernel, output


def clear_rows(spec: KernelSpec, schedule: Mapping[str, object]):
    p = {**spec.parameters, **schedule}
    import tilelang.language as T

    rows, pool, width = (p["rows"], p["pool"], p["width"])
    dtype, threads = (p["dtype"], p.get("threads", 256))
    if any((type(n) is not int or n < 1 for n in (rows, pool, width, threads))):
        raise ValueError("row geometry must contain positive integers")

    @kernel
    def compute(
        mapping: Tensor((rows,), "int32"), state: Tensor((pool, width), dtype)
    ) -> Tensor((pool, width), dtype):
        with T.Kernel(rows, T.ceildiv(width, threads), threads=threads) as (row, tile):
            request = mapping[row]
            if (request >= 0) & (request < pool):
                for i in T.Parallel(threads):
                    col = tile * threads + i
                    if col < width:
                        state[request, col] = 0
        return state

    return compute


def clear_rows_tiled(spec, schedule):
    """Clear a large request-major state without exceeding grid dimensions."""
    p = {**spec.parameters, **schedule}
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel

    rows, pool, width = (p["rows"], p["pool"], p["width"])
    dtype, threads = (p["dtype"], p.get("threads", 256))
    if any((type(n) is not int or n < 1 for n in (rows, pool, width, threads))):
        raise ValueError("row geometry must contain positive integers")
    factor = max(1, (width + threads * 65535 - 1) // (threads * 65535))

    @kernel
    def compute(
        mapping: Tensor((rows,), "int32"), state: Tensor((pool, width), dtype)
    ) -> Tensor((pool, width), dtype):
        with T.Kernel(rows, T.ceildiv(width, threads * factor), threads=threads) as (
            row,
            tile,
        ):
            request = mapping[row]
            if (request >= 0) & (request < pool):
                for step in T.serial(factor):
                    for i in T.Parallel(threads):
                        col = (tile * factor + step) * threads + i
                        if col < width:
                            state[request, col] = 0
        return state

    return compute


def select_token(spec, schedule):
    """Gather one token per request from a flattened request/token matrix."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, width, index = (p[n] for n in ("r", "chunk", "c", "index"))
    if not 0 <= index < chunk:
        raise ValueError("token index exceeds the block")

    @kernel
    def compute(x: Tensor((rows * chunk * width,), "float32")) -> Tensor(
        (rows * width,), "float32"
    ):
        out = output((rows * width,), "float32")
        with T.Kernel(rows, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < width:
                    out[row * width + column] = x[
                        (row * chunk + index) * width + column
                    ]
        return out

    return compute


def concatenate(spec, schedule):
    """Concatenate two row-major feature matrices into a fresh result."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, left_width, right_width = (p[n] for n in ("r", "left", "right"))
    width = left_width + right_width

    @kernel
    def compute(
        left: Tensor((rows * left_width,), "float32"),
        right: Tensor((rows * right_width,), "float32"),
    ) -> Tensor((rows * width,), "float32"):
        out = output((rows * width,), "float32")
        with T.Kernel(T.ceildiv(rows * width, 256), threads=256) as block:
            for lane in T.Parallel(256):
                index = block * 256 + lane
                if index < rows * width:
                    row, column = index // width, index % width
                    if column < left_width:
                        out[index] = left[row * left_width + column]
                    else:
                        out[index] = right[row * right_width + column - left_width]
        return out

    return compute


def replace_token(spec, schedule):
    """Return a token block with one column replaced, preserving the source."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, chunk, index = (p[n] for n in ("r", "chunk", "index"))
    if not 0 <= index < chunk:
        raise ValueError("token index exceeds the block")

    @kernel
    def compute(
        x: Tensor((rows * chunk,), "int32"), token: Tensor((rows,), "int32")
    ) -> Tensor((rows * chunk,), "int32"):
        out = output((rows * chunk,), "int32")
        with T.Kernel(T.ceildiv(rows * chunk, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < rows * chunk:
                    out[i] = T.if_then_else(i % chunk == index, token[i // chunk], x[i])
        return out

    return compute


def zeros(spec, schedule):
    """Create a zero-filled matrix."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, columns = (p[n] for n in ("r", "c"))

    @kernel
    def compute() -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(rows, T.ceildiv(columns, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < columns:
                    out[row, column] = 0
        return out

    return compute


def slice_columns(spec, schedule):
    """Copy a contiguous column range from a row-major matrix."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, columns, start, width = (p[n] for n in ("r", "c", "start", "width"))

    @kernel
    def compute(
        x: Tensor((rows, columns), "float32"),
    ) -> Tensor((rows, width), "float32"):
        out = output((rows, width), "float32")
        with T.Kernel(rows, T.ceildiv(width, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < width:
                    out[row, column] = x[row, start + column]
        return out

    return compute


def interleave_rows(spec, schedule):
    """Move channel groups into consecutive rows while preserving order."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, width, factor = (p[key] for key in ("r", "c", "factor"))
    if width % factor:
        raise ValueError("interleaved channels must divide evenly into rows")
    channels = width // factor

    @kernel
    def compute(x: Tensor((rows, width), "float32")) -> Tensor(
        (rows * factor, channels), "float32"
    ):
        out = output((rows * factor, channels), "float32")
        with T.Kernel(rows * factor, T.ceildiv(channels, 128), threads=128) as (
            row,
            tile,
        ):
            for lane in T.Parallel(128):
                column = tile * 128 + lane
                if column < channels:
                    out[row, column] = x[row // factor, column * factor + row % factor]
        return out

    return compute


def slice_rows(spec, schedule):
    """Copy a contiguous range of complete rows from a row-major matrix."""
    import tilelang.language as T

    p = {**spec.parameters, **schedule}
    rows, columns, start, count = (p[n] for n in ("r", "c", "start", "count"))
    dtype = p.get("dtype", "float32")
    if not 0 <= start < rows or not 1 <= count <= rows - start:
        raise ValueError("row slice exceeds the input matrix")

    @kernel
    def compute(x: Tensor((rows, columns), dtype)) -> Tensor((count, columns), dtype):
        out = output((count, columns), dtype)
        with T.Kernel(count, T.ceildiv(columns, 256), threads=256) as (row, tile):
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < columns:
                    out[row, column] = x[start + row, column]
        return out

    return compute
