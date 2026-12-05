"""Unpack low-nibble-first E2M1 and apply the two weight scales."""


def unpack_gguf(blocks, *, scales):
    """Convert GGML's 36-byte blocks to one native NVFP4 payload plane."""
    import numpy as np

    blocks = np.asarray(blocks, dtype="uint8")
    if blocks.shape[-1] % 36:
        raise ValueError("NVFP4 GGUF rows require whole 36-byte blocks")
    blocks = blocks.reshape(*blocks.shape[:-1], -1, 36)
    if scales:
        scale = blocks[..., :4]
        if np.any(scale >= 127):
            raise ValueError("invalid unsigned E4M3 weight scale")
        return np.ascontiguousarray(scale).reshape(*blocks.shape[:-2], -1)
    split = blocks[..., 4:].reshape(*blocks.shape[:-1], 4, 8)
    adjacent = np.empty((*split.shape[:-1], 8), dtype="uint8")
    adjacent[..., :4] = (split[..., 0:8:2] & 15) | (split[..., 1:8:2] << 4)
    adjacent[..., 4:] = (split[..., 0:8:2] >> 4) | (split[..., 1:8:2] & 240)
    return adjacent.reshape(*blocks.shape[:-2], -1)


def _tile_major(values, shape, width, *, grain):
    """Permute ``(experts*rows, width)`` row-major into grain-tile-major flat order.

    Pure byte permutation: ``[expert][row_block][k_block][row_in_tile][col_in_tile]``.
    ``width`` is the per-row element count (packed words or scale bytes) for one
    ``grain``-deep k-strip is ``width * grain // depth`` per grain tile.
    """
    import numpy as np

    experts, rows, depth = shape
    if rows % grain or depth % grain:
        raise ValueError("tile-major repack grain must divide rows and depth")
    nbx, nbk = rows // grain, depth // grain
    per = width * grain // depth  # elements per (grain row) x (grain k) tile row
    v6 = values.reshape(experts, nbx, grain, nbk, per)
    return np.ascontiguousarray(v6.transpose(0, 1, 3, 2, 4)).reshape(-1)


def repack_tile_major_words(words, shape, *, grain=64):
    """Reorder packed words ``(experts*rows, depth//8)`` uint32 to grain-tile-major."""
    experts, rows, depth = shape
    return _tile_major(words, shape, depth // 8, grain=grain)


def repack_tile_major_scales(scales, shape, *, grain=64):
    """Reorder scale bytes ``(experts*rows, depth//16)`` uint8 to grain-tile-major."""
    experts, rows, depth = shape
    return _tile_major(scales, shape, depth // 16, grain=grain)


def bind(shape):
    import tilelang.language as T

    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader
    from akas.quantization.storage.e4m3 import helpers
    from akas.quantization.weights.nvfp4.definition import FORMAT

    storage = FORMAT.storage(shape)
    _, rows, _ = shape
    _, decode = helpers()

    @T.macro
    def read(encoded, row, column):
        packed = encoded[0][row // rows, row % rows, column // 2]
        nibble = (packed >> ((column % 2) * 4)) & 15
        magnitude = T.cast(nibble & 7, "float32")
        magnitude = T.if_then_else(
            magnitude < 4,
            magnitude * 0.5,
            T.if_then_else(magnitude < 6, magnitude - 2.0, 2.0 * magnitude - 8.0),
        )
        value = T.if_then_else(nibble < 8, magnitude, -magnitude)
        scale = decode(encoded[1][row // rows, row % rows, column // 16])
        return value * scale * (encoded[2][row // rows] / encoded[3][0])

    return Codec(storage, read, bind_reader(read, shape)[1])


def dequantize(spec, schedule):
    """Decode selected rows of an NVFP4 bank without expanding the whole bank."""
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    shape = (p["experts"], p["rows"], p["depth"])
    experts, rows, depth = shape
    start, count = p["start"], p["count"]
    if not 0 <= start < start + count <= experts * rows:
        raise ValueError("invalid NVFP4 row range")
    read = bind(shape).read

    @kernel
    def compute(
        w: Tensor((experts, rows, depth // 2), "uint8"),
        scale: Tensor((experts, rows, depth // 16), "uint8"),
        amax: Tensor((experts,), "float32"),
        denominator: Tensor((1,), "float32"),
    ) -> Tensor((count, depth), "float32"):
        out = output((count, depth), "float32")
        with T.Kernel(count, T.ceildiv(depth, 128), threads=128) as (row, block):
            for lane in T.Parallel(128):
                col = block * 128 + lane
                if col < depth:
                    out[row, col] = read(
                        (w, scale, amax, denominator), start + row, col
                    )
        return out

    return compute
