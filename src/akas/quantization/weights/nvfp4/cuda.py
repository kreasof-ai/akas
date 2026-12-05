"""CUDA decodes aligned NVFP4 words into matrix operand tiles."""

from .definition import IMPLEMENTATIONS as IMPLEMENTATIONS
from .kernel import bind as portable, dequantize as dequantize

CAPABILITIES = ("read", "read_tile", "dot_float", "stage_tile")


def bind(shape, *, tile_major=False):
    import tilelang.language as T

    from akas.memory.state import BufferSpec
    from akas.quantization.formats import Codec
    from akas.quantization.weights.cuda import aligned_pair_tile, tile_major_pair_tile

    fallback = portable(shape)
    experts, rows, depth = shape
    fallback_tile = fallback.require("read_tile")

    @T.macro
    def read_tile_tile_major(encoded, tile, row, column):
        # Tile-major weight bank repacked at a fixed grain (64x64) at load time.
        # A (height, width) tile is assembled from whole grain units (larger width
        # spans adjacent k-units, contiguous in the layout). Same decode math as
        # read_tile (bit-exact); only the global addressing changes.
        expert = row // rows
        if (
            tile.shape[1] % 8 == 0
            and column % 8 == 0
            and expert < experts
            and (row + tile.shape[0] - 1) // rows == expert
            and tile.shape[0] % 64 == 0
            and tile.shape[1] % 64 == 0
        ):
            height, width = tile.shape[0], tile.shape[1]
            nbx_g = rows // 64  # grain row-blocks per expert
            nbk_g = depth // 64  # grain k-blocks per expert
            unit_words = 64 * (64 // 8)  # packed words per grain tile
            unit_scales = 64 * (64 // 16)  # scale bytes per grain tile
            row_units = height // 64
            k_units = width // 64
            words = T.meta_var(
                T.Tensor(
                    (experts * nbx_g * nbk_g * unit_words,), "uint32", encoded[0].data
                )
            )
            scales = T.meta_var(
                T.Tensor(
                    (experts * nbx_g * nbk_g * unit_scales,), "uint8", encoded[1].data
                )
            )
            bx = (row % rows) // height  # kernel row-block index
            k_block = column // width  # kernel k-block index
            outer = T.alloc_var("float32")
            outer = encoded[2][expert] / encoded[3][0]
            for i, j in T.Parallel(height, width // 8):
                k = column + j * 8
                if k < depth:
                    # Locate the grain unit holding (row+i, k) and the offset within it.
                    gi = i // 64  # grain row-unit within the tile
                    gk = (j * 8) // 64  # grain k-unit within the tile
                    ii = i % 64  # row within the grain unit
                    unit = (expert * nbx_g + bx * row_units + gi) * nbk_g + (
                        k_block * k_units + gk
                    )
                    packed = words[
                        unit * unit_words + ii * (64 // 8) + ((j * 8) % 64) // 8
                    ]
                    scale = T.cast(
                        T.reinterpret(
                            "float8_e4m3fn",
                            scales[
                                unit * unit_scales
                                + ii * (64 // 16)
                                + ((j * 8) % 64) // 16
                            ],
                        ),
                        "float32",
                    )
                    for lane in T.unroll(8):
                        nibble = T.cast((packed >> (4 * lane)) & 15, "int32")
                        magnitude = (
                            T.cast(
                                (T.uint32(0xC8643210) >> (4 * (nibble & 7))) & 15,
                                "float32",
                            )
                            * 0.5
                        )
                        value = T.if_then_else(nibble < 8, magnitude, -magnitude)
                        tile[i, j * 8 + lane] = (value * scale) * outer
                else:
                    for lane in T.unroll(8):
                        tile[i, j * 8 + lane] = 0
        else:
            fallback_tile(encoded, tile, row, column)

    @T.macro
    def read_tile(encoded, tile, row, column):
        expert = row // rows
        if (
            tile.shape[1] % 8 == 0
            and column % 8 == 0
            and expert < experts
            and (row + tile.shape[0] - 1) // rows == expert
        ):
            # The declared storage and these views have identical byte counts.
            words = T.meta_var(
                T.Tensor((experts * rows, depth // 8), "uint32", encoded[0].data)
            )
            scales = T.meta_var(
                T.Tensor((experts * rows, depth // 16), "uint8", encoded[1].data)
            )
            outer = T.alloc_var("float32")
            outer = encoded[2][expert] / encoded[3][0]
            for i, j in T.Parallel(tile.shape[0], tile.shape[1] // 8):
                out_row = row + i
                k = column + j * 8
                if k < depth:
                    packed = words[out_row, k // 8]
                    scale = T.cast(
                        T.reinterpret("float8_e4m3fn", scales[out_row, k // 16]),
                        "float32",
                    )
                    for lane in T.unroll(8):
                        nibble = T.cast((packed >> (4 * lane)) & 15, "int32")
                        # Each nibble stores twice the corresponding E2M1 magnitude.
                        magnitude = (
                            T.cast(
                                (T.uint32(0xC8643210) >> (4 * (nibble & 7))) & 15,
                                "float32",
                            )
                            * 0.5
                        )
                        value = T.if_then_else(nibble < 8, magnitude, -magnitude)
                        tile[i, j * 8 + lane] = (value * scale) * outer
                else:
                    for lane in T.unroll(8):
                        tile[i, j * 8 + lane] = 0
        else:
            fallback_tile(encoded, tile, row, column)

    @T.macro
    def dot_float(encoded, x, offset, tile, lane, row, previous):
        words = T.meta_var(
            T.Tensor((experts * rows, depth // 8), "uint32", encoded[0].data)
        )
        scales = T.meta_var(
            T.Tensor((experts * rows, depth // 16), "uint8", encoded[1].data)
        )
        channel = (tile * 32 + lane) * 8
        acc = T.alloc_var("float32")
        acc = previous
        if channel < depth:
            packed = words[row, channel // 8]
            scale = T.cast(
                T.reinterpret("float8_e4m3fn", scales[row, channel // 16]),
                "float32",
            )
            outer = encoded[2][row // rows] / encoded[3][0]
            for i in T.unroll(8):
                nibble = T.cast((packed >> (4 * i)) & 15, "int32")
                magnitude = (
                    T.cast(
                        (T.uint32(0xC8643210) >> (4 * (nibble & 7))) & 15,
                        "float32",
                    )
                    * 0.5
                )
                signed_value = T.if_then_else(nibble < 8, magnitude, -magnitude)
                coefficient = T.cast(
                    T.cast((signed_value * scale) * outer, "bfloat16"), "float32"
                )
                acc = T.ieee_fmaf(
                    T.cast(x[offset + channel + i], "float32"), coefficient, acc
                )
        return acc

    @T.macro
    def decode_scale(bits):
        return bits

    @T.macro
    def prepare(encoded, expert, cache):
        outer = encoded[2][expert] / encoded[3][0]
        for i, j in T.Parallel(128, 8):
            scale = T.cast(
                T.reinterpret("float8_e4m3fn", T.cast(i, "uint8")), "float32"
            )
            magnitude = T.cast((T.uint32(0xC8643210) >> (4 * j)) & 15, "float32") * 0.5
            cache[i, j] = T.reinterpret(
                "uint16", T.cast((magnitude * scale) * outer, "bfloat16")
            )

    @T.macro
    def decode_pair(word, scale, cache):
        index = T.cast(scale, "uint32")
        signs = ((word & 8) << 12) | ((word & 128) << 24)
        scale_sign = T.if_then_else(index & 128 != 0, T.uint32(0x80008000), T.uint32(0))
        lo = T.cast(cache[index & 127, word & 7], "uint32")
        hi = T.cast(cache[index & 127, (word >> 4) & 7], "uint32")
        return (lo | (hi << 16)) ^ signs ^ scale_sign

    pair_tile = tile_major_pair_tile if tile_major else aligned_pair_tile
    return Codec(
        fallback.storage,
        fallback.read,
        read_tile_tile_major if tile_major else read_tile,
        dot_float=dot_float,
        stage_tile=pair_tile(
            shape,
            8,
            16,
            decode_scale,
            decode_pair,
            lookup=(BufferSpec((128, 8), "uint16"), prepare),
        ),
    )


def bind_tile_major_decode(shape):
    """Read one packed row-vector product from 64x64 tile-major NVFP4 storage."""
    import tilelang.language as T

    from akas.quantization.formats import Codec

    fallback = portable(shape)
    experts, rows, depth = shape
    row_blocks, depth_blocks = rows // 64, depth // 64

    @T.macro
    def dot_float(encoded, x, offset, tile, lane, row, previous):
        words = T.meta_var(
            T.Tensor(
                (experts * row_blocks * depth_blocks * 512,), "uint32", encoded[0].data
            )
        )
        scales = T.meta_var(
            T.Tensor(
                (experts * row_blocks * depth_blocks * 256,), "uint8", encoded[1].data
            )
        )
        channel = (tile * 32 + lane) * 8
        safe_channel = T.min(channel, depth - 8)
        expert = row // rows
        output_row = row % rows
        unit = (expert * row_blocks + output_row // 64) * depth_blocks + (
            safe_channel // 64
        )
        packed = words[unit * 512 + (output_row % 64) * 8 + (safe_channel % 64) // 8]
        scale = T.cast(
            T.reinterpret(
                "float8_e4m3fn",
                scales[unit * 256 + (output_row % 64) * 4 + (safe_channel % 64) // 16],
            ),
            "float32",
        )
        outer = encoded[2][expert] / encoded[3][0]
        acc = T.alloc_var("float32")
        acc = previous
        if channel < depth:
            for i in T.unroll(8):
                nibble = T.cast((packed >> (4 * i)) & 15, "int32")
                magnitude = (
                    T.cast(
                        (T.uint32(0xC8643210) >> (4 * (nibble & 7))) & 15,
                        "float32",
                    )
                    * 0.5
                )
                signed_value = T.if_then_else(nibble < 8, magnitude, -magnitude)
                coefficient = T.cast(
                    T.cast((signed_value * scale) * outer, "bfloat16"), "float32"
                )
                acc = T.ieee_fmaf(
                    T.cast(x[offset + channel + i], "float32"), coefficient, acc
                )
        return acc

    return Codec(
        fallback.storage,
        fallback.read,
        fallback.require("read_tile"),
        dot_float=dot_float,
    )
