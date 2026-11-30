"""CUDA staging for packed weight operands with separate block scales."""


def tile_major_pair_tile(
    shape, values_per_word, group, decode_scale, decode_pair, *, lookup=None, grain=64
):
    """Stage packed words/scales from a tile-major weight bank, coalesced.

    The weight bank is repacked at load time into ``grain x grain`` tiles laid out
    tile-major (``[expert][row_block][k_block][row_in_tile][k_word]``), unlike the
    GGUF row-major layout that ``aligned_pair_tile`` reads with a strided gather.
    A kernel tile of any ``(height, width)`` multiple of ``grain`` is assembled from
    whole ``grain`` units: larger ``width`` spans adjacent k-units (contiguous in the
    layout), larger ``height`` spans stacked row-blocks. The decode arithmetic is
    identical (``decode_pair``/``decode_scale``); only global-memory addressing
    changes, so output is bit-exact. ``grain`` is the fixed repack granularity chosen
    at upload time and must divide every scheduled tile dimension.
    """
    import tilelang.language as T
    from akas.memory.state import BufferSpec
    from akas.quantization.formats import StagedTile

    experts, rows, depth = shape
    bits = 32 // values_per_word
    if rows % grain or depth % grain:
        raise ValueError("tile-major repack grain must divide rows and depth")
    grain_words = grain // values_per_word  # packed words per grain-tile row
    grain_scales = grain // group  # scale bytes per grain-tile row
    nbx_g = rows // grain  # grain row-blocks per expert
    nbk_g = depth // grain  # grain k-blocks per expert
    unit_words = grain * grain_words  # packed words per grain tile
    unit_scales = grain * grain_scales  # scale bytes per grain tile

    def tile(tile_shape, dtype):
        height, width = tile_shape
        if (
            dtype != "bfloat16"
            or rows % height
            or depth % width
            or width % group
            or height % grain
            or width % grain
        ):
            raise ValueError("packed MMA needs whole tiles and scale blocks")
        packed_width = width // values_per_word
        scale_width = width // group
        storage = BufferSpec((height, packed_width), "uint32")
        metadata = BufferSpec((height, scale_width), "uint8" if lookup else "float32")
        row_units = height // grain  # grain row-blocks this tile spans
        k_units = width // grain  # grain k-blocks this tile spans

        @T.macro
        def load(encoded, packed, scales, row, channel):
            # row = expert*rows + bx*height ; channel = k_block*width
            expert = row // rows
            bx = (row % rows) // height  # kernel row-block index
            k_block = channel // width  # kernel k-block index
            words = T.meta_var(
                T.Tensor(
                    (experts * nbx_g * nbk_g * unit_words,), "uint32", encoded[0].data
                )
            )
            blocks = T.meta_var(
                T.Tensor(
                    (experts * nbx_g * nbk_g * unit_scales,), "uint8", encoded[1].data
                )
            )

            if row_units == 1 and k_units == 1:
                # Single grain unit: the whole tile is one flat contiguous span.
                # Use a vectorized 128-bit coalesced copy.
                unit = (expert * nbx_g + bx) * nbk_g + k_block
                flat = T.meta_var(
                    T.Tensor((height * packed_width,), "uint32", packed.data)
                )
                T.copy(
                    words[unit * unit_words : (unit + 1) * unit_words],
                    flat,
                    coalesced_width=4,
                )
                sflat = T.meta_var(
                    T.Tensor((height * scale_width,), "uint8", scales.data)
                )
                for i in T.Parallel(unit_scales):
                    sflat[i] = decode_scale(blocks[unit * unit_scales + i])
            else:
                # Assemble a multi-grain tile from whole grain units. Each unit
                # (ru, ku) is contiguous in the repacked bank; larger width spans
                # adjacent k-units (contiguous), larger height spans row-blocks.
                for ru, ku, i, j in T.Parallel(row_units, k_units, grain, grain_words):
                    unit = (expert * nbx_g + bx * row_units + ru) * nbk_g + (
                        k_block * k_units + ku
                    )
                    packed[ru * grain + i, ku * grain_words + j] = words[
                        unit * unit_words + i * grain_words + j
                    ]
                for ru, ku, i, j in T.Parallel(row_units, k_units, grain, grain_scales):
                    unit = (expert * nbx_g + bx * row_units + ru) * nbk_g + (
                        k_block * k_units + ku
                    )
                    scales[ru * grain + i, ku * grain_scales + j] = decode_scale(
                        blocks[unit * unit_scales + i * grain_scales + j]
                    )

        @T.macro
        def pair(packed, scales, cache, row, channel):
            word = packed[row, channel // values_per_word]
            scale = scales[row, channel // group]
            return decode_pair(
                word >> ((channel % values_per_word) * bits), scale, cache
            )

        return StagedTile(storage, load, pair, metadata=metadata, lookup=lookup)

    return tile


def aligned_pair_tile(
    shape, values_per_word, group, decode_scale, decode_pair, *, lookup=None
):
    """Stage packed words and scales, then read pairs in MMA lane order."""
    import tilelang.language as T
    from akas.memory.state import BufferSpec
    from akas.quantization.formats import StagedTile

    experts, rows, depth = shape
    bits = 32 // values_per_word

    def tile(tile_shape, dtype):
        height, width = tile_shape
        if dtype != "bfloat16" or rows % height or depth % width or width % group:
            raise ValueError("packed MMA needs whole tiles and scale blocks")
        packed_width = width // values_per_word
        scale_width = width // group
        storage = BufferSpec((height, packed_width), "uint32")
        metadata = BufferSpec((height, scale_width), "uint8" if lookup else "float32")

        @T.macro
        def load(encoded, packed, scales, row, channel):
            words = T.meta_var(
                T.Tensor(
                    (experts * rows, depth // values_per_word),
                    "uint32",
                    encoded[0].data,
                )
            )
            blocks = T.meta_var(
                T.Tensor((experts * rows, depth // group), "uint8", encoded[1].data)
            )
            start = channel // values_per_word
            group_start = channel // group
            T.copy(words[row : row + height, start : start + packed_width], packed)
            for i, j in T.Parallel(height, scale_width):
                scales[i, j] = decode_scale(blocks[row + i, group_start + j])

        @T.macro
        def pair(packed, scales, cache, row, channel):
            word = packed[row, channel // values_per_word]
            scale = scales[row, channel // group]
            return decode_pair(
                word >> ((channel % values_per_word) * bits), scale, cache
            )

        return StagedTile(storage, load, pair, metadata=metadata, lookup=lookup)

    return tile
