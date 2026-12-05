"""TileLang readers for the tiled NF12 matrix layout."""

CUDA_SOURCE = r"""
extern "C" __device__ __forceinline__ float nf12_read(
    const unsigned char* packed,
    const short* escapes,
    const unsigned char* exp_base,
    int row,
    int column,
    int stride
) {
    const int nb = row >> 4;
    const int kb = column >> 6;
    const int atom = (column & 63) >> 4;
    const int lane = ((row & 7) << 2) + ((column & 7) >> 1);
    const int half = (row & 15) >> 3;
    const int side = (column & 15) >> 3;
    const int pair = column & 1;
    const int slot = (side << 2) + (half << 1) + pair;
    const int base = nb * stride * 16 + kb * 1536;
    const int meta_base = base + 16 * lane + 4 * atom;
    const unsigned int m0 = packed[meta_base];
    const unsigned int m1 = packed[meta_base + 1];
    const unsigned int m2 = packed[meta_base + 2];
    const unsigned int m3 = packed[meta_base + 3];
    const bool escaped = (m0 | m1 | m2 | m3) == 0;
    const int pair_index = slot >> 1;
    const unsigned int meta = pair_index == 0 ? m0 : pair_index == 1 ? m1 : pair_index == 2 ? m2 : m3;
    const int low_base = base + 16 * lane + 8 * (atom & 1) + slot;
    const int low_address = low_base + 512 + (atom >> 1) * 512;
    const unsigned int low = packed[low_address];
    const unsigned int sign = (slot & 1) ? ((meta >> 6) & 1) : ((meta >> 7) & 1);
    const unsigned int offset = (slot & 1) ? ((meta >> 3) & 7) : (meta & 7);
    const unsigned int high = (sign << 7) | ((unsigned int)exp_base[0] + offset);
    unsigned int bits = (high << 8) | low;
    if (escaped) {
        const int escape_base = base + 512 + (atom >> 1) * 512 + 16 * lane + 8 * (atom & 1);
        const unsigned int index = (unsigned int)packed[escape_base]
            | ((unsigned int)packed[escape_base + 1] << 8)
            | ((unsigned int)packed[escape_base + 2] << 16)
            | ((unsigned int)packed[escape_base + 3] << 24);
        bits = (unsigned int)(unsigned short)escapes[index * 8 + slot];
    }
    return __uint_as_float(bits << 16);
}
"""


def bind(shape, *, escapes=1, exp_base=0, **_options):
    import tilelang.language as T

    from akas.quantization.formats import Codec
    from akas.quantization.weights.nf12.definition import FORMAT

    rows, depth = shape
    storage = FORMAT.storage(shape, escapes=escapes, exp_base=exp_base, provider="cuda")
    stride = depth * 3 // 2

    @T.macro
    def read(encoded, row, column):
        return T.call_extern(
            "float32",
            "nf12_read",
            T.address_of(encoded[0][0]),
            T.address_of(encoded[1][0, 0]),
            T.address_of(encoded[2][0]),
            row,
            column,
            stride,
        )

    @T.macro
    def read_tile(encoded, tile, row, column):
        for i, j in T.Parallel(tile.shape[0], tile.shape[1]):
            tile[i, j] = read(encoded, row + i, column + j)

    return Codec(storage, read, read_tile)


def dequantize(spec, schedule, *, provider="cuda"):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.weights.nf12.definition import FORMAT

    p = {**spec.parameters, **schedule}
    rows, depth = p["rows"], p["depth"]
    escapes, exp_base = p.get("escapes", 1), p.get("exp_base", 0)
    codec = FORMAT.bind(
        (rows, depth),
        provider=provider,
        escapes=escapes,
        exp_base=exp_base,
    )
    packed, escape_values, bases = codec.storage.buffers

    @kernel
    def compute(
        w: Tensor(packed.shape, packed.dtype),
        escapes: Tensor(escape_values.shape, escape_values.dtype),
        exp_base: Tensor(bases.shape, bases.dtype),
    ) -> Tensor((rows, depth), "float32"):
        out = output((rows, depth), "float32")
        with T.Kernel(rows, T.ceildiv(depth, 256), threads=256) as (row, tile):
            T.import_source(CUDA_SOURCE)
            for lane in T.Parallel(256):
                column = tile * 256 + lane
                if column < depth:
                    out[row, column] = codec.read((w, escapes, exp_base), row, column)
        return out

    return compute
