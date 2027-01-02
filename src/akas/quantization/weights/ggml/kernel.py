"""Shared TileLang computations for ggml."""

from akas.quantization.storage.ggml import ENCODINGS


def resolve(name):
    """Resolve one shared codec helper without widening the module interface."""
    return globals()[name]


def weight_storage(kind, elements, *, packed_words=False):
    if kind not in ENCODINGS:
        raise ValueError(f"unsupported GGML encoding: {kind}")
    _, block, size = ENCODINGS[kind]
    if type(elements) is not int or elements <= 0 or elements % block:
        raise ValueError(
            f"GGML {ENCODINGS[kind][0]} requires whole blocks of {block} values"
        )
    if kind in (0, 1):
        return (elements, "float16" if kind == 1 else "float32")
    count = elements // block * size
    if packed_words:
        return ((count + 3) // 4, "uint32")
    return (count, "uint8")


def integer_layout(shape, *, prepacked=False):
    """Derived Q4_0 word cache used by packed integer consumers."""
    from math import prod

    from akas.memory.state import BufferSpec
    from akas.quantization.formats import Storage

    if not prepacked:
        weight_storage(2, shape[-1])
        count, dtype = weight_storage(2, prod(shape), packed_words=True)
        return Storage(BufferSpec((count,), dtype))
    weight_storage(2, shape[-1])
    return Storage(BufferSpec((prod(shape) // 32 * 9,), "uint32"))


def weight_decoder(kind, depth, *, packed_words=False):
    """Inline the exact GGML scalar decoder into a caller's TIRx function."""
    if kind == 30:
        return bf16_decoder(depth, packed_words=packed_words)
    if kind == 3:
        return q4_1_decoder(depth, packed_words=packed_words)
    if kind == 13:
        return q5_decoder(depth, packed_words=packed_words)
    import tilelang.language as T

    _, block, size = ENCODINGS[kind]

    @T.macro
    def byte(w, base, offset):
        if packed_words:
            return w[(base + offset) // 4] >> (base + offset) % 4 * 8 & T.uint32(255)
        else:
            return T.cast(w[base + offset], "uint32")

    @T.macro
    def half(w, base, offset):
        bits = byte(w, base, offset) | byte(w, base, offset + 1) << 8
        if packed_words:
            return T.call_extern("float32", "tensor_unpack_f16", bits)
        else:
            return T.cast(T.reinterpret("float16", T.cast(bits, "uint16")), "float32")

    @T.macro
    def signed(value):
        if packed_words:
            return T.cast(
                T.cast(value, "int32")
                - T.if_then_else(T.cast(value, "int32") >= 128, 256, 0),
                "float32",
            )
        else:
            return T.cast(T.reinterpret("int8", T.cast(value, "uint8")), "float32")

    @T.macro
    def read_weight(w, row, col):
        if kind in (0, 1):
            return T.cast(w[row * depth + col], "float32")
        else:
            base = (row * depth + col) // block * size
            j = col % block
            if kind == 2:
                return half(w, base, 0) * (
                    T.cast(byte(w, base, 2 + j % 16) >> 4 * (j // 16) & 15, "float32")
                    - 8
                )
            elif kind == 8:
                return half(w, base, 0) * signed(byte(w, base, 2 + j))
            elif kind == 12:
                group = j // 32
                scale = T.if_then_else(
                    group < 4,
                    byte(w, base, 4 + group) & 63,
                    byte(w, base, 8 + group) & 15 | byte(w, base, group) >> 6 << 4,
                )
                minimum = T.if_then_else(
                    group < 4,
                    byte(w, base, 8 + group) & 63,
                    byte(w, base, 8 + group) >> 4 | byte(w, base, 4 + group) >> 6 << 4,
                )
                quant = (
                    byte(w, base, 16 + j // 64 * 32 + j % 32) >> 4 * (group % 2) & 15
                )
                return half(w, base, 0) * T.cast(scale, "float32") * T.cast(
                    quant, "float32"
                ) - half(w, base, 2) * T.cast(minimum, "float32")
            elif kind == 14:
                group = j % 128 // 32
                low = byte(w, base, j // 128 * 64 + group % 2 * 32 + j % 32)
                high = byte(w, base, 128 + j // 128 * 32 + j % 32)
                quant = low >> 4 * (group // 2) & 15 | (high >> 2 * group & 3) << 4
                scale = byte(w, base, 192 + j // 16)
                return (
                    half(w, base, 208) * signed(scale) * (T.cast(quant, "float32") - 32)
                )
            else:
                raise ValueError("unsupported GGML encoding")

    return read_weight


def bf16_decoder(depth, *, packed_words=False):
    """Decode a BF16 word directly into its FP32 bit representation."""
    import tilelang.language as T

    @T.macro
    def read_bf16(w, row, col):
        index = row * depth + col
        if packed_words:
            bits = (w[index // 2] >> (index % 2 * 16)) & T.uint32(65535)
        else:
            bits = T.cast(w[index * 2], "uint32") | (
                T.cast(w[index * 2 + 1], "uint32") << 8
            )
        return T.reinterpret("float32", bits << 16)

    return read_bf16


def q4_1_decoder(depth, *, packed_words=False):
    """Affine nibble blocks, additive to the retained GGML inline computations."""
    import tilelang.language as T

    @T.macro
    def byte(w, base, offset):
        if packed_words:
            return w[(base + offset) // 4] >> (base + offset) % 4 * 8 & T.uint32(255)
        else:
            return T.cast(w[base + offset], "uint32")

    @T.macro
    def half(w, base, offset):
        bits = byte(w, base, offset) | byte(w, base, offset + 1) << 8
        if packed_words:
            return T.call_extern("float32", "tensor_unpack_f16", bits)
        else:
            return T.cast(T.reinterpret("float16", T.cast(bits, "uint16")), "float32")

    @T.macro
    def read_weight_q4_1(w, row, col):
        base = (row * depth + col) // 32 * 20
        j = col % 32
        return half(w, base, 0) * T.cast(
            byte(w, base, 4 + j % 16) >> 4 * (j // 16) & 15, "float32"
        ) + half(w, base, 2)

    return read_weight_q4_1


def prepack_host(data):
    """Aligned signed-byte blocks and an exact F32 scale (36 bytes per block).

    This derived cache doubles Q4_0 storage; it does not change its values.
    Eight words retain the low-16/high-16 element order, then one scale word.
    """
    import numpy as np

    raw = np.asarray(data, dtype=np.uint8).reshape(-1)
    if raw.size % 18:
        raise ValueError("incomplete Q4_0 cache block")
    blocks = raw.reshape(-1, 18)
    result = np.empty((len(blocks), 9), np.uint32)
    signed = (
        np.concatenate((blocks[:, 2:] & 15, blocks[:, 2:] >> 4), axis=1).astype(
            np.int16
        )
        - 8
    ).astype(np.int8)
    result[:, :8] = signed.view(np.uint32)
    result[:, 8] = (
        blocks[:, :2].copy().view("<f2").astype("<f4").reshape(-1).view(np.uint32)
    )
    return result.reshape(-1)


def decode_host(data, kind):
    import numpy as np

    TYPES = ENCODINGS

    raw = np.asarray(data, dtype=np.uint8).reshape(-1)
    if kind not in TYPES:
        raise ValueError(f"unsupported GGML type {kind}")
    _, block, width = TYPES[kind]
    if raw.size % width:
        raise ValueError("incomplete quantized block")
    if kind in (0, 1):
        return raw.view("<f4" if kind == 0 else "<f2").astype(np.float32)
    if kind == 30:
        return (raw.view("<u2").astype("uint32") << 16).view("float32")
    x = raw.reshape(-1, width)
    if kind == 40:
        from akas.quantization.weights.nvfp4.kernel import unpack_gguf
        from akas.quantization.weights.nvfp4.validation import decode_rows

        return decode_rows(
            unpack_gguf(x, scales=False), unpack_gguf(x, scales=True), 1, 1
        ).reshape(-1)
    if kind == 3:
        d = x[:, :2].copy().view("<f2").astype(np.float32)
        minimum = x[:, 2:4].copy().view("<f2").astype(np.float32)
        q = np.concatenate((x[:, 4:] & 15, x[:, 4:] >> 4), axis=1).astype(np.float32)
        return (d * q + minimum).reshape(-1)
    if kind in (2, 8):
        d = x[:, :2].copy().view("<f2").astype(np.float32)
        if kind == 8:
            q = x[:, 2:].view(np.int8).astype(np.float32)
        else:
            q = (
                np.concatenate((x[:, 2:] & 15, x[:, 2:] >> 4), axis=1).astype(
                    np.float32
                )
                - 8
            )
        return (d * q).reshape(-1)
    if kind in (12, 13):
        d = x[:, :2].copy().view("<f2").astype(np.float32)
        minimum = x[:, 2:4].copy().view("<f2").astype(np.float32)
        packed = x[:, 4:16]
        scales = []
        mins = []
        for j in range(8):
            scales.append(
                packed[:, j] & 63
                if j < 4
                else (packed[:, j + 4] & 15) | ((packed[:, j - 4] >> 6) << 4)
            )
            mins.append(
                packed[:, j + 4] & 63
                if j < 4
                else (packed[:, j + 4] >> 4) | ((packed[:, j] >> 6) << 4)
            )
        q = x[:, 16 if kind == 12 else 48 :].reshape(-1, 4, 32)
        q = np.stack((q & 15, q >> 4), axis=2).reshape(-1, 8, 32).astype(np.float32)
        if kind == 13:
            high = (x[:, None, 16:48] >> np.arange(8, dtype="uint8")[None, :, None]) & 1
            q += high.astype("float32") * 16
        result = (
            d[:, None, :] * np.stack(scales, axis=1)[:, :, None] * q
            - minimum[:, None, :] * np.stack(mins, axis=1)[:, :, None]
        )
        return result.reshape(-1)
    d = x[:, 208:210].copy().view("<f2").astype(np.float32)
    result = np.empty((len(x), 256), np.float32)
    for half in range(2):
        low = x[:, half * 64 : half * 64 + 64]
        high = x[:, 128 + half * 32 : 160 + half * 32]
        scales = x[:, 192 + half * 8 : 200 + half * 8].view(np.int8).astype(np.float32)
        for group in range(4):
            nibble = low[:, (group % 2) * 32 : (group % 2 + 1) * 32]
            q = ((nibble & 15) if group < 2 else nibble >> 4) | (
                ((high >> (2 * group)) & 3) << 4
            )
            scale = np.repeat(scales[:, group * 2 : group * 2 + 2], 16, axis=1)
            result[:, half * 128 + group * 32 : half * 128 + (group + 1) * 32] = (
                d * scale * (q.astype(np.float32) - 32)
            )
    return result.reshape(-1)


def dequantize(spec, schedule, *, provider):
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.formats import get

    p = {**spec.parameters, **schedule}
    rows, depth = p["r"], p["k"]
    encoding = p["type"]
    binding = get("weights", "ggml").bind(
        (rows, depth),
        provider=provider,
        encoding=encoding,
        **(dict(layout=p["weight_layout"]) if "weight_layout" in p else {}),
    )
    values = binding.storage.values
    read = binding.read
    dtype = p.get("output_dtype", "float32")
    if dtype not in ("float16", "float32"):
        raise ValueError("dequantization output must be F16 or F32")
    from akas.quantization.storage.rounding import round_values

    rounded = round_values("float16")

    @kernel
    def compute(w: Tensor(values.shape, values.dtype)) -> Tensor((rows, depth), dtype):
        out = output((rows, depth), dtype)
        with T.Kernel(T.ceildiv(rows * depth, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < rows * depth:
                    value = read((w,), index // depth, index % depth)
                    out[index // depth, index % depth] = (
                        rounded(value) if dtype == "float16" else value
                    )
        return out

    return compute


def q5_decoder(depth, *, packed_words=False):
    """Q5_K reader, additive to the retained optimized GGML computations."""
    import tilelang.language as T

    @T.macro
    def byte(w, base, offset):
        if packed_words:
            return w[(base + offset) // 4] >> (base + offset) % 4 * 8 & T.uint32(255)
        else:
            return T.cast(w[base + offset], "uint32")

    @T.macro
    def half(w, base, offset):
        bits = byte(w, base, offset) | byte(w, base, offset + 1) << 8
        if packed_words:
            return T.call_extern("float32", "tensor_unpack_f16", bits)
        else:
            return T.cast(T.reinterpret("float16", T.cast(bits, "uint16")), "float32")

    @T.macro
    def read_weight_q5(w, row, col):
        base = (row * depth + col) // 256 * 176
        j = col % 256
        group = j // 32
        scale = T.if_then_else(
            group < 4,
            byte(w, base, 4 + group) & 63,
            byte(w, base, 8 + group) & 15 | byte(w, base, group) >> 6 << 4,
        )
        minimum = T.if_then_else(
            group < 4,
            byte(w, base, 8 + group) & 63,
            byte(w, base, 8 + group) >> 4 | byte(w, base, 4 + group) >> 6 << 4,
        )
        low = byte(w, base, 48 + j // 64 * 32 + j % 32)
        high = byte(w, base, 16 + j % 32)
        quant = (low >> (4 * (group % 2)) & 15) | ((high >> group & 1) << 4)
        return half(w, base, 0) * T.cast(scale, "float32") * T.cast(
            quant, "float32"
        ) - half(w, base, 2) * T.cast(minimum, "float32")

    return read_weight_q5


def repack_host(data, *, source="raw", target="planar", encoding=2):
    """Reversibly separate GGML payloads and scales without changing a bit.

    The returned contiguous array has the original byte count. Source storage
    is borrowed and never modified; at most one tensor-sized destination lives
    alongside it. This is a byte permutation, not numerical quantization.
    """
    import numpy as np

    if encoding not in (2, 8):
        raise ValueError("planar conversion requires Q4_0 or Q8_0")
    if source not in ("raw", "planar") or target not in ("raw", "planar"):
        raise ValueError("GGML layout must be raw or planar")
    _, _, size = ENCODINGS[encoding]
    payload = size - 2
    raw = np.ascontiguousarray(data).view("uint8").reshape(-1)
    if not raw.size or raw.size % size:
        raise ValueError(f"GGML layout conversion requires whole {size}-byte blocks")
    if source == target:
        return raw
    plane = raw.size // size * payload
    result = np.empty_like(raw)
    if source == "raw":
        blocks = raw.reshape(-1, size)
        result[:plane].reshape(-1, payload)[:] = blocks[:, 2:]
        result[plane:].reshape(-1, 2)[:] = blocks[:, :2]
    else:
        blocks = result.reshape(-1, size)
        blocks[:, 2:] = raw[:plane].reshape(-1, payload)
        blocks[:, :2] = raw[plane:].reshape(-1, 2)
    return result


def planar_reader(shape):
    """One shared F32 reader over separated Q4_0 bytes and unchanged F16 scales."""
    from math import prod
    import tilelang.language as T
    from akas.quantization.storage.rounding import half_bits

    depth = shape[-1]
    blocks = prod(shape) // 32
    words_count = blocks * 18 // 4
    unpack = half_bits()

    @T.macro
    def read(encoded, row, column):
        words = T.meta_var(T.view(encoded[0], (words_count,), dtype="uint32"))
        block = row * (depth // 32) + column // 32
        scale_address = blocks * 16 + block * 2
        scale = unpack(
            words[scale_address // 4] >> (scale_address % 4 * 8) & T.uint32(65535)
        )
        packed = words[block * 4 + column % 16 // 4]
        bits = packed >> (column % 4 * 8 + column % 32 // 16 * 4) & T.uint32(15)
        return (T.cast(bits, "float32") - 8) * scale

    return read


# Shared SIMT decode helpers used by operation kernels.
def gemv_terms(p, *, fast_q4, lanes, row_count, dot_q4, dot_q6):
    """Format-specific lane products; the operation owns launch and reduction."""
    import tilelang.language as T
    from akas.quantization.storage.packing import packed_loads
    from .kernel import weight_decoder

    k, q = (p["k"], p["type"])
    planar = p.get("weight_layout", "raw") == "planar"
    if planar and (q != 2 or not fast_q4):
        raise ValueError("planar dense GEMV requires whole packed Q4_0 blocks")
    blocks = p["o"] * k // 32
    byte, half_value, word_value = packed_loads()
    decoder = weight_decoder(q, k, packed_words=True)

    @T.macro
    def q4k_term(acc: T.Ref, x, w, base, tile, lane, scale, minimum, d, dmin):
        half = tile % 2
        group = lane // 4
        offset = base + 16 + half * 64 + group // 2 * 32 + lane % 4 * 8
        shift = 4 * (group % 2)
        low = word_value(w, offset)
        high = word_value(w, offset + 4)
        index = tile * 128 + lane * 8
        left0 = T.call_extern(
            "float32x4", "vec4<f32>", x[index], x[index + 1], x[index + 2], x[index + 3]
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[index + 4],
            x[index + 5],
            x[index + 6],
            x[index + 7],
        )
        q0 = T.cast(low >> shift & 15, "float32")
        q1 = T.cast(low >> 8 + shift & 15, "float32")
        q2 = T.cast(low >> 16 + shift & 15, "float32")
        q3 = T.cast(low >> 24 + shift & 15, "float32")
        q4 = T.cast(high >> shift & 15, "float32")
        q5 = T.cast(high >> 8 + shift & 15, "float32")
        q6 = T.cast(high >> 16 + shift & 15, "float32")
        q7 = T.cast(high >> 24 + shift & 15, "float32")
        right0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            d * scale * q0 - dmin * minimum,
            d * scale * q1 - dmin * minimum,
            d * scale * q2 - dmin * minimum,
            d * scale * q3 - dmin * minimum,
        )
        right1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            d * scale * q4 - dmin * minimum,
            d * scale * q5 - dmin * minimum,
            d * scale * q6 - dmin * minimum,
            d * scale * q7 - dmin * minimum,
        )
        acc = acc + T.call_extern("float32", "dot", left0, right0)
        acc = acc + T.call_extern("float32", "dot", left1, right1)

    @T.macro
    def q5k_term(acc: T.Ref, x, w, base, tile, lane, scale, minimum, d, dmin):
        group = tile % 2 * 4 + lane // 4
        offset = base + 48 + group // 2 * 32 + lane % 4 * 8
        shift = 4 * (group % 2)
        low = word_value(w, offset)
        high = word_value(w, offset + 4)
        high_bits = word_value(w, base + 16 + lane % 4 * 8)
        high_bits_hi = word_value(w, base + 20 + lane % 4 * 8)
        index = tile * 128 + lane * 8
        left0 = T.call_extern(
            "float32x4", "vec4<f32>", x[index], x[index + 1], x[index + 2], x[index + 3]
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[index + 4],
            x[index + 5],
            x[index + 6],
            x[index + 7],
        )
        q0 = (
            T.cast(low >> shift & 15, "float32")
            + T.cast(high_bits >> group & 1, "float32") * 16
        )
        q1 = (
            T.cast(low >> 8 + shift & 15, "float32")
            + T.cast(high_bits >> 8 + group & 1, "float32") * 16
        )
        q2 = (
            T.cast(low >> 16 + shift & 15, "float32")
            + T.cast(high_bits >> 16 + group & 1, "float32") * 16
        )
        q3 = (
            T.cast(low >> 24 + shift & 15, "float32")
            + T.cast(high_bits >> 24 + group & 1, "float32") * 16
        )
        q4 = (
            T.cast(high >> shift & 15, "float32")
            + T.cast(high_bits_hi >> group & 1, "float32") * 16
        )
        q5 = (
            T.cast(high >> 8 + shift & 15, "float32")
            + T.cast(high_bits_hi >> 8 + group & 1, "float32") * 16
        )
        q6 = (
            T.cast(high >> 16 + shift & 15, "float32")
            + T.cast(high_bits_hi >> 16 + group & 1, "float32") * 16
        )
        q7 = (
            T.cast(high >> 24 + shift & 15, "float32")
            + T.cast(high_bits_hi >> 24 + group & 1, "float32") * 16
        )
        right0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            d * scale * q0 - dmin * minimum,
            d * scale * q1 - dmin * minimum,
            d * scale * q2 - dmin * minimum,
            d * scale * q3 - dmin * minimum,
        )
        right1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            d * scale * q4 - dmin * minimum,
            d * scale * q5 - dmin * minimum,
            d * scale * q6 - dmin * minimum,
            d * scale * q7 - dmin * minimum,
        )
        acc = acc + T.call_extern("float32", "dot", left0, right0)
        acc = acc + T.call_extern("float32", "dot", left1, right1)

    def q4_terms(acc, x, index, scale, packed, slot):
        if dot_q4:
            for component in range(2):
                vector_term(acc[slot][0], x, index, scale, packed, component)
        else:
            for component in range(4):
                chain = component if p.get("gemv_accumulators", 1) == 4 else slot
                scalar_term(
                    acc[chain][0], x, index + component, scale, packed, component * 8, 0
                )
                scalar_term(
                    acc[chain][0],
                    x,
                    index + component,
                    scale,
                    packed,
                    component * 8 + 4,
                    16,
                )

    def q6_terms(acc, x, w, base, tile, lane, slot, scale):
        if dot_q6 and lanes == 16:
            for half in range(2):
                q6_pair(acc[slot][0], x, w, base, tile, lane, half, scale)
            return
        for segment in range(32 // lanes):
            logical_lane = lane + segment * lanes
            if dot_q6:
                for half in range(2):
                    q6_vector(acc[slot][0], x, w, base, tile, logical_lane, half, scale)
            else:
                for group in range(8):
                    q6_scalar(
                        acc[slot][0], x, w, base, tile, logical_lane, group, scale
                    )

    @T.macro
    def scalar_term(acc: T.Ref, x, index, scale, packed, shift, offset):
        acc = acc + x[index + offset] * (
            scale * (T.cast(packed >> shift & 15, "float32") - 8)
        )

    @T.macro
    def vector_term(acc: T.Ref, x, index, scale, packed, component):
        left = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[index + component * 16],
            x[index + component * 16 + 1],
            x[index + component * 16 + 2],
            x[index + component * 16 + 3],
        )
        right = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(packed >> component * 4 & 15, "float32") - 8,
            T.cast(packed >> 8 + component * 4 & 15, "float32") - 8,
            T.cast(packed >> 16 + component * 4 & 15, "float32") - 8,
            T.cast(packed >> 24 + component * 4 & 15, "float32") - 8,
        )
        acc = acc + scale * T.call_extern("float32", "dot", left, right)

    @T.macro
    def q6_scalar(acc: T.Ref, x, w, base, tile, lane, group, scale):
        low = byte(w, base + (group // 4 * 2 + group % 2) * 32 + lane)
        high = byte(w, base + 128 + group // 4 * 32 + lane)
        bits = byte(w, base + 192 + group * 2 + lane // 16)
        signed_scale = T.cast(
            T.cast(bits, "int32")
            - T.if_then_else(T.cast(bits, "int32") >= 128, 256, 0),
            "float32",
        )
        value = low >> 4 * (group % 4 // 2) & 15 | (high >> 2 * (group % 4) & 3) << 4
        acc = acc + x[tile * 256 + group * 32 + lane] * (
            scale * signed_scale * (T.cast(value, "float32") - 32)
        )

    @T.macro
    def q6_pair(acc: T.Ref, x, w, base, tile, lane, half, scale):
        low = word_value(w, base + half * 64 + lane // 8 % 2 * 32 + lane % 8 * 4)
        high = word_value(w, base + 128 + half * 32 + lane % 8 * 4)
        j = tile * 256 + half * 128 + lane * 4
        left0 = T.call_extern(
            "float32x4", "vec4<f32>", x[j], x[j + 1], x[j + 2], x[j + 3]
        )
        left1 = T.call_extern(
            "float32x4", "vec4<f32>", x[j + 64], x[j + 65], x[j + 66], x[j + 67]
        )
        low_shift = lane // 16 * 4
        high_shift = lane // 8 * 2
        right0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(low >> low_shift & 15 | (high >> high_shift & 3) << 4, "float32")
            - 32,
            T.cast(
                low >> 8 + low_shift & 15 | (high >> 8 + high_shift & 3) << 4, "float32"
            )
            - 32,
            T.cast(
                low >> 16 + low_shift & 15 | (high >> 16 + high_shift & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                low >> 24 + low_shift & 15 | (high >> 24 + high_shift & 3) << 4,
                "float32",
            )
            - 32,
        )
        right1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(
                low >> low_shift + 4 & 15 | (high >> high_shift + 4 & 3) << 4, "float32"
            )
            - 32,
            T.cast(
                low >> 8 + low_shift + 4 & 15 | (high >> 8 + high_shift + 4 & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                low >> 16 + low_shift + 4 & 15 | (high >> 16 + high_shift + 4 & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                low >> 24 + low_shift + 4 & 15 | (high >> 24 + high_shift + 4 & 3) << 4,
                "float32",
            )
            - 32,
        )
        bits0 = byte(w, base + 192 + half * 8 + lane // 4)
        bits1 = byte(w, base + 192 + half * 8 + 4 + lane // 4)
        signed0 = T.cast((T.cast(bits0, "int32") ^ 128) - 128, "float32")
        signed1 = T.cast((T.cast(bits1, "int32") ^ 128) - 128, "float32")
        acc = acc + scale * signed0 * T.call_extern("float32", "dot", left0, right0)
        acc = acc + scale * signed1 * T.call_extern("float32", "dot", left1, right1)

    @T.macro
    def q6_vector(acc: T.Ref, x, w, base, tile, lane, half, scale):
        low = word_value(w, base + half * 64 + lane // 8 % 2 * 32 + lane % 8 * 4)
        high = word_value(w, base + 128 + half * 32 + lane % 8 * 4)
        j = tile * 256 + half * 128 + lane * 4
        left = T.call_extern(
            "float32x4", "vec4<f32>", x[j], x[j + 1], x[j + 2], x[j + 3]
        )
        right = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(
                low >> lane // 16 * 4 & 15 | (high >> lane // 8 * 2 & 3) << 4, "float32"
            )
            - 32,
            T.cast(
                low >> 8 + lane // 16 * 4 & 15 | (high >> 8 + lane // 8 * 2 & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                low >> 16 + lane // 16 * 4 & 15 | (high >> 16 + lane // 8 * 2 & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                low >> 24 + lane // 16 * 4 & 15 | (high >> 24 + lane // 8 * 2 & 3) << 4,
                "float32",
            )
            - 32,
        )
        bits = byte(w, base + 192 + half * 8 + lane // 4)
        signed_scale = T.cast(
            T.cast(bits, "int32")
            - T.if_then_else(T.cast(bits, "int32") >= 128, 256, 0),
            "float32",
        )
        acc = acc + scale * signed_scale * T.call_extern("float32", "dot", left, right)

    @T.macro
    def update_native(acc: T.Ref, x, w, tile, lane, row, bx):
        index = tile * 128 + lane * 4
        left = T.call_extern(
            "float32x4", "vec4<f32>", x[index], x[index + 1], x[index + 2], x[index + 3]
        )
        base = (bx * 4 + row) * k + index
        right = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(w[base], "float32"),
            T.cast(w[base + 1], "float32"),
            T.cast(w[base + 2], "float32"),
            T.cast(w[base + 3], "float32"),
        )
        acc = acc + T.call_extern("float32", "dot", left, right)

    @T.macro
    def update_scalar(acc: T.Ref, x, w, tile, lane, row, bx):
        acc = acc + x[tile * 32 + lane] * decoder(
            w, bx * row_count + row, tile * 32 + lane
        )

    @T.macro
    def compute(acc, x, w, tile, lane, row, bx, slot):
        if fast_q4:
            block = (bx * row_count + row) * (k // 32) + tile * (lanes // 4) + lane // 4
            if planar:
                scale = T.call_extern(
                    "float32",
                    "tensor_unpack_f16",
                    w[blocks * 4 + block // 2] >> block % 2 * 16 & T.uint32(65535),
                )
                packed = w[block * 4 + lane % 4]
            else:
                base = block * 18
                scale = half_value(w, base)
                packed = word_value(w, base + 2 + lane % 4 * 4)
            index = tile * (lanes * 8) + lane // 4 * 32 + lane % 4 * 4
            q4_terms(acc, x, index, scale, packed, slot)
        elif q == 12:
            base = ((bx * row_count + row) * (k // 256) + tile // 2) * 144
            group = tile % 2 * 4 + lane // 4
            scale = T.if_then_else(
                group < 4,
                byte(w, base + 4 + group) & 63,
                byte(w, base + 8 + group) & 15 | byte(w, base + group) >> 6 << 4,
            )
            minimum = T.if_then_else(
                group < 4,
                byte(w, base + 8 + group) & 63,
                byte(w, base + 8 + group) >> 4 | byte(w, base + 4 + group) >> 6 << 4,
            )
            q4k_term(
                acc[slot][0],
                x,
                w,
                base,
                tile,
                lane,
                T.cast(scale, "float32"),
                T.cast(minimum, "float32"),
                half_value(w, base),
                half_value(w, base + 2),
            )
        elif q == 13:
            base = ((bx * row_count + row) * (k // 256) + tile // 2) * 176
            group = tile % 2 * 4 + lane // 4
            scale = T.if_then_else(
                group < 4,
                byte(w, base + 4 + group) & 63,
                byte(w, base + 8 + group) & 15 | byte(w, base + group) >> 6 << 4,
            )
            minimum = T.if_then_else(
                group < 4,
                byte(w, base + 8 + group) & 63,
                byte(w, base + 8 + group) >> 4 | byte(w, base + 4 + group) >> 6 << 4,
            )
            q5k_term(
                acc[slot][0],
                x,
                w,
                base,
                tile,
                lane,
                T.cast(scale, "float32"),
                T.cast(minimum, "float32"),
                half_value(w, base),
                half_value(w, base + 2),
            )
        elif q == 14:
            base = ((bx * row_count + row) * (k // 256) + tile) * 210
            scale = half_value(w, base + 208)
            q6_terms(acc, x, w, base, tile, lane, slot, scale)
        elif q in (0, 1) and k % 128 == 0:
            update_native(acc[slot][0], x, w, tile, lane, row, bx)
        elif q == 2:
            base = ((bx * row_count + row) * (k // 32) + tile) * 18
            scale = half_value(w, base)
            packed = byte(w, base + 2 + lane)
            scalar_term(acc[slot][0], x, tile * 32 + lane, scale, packed, 0, 0)
            scalar_term(acc[slot][0], x, tile * 32 + lane, scale, packed, 4, 16)
        else:
            update_scalar(acc[slot][0], x, w, tile, lane, row, bx)

    return compute


def integer_rhs(shape, *, prepacked=False, layout="raw"):
    """Q4_0 logical words/scales for an integer matrix consumer."""
    k = shape[-1]
    blocks = shape[0] * k // 32
    if layout not in ("raw", "planar") or (prepacked and layout != "raw"):
        raise ValueError("invalid Q4_0 integer consumer layout")
    storage = integer_layout(shape, prepacked=prepacked)
    import tilelang.language as T
    from akas.quantization.storage.packing import packed_loads

    byte, half_value, word_value = packed_loads()

    @T.macro
    def read_word(w, col, block, word):
        if prepacked:
            return w[(col * (k // 32) + block) * 9 + word]
        elif layout == "planar":
            return w[(col * (k // 32) + block) * 4 + word]
        else:
            return word_value(w, (col * (k // 32) + block) * 18 + 2 + word * 4)

    @T.macro
    def read_scale(w, col, block):
        if prepacked:
            return T.reinterpret("float32", w[(col * (k // 32) + block) * 9 + 8])
        elif layout == "planar":
            return half_value(w, blocks * 16 + (col * (k // 32) + block) * 2)
        else:
            return half_value(w, (col * (k // 32) + block) * 18)

    return (storage, read_word, read_scale)


def q8_aligned_words(raw):
    """Keep signed coefficients and promote the block scale to aligned words."""
    import numpy as np

    blocks = raw.view("uint8").reshape(-1, 34)
    aligned = np.empty((len(blocks), 9), dtype="uint32")
    aligned[:, :8].view("uint8")[:] = blocks[:, 2:]
    scales = np.ascontiguousarray(blocks[:, :2]).view("<f2").reshape(-1)
    aligned[:, 8] = scales.astype("float32").view("uint32")
    return aligned.reshape(-1)


def q8_integer_rhs(shape, *, aligned=False):
    """Expose the original signed Q8_0 words and half block scales."""
    import tilelang.language as T
    from akas.quantization.storage.packing import packed_loads

    columns, depth = shape
    size = (
        columns * depth // 32 * 9
        if aligned
        else weight_storage(8, columns * depth, packed_words=True)[0]
    )
    _, half_at, word_at = packed_loads()

    @T.macro
    def word(w, column, block, index):
        if aligned:
            return w[(column * (depth // 32) + block) * 9 + index]
        else:
            return word_at(w, (column * (depth // 32) + block) * 34 + 2 + index * 4)

    @T.macro
    def scale(w, column, block):
        if aligned:
            return T.reinterpret("float32", w[(column * (depth // 32) + block) * 9 + 8])
        else:
            return half_at(w, (column * (depth // 32) + block) * 34)

    return (size, word, scale)


def q8_dot(k, o):
    """Packed Q8 activation × Q4_0 weight dot with inline correction sums."""
    if k <= 0 or k % 128:
        raise ValueError(
            "packed Q8 dot requires depth divisible by 128; use quantized_linear for other shapes"
        )
    import tilelang.language as T
    from akas.kernels.reductions import segmented_reduce
    from akas.quantization.storage.packing import packed_loads

    lanes = 16
    segmented = segmented_reduce(lanes)
    byte, half_value, word_value = packed_loads()

    @T.macro
    def dot(x, scales, sums, w, out):
        with T.Kernel(T.ceildiv(o, 8), threads=128) as bx:
            tx = T.get_thread_binding()
            row = tx // lanes
            lane = tx % lanes
            accum = T.alloc_var("float32")
            scratch = T.alloc_shared((128,), "float32")
            accum = 0
            if bx * 8 + row < o:
                for tile in T.serial(k // 128):
                    block = tile * 4 + lane // 4
                    base = ((bx * 8 + row) * (k // 32) + block) * 18
                    packed = word_value(w, base + 2 + lane % 4 * 4)
                    low = T.call_extern(
                        "int32",
                        "dot4I8Packed",
                        packed & T.uint32(252645135),
                        x[block * 8 + lane % 4],
                    )
                    high = T.call_extern(
                        "int32",
                        "dot4I8Packed",
                        packed >> 4 & T.uint32(252645135),
                        x[block * 8 + lane % 4 + 4],
                    )
                    accum = accum + T.cast(
                        low + high - 2 * sums[block], "float32"
                    ) * scales[block] * half_value(w, base)
            segmented(accum, scratch, tx, lane)
            if (lane == 0) & (bx * 8 + row < o):
                out[bx * 8 + row] = scratch[tx]

    return dot


def q8_vector_dot(depth):
    """Four signed Q8_0 coefficients per lane with the original block scale."""
    import tilelang.language as T
    from akas.quantization.storage.packing import packed_loads

    _, scale_at, word_at = packed_loads()

    @T.macro
    def signed(word, shift):
        return T.cast(T.reinterpret("int32", word << shift) >> 24, "float32")

    @T.macro
    def product(x, w, column, index):
        base = (column * (depth // 32) + index // 32) * 34
        word = word_at(w, base + 2 + index % 32)
        values = T.call_extern(
            "float32x4", "vec4<f32>", x[index], x[index + 1], x[index + 2], x[index + 3]
        )
        coefficients = T.call_extern(
            "float32x4",
            "vec4<f32>",
            signed(word, 24),
            signed(word, 16),
            signed(word, 8),
            signed(word, 0),
        )
        return scale_at(w, base) * T.call_extern("float32", "dot", values, coefficients)

    return product


# Shared packed dot-product specializations.
def packed_dot_float(shape):
    """A 32-lane, 256-channel tile with original F32 coefficients/operands."""
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import vector
    from akas.quantization.storage.packing import packed_loads

    byte, half, word = packed_loads()
    depth = shape[-1]
    row_bytes = depth // 32 * 18

    def activation(x, channel):
        return vector([x[channel + i] for i in range(4)])

    def coefficients(packed, scale, offset):
        return vector(
            [
                (T.cast(packed >> i * 8 + offset & 15, "float32") - 8) * scale
                for i in range(4)
            ]
        )

    @T.macro
    def dot(encoded, x, offset, tile, lane, row, previous):
        base = row * row_bytes + (tile * 8 + lane // 4) * 18
        scale = half(encoded[0], base)
        packed = word(encoded[0], base + 2 + lane % 4 * 4)
        channel = offset + tile * 256 + lane // 4 * 32 + lane % 4 * 4
        lo = activation(x, channel)
        hi = activation(x, channel + 16)
        low = coefficients(packed, scale, 0)
        high = coefficients(packed, scale, 4)
        return previous + (
            T.call_extern("float32", "dot", lo, low)
            + T.call_extern("float32", "dot", hi, high)
        )

    return dot


def planar_dot_float(shape):
    """A 32-lane, 256-channel tile with original F32 coefficients/operands."""
    from math import prod
    import tilelang.language as T
    from tensor.compiler.simt.schedules.registers import vector
    from akas.quantization.storage.packing import packed_loads

    byte, half, word = packed_loads()
    depth = shape[-1]
    scales_offset = prod(shape) // 2

    def activation(x, channel):
        return vector([x[channel + i] for i in range(4)])

    def coefficients(packed, scale, offset):
        return vector(
            [
                (T.cast(packed >> i * 8 + offset & 15, "float32") - 8) * scale
                for i in range(4)
            ]
        )

    @T.macro
    def dot(encoded, x, offset, tile, lane, row, previous):
        block = row * (depth // 32) + tile * 8 + lane // 4
        scale = half(encoded[0], scales_offset + block * 2)
        packed = encoded[0][block * 4 + lane % 4]
        channel = offset + tile * 256 + lane // 4 * 32 + lane % 4 * 4
        lo = activation(x, channel)
        hi = activation(x, channel + 16)
        low = coefficients(packed, scale, 0)
        high = coefficients(packed, scale, 4)
        return previous + (
            T.call_extern("float32", "dot", lo, low)
            + T.call_extern("float32", "dot", hi, high)
        )

    return dot
