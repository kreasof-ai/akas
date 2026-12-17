# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""WebGPU specializations and shared bindings for ggml."""

from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def decoder(encoding, depth):
    from akas.quantization.weights.ggml.kernel import weight_decoder

    return weight_decoder(encoding, depth, packed_words=True)


def bind(shape, *, encoding, layout="raw"):
    if layout == "planar":
        return planar_binding(shape, encoding=encoding)
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader
    from .definition import FORMAT

    storage = FORMAT.storage(shape, provider="webgpu", encoding=encoding)
    read, tile = bind_reader(decoder(encoding, shape[-1]), shape, separate=True)

    return Codec(
        storage,
        read,
        tile,
        dot_float=packed_dot_float(shape)
        if supports("dot_float", shape, encoding=encoding)
        else None,
    )


def gemv_terms(p, *, fast_q4, lanes, row_count, dot_q4, dot_q6):
    """Format-specific lane products; the operation owns launch and reduction."""
    import tilelang.language as T
    from akas.quantization.storage.packing import packed_loads
    from .kernel import weight_decoder

    k, q = p["k"], p["type"]
    planar = p.get("weight_layout", "raw") == "planar"
    if planar and (q != 2 or not fast_q4):
        raise ValueError("planar dense GEMV requires whole packed Q4_0 blocks")
    blocks = p["o"] * k // 32
    byte, half_value, word_value = packed_loads()
    decoder = weight_decoder(q, k, packed_words=True)

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q4k_term(acc: T.Ref, x, w, base, tile, lane, scale, minimum, d, dmin):
        half = tile % 2
        group = lane // 4
        offset = base + 16 + half * 64 + group // 2 * 32 + (lane % 4) * 8
        shift = 4 * (group % 2)
        low = word_value(w, offset)
        high = word_value(w, offset + 4)
        index = tile * 128 + lane * 8
        left0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[index],
            x[index + 1],
            x[index + 2],
            x[index + 3],
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[index + 4],
            x[index + 5],
            x[index + 6],
            x[index + 7],
        )
        q0 = T.cast((low >> shift) & 15, "float32")
        q1 = T.cast((low >> 8 + shift) & 15, "float32")
        q2 = T.cast((low >> 16 + shift) & 15, "float32")
        q3 = T.cast((low >> 24 + shift) & 15, "float32")
        q4 = T.cast((high >> shift) & 15, "float32")
        q5 = T.cast((high >> 8 + shift) & 15, "float32")
        q6 = T.cast((high >> 16 + shift) & 15, "float32")
        q7 = T.cast((high >> 24 + shift) & 15, "float32")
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

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q5k_term(acc: T.Ref, x, w, base, tile, lane, scale, minimum, d, dmin):
        group = (tile % 2) * 4 + lane // 4
        offset = base + 48 + (group // 2) * 32 + (lane % 4) * 8
        shift = 4 * (group % 2)
        low = word_value(w, offset)
        high = word_value(w, offset + 4)
        high_bits = word_value(w, base + 16 + (lane % 4) * 8)
        high_bits_hi = word_value(w, base + 20 + (lane % 4) * 8)
        index = tile * 128 + lane * 8
        left0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[index],
            x[index + 1],
            x[index + 2],
            x[index + 3],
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
            T.cast((low >> shift) & 15, "float32")
            + T.cast((high_bits >> group) & 1, "float32") * 16
        )
        q1 = (
            T.cast((low >> (8 + shift)) & 15, "float32")
            + T.cast((high_bits >> (8 + group)) & 1, "float32") * 16
        )
        q2 = (
            T.cast((low >> (16 + shift)) & 15, "float32")
            + T.cast((high_bits >> (16 + group)) & 1, "float32") * 16
        )
        q3 = (
            T.cast((low >> (24 + shift)) & 15, "float32")
            + T.cast((high_bits >> (24 + group)) & 1, "float32") * 16
        )
        q4 = (
            T.cast((high >> shift) & 15, "float32")
            + T.cast((high_bits_hi >> group) & 1, "float32") * 16
        )
        q5 = (
            T.cast((high >> (8 + shift)) & 15, "float32")
            + T.cast((high_bits_hi >> (8 + group)) & 1, "float32") * 16
        )
        q6 = (
            T.cast((high >> (16 + shift)) & 15, "float32")
            + T.cast((high_bits_hi >> (16 + group)) & 1, "float32") * 16
        )
        q7 = (
            T.cast((high >> (24 + shift)) & 15, "float32")
            + T.cast((high_bits_hi >> (24 + group)) & 1, "float32") * 16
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

    # DSPARK-EXPERIMENTAL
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

    # DSPARK-EXPERIMENTAL
    def q6_terms(acc, x, w, base, tile, lane, slot, scale):
        # A 16-lane subgroup owns both nibbles of each packed byte.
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

    # DSPARK-EXPERIMENTAL
    @T.macro
    def scalar_term(acc: T.Ref, x, index, scale, packed, shift, offset):
        acc = acc + x[index + offset] * (
            scale * (T.cast(packed >> shift & 15, "float32") - 8)
        )

    # DSPARK-EXPERIMENTAL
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

    # DSPARK-EXPERIMENTAL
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

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q6_pair(acc: T.Ref, x, w, base, tile, lane, half, scale):
        low = word_value(w, base + half * 64 + lane // 8 % 2 * 32 + lane % 8 * 4)
        high = word_value(w, base + 128 + half * 32 + lane % 8 * 4)
        j = tile * 256 + half * 128 + lane * 4
        left0 = T.call_extern(
            "float32x4", "vec4<f32>", x[j], x[j + 1], x[j + 2], x[j + 3]
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            x[j + 64],
            x[j + 65],
            x[j + 66],
            x[j + 67],
        )
        low_shift = lane // 16 * 4
        high_shift = lane // 8 * 2
        right0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(
                (low >> low_shift) & 15 | ((high >> high_shift) & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                (low >> (8 + low_shift)) & 15 | ((high >> (8 + high_shift)) & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                (low >> (16 + low_shift)) & 15 | ((high >> (16 + high_shift)) & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                (low >> (24 + low_shift)) & 15 | ((high >> (24 + high_shift)) & 3) << 4,
                "float32",
            )
            - 32,
        )
        right1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            T.cast(
                (low >> (low_shift + 4)) & 15 | ((high >> (high_shift + 4)) & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                (low >> (8 + low_shift + 4)) & 15
                | ((high >> (8 + high_shift + 4)) & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                (low >> (16 + low_shift + 4)) & 15
                | ((high >> (16 + high_shift + 4)) & 3) << 4,
                "float32",
            )
            - 32,
            T.cast(
                (low >> (24 + low_shift + 4)) & 15
                | ((high >> (24 + high_shift + 4)) & 3) << 4,
                "float32",
            )
            - 32,
        )
        bits0 = byte(w, base + 192 + half * 8 + lane // 4)
        bits1 = byte(w, base + 192 + half * 8 + 4 + lane // 4)
        signed0 = T.cast(
            (T.cast(bits0, "int32") ^ 128) - 128,
            "float32",
        )
        signed1 = T.cast(
            (T.cast(bits1, "int32") ^ 128) - 128,
            "float32",
        )
        acc = acc + scale * signed0 * T.call_extern("float32", "dot", left0, right0)
        acc = acc + scale * signed1 * T.call_extern("float32", "dot", left1, right1)

    # DSPARK-EXPERIMENTAL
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

    # DSPARK-EXPERIMENTAL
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

    # DSPARK-EXPERIMENTAL
    @T.macro
    def update_scalar(acc: T.Ref, x, w, tile, lane, row, bx):
        acc = acc + x[tile * 32 + lane] * decoder(
            w, bx * row_count + row, tile * 32 + lane
        )

    # DSPARK-EXPERIMENTAL
    @T.macro
    def compute(acc, x, w, tile, lane, row, bx, slot):
        if fast_q4:
            block = (bx * row_count + row) * (k // 32) + tile * (lanes // 4) + lane // 4
            if planar:
                scale = T.call_extern(
                    "float32",
                    "tensor_unpack_f16",
                    w[blocks * 4 + block // 2] >> (block % 2 * 16) & T.uint32(65535),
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
            group = (tile % 2) * 4 + lane // 4
            scale = T.if_then_else(
                group < 4,
                byte(w, base + 4 + group) & 63,
                (byte(w, base + 8 + group) & 15) | (byte(w, base + group) >> 6 << 4),
            )
            minimum = T.if_then_else(
                group < 4,
                byte(w, base + 8 + group) & 63,
                (byte(w, base + 8 + group) >> 4)
                | (byte(w, base + 4 + group) >> 6 << 4),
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
            group = (tile % 2) * 4 + lane // 4
            scale = T.if_then_else(
                group < 4,
                byte(w, base + 4 + group) & 63,
                (byte(w, base + 8 + group) & 15) | (byte(w, base + group) >> 6 << 4),
            )
            minimum = T.if_then_else(
                group < 4,
                byte(w, base + 8 + group) & 63,
                (byte(w, base + 8 + group) >> 4)
                | (byte(w, base + 4 + group) >> 6 << 4),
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


# DSPARK-EXPERIMENTAL
def gemv_terms_rounded(p, *, fast_q4, lanes, row_count, dot_q4, dot_q6):
    """Format-specific lane products; the operation owns launch and reduction."""
    import tilelang.language as T
    from akas.quantization.storage.packing import packed_loads
    from .kernel import weight_decoder

    k, q = p["k"], p["type"]
    planar = p.get("weight_layout", "raw") == "planar"
    if planar and (q != 2 or not fast_q4):
        raise ValueError("planar dense GEMV requires whole packed Q4_0 blocks")
    blocks = p["o"] * k // 32
    byte, half_value, word_value = packed_loads()
    decoder = weight_decoder(q, k, packed_words=True)
    rounded = True

    # DSPARK-EXPERIMENTAL
    def xv(value):
        return T.cast(T.cast(value, "float16"), "float32") if rounded else value

    # DSPARK-EXPERIMENTAL
    def wv(value):
        return T.cast(T.cast(value, "float16"), "float32") if rounded else value

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q4k_term(acc: T.Ref, x, w, base, tile, lane, row, scale, minimum, d, dmin):
        half = tile % 2
        group = lane // 4
        offset = base + 16 + half * 64 + group // 2 * 32 + (lane % 4) * 8
        shift = 4 * (group % 2)
        low = word_value(w, offset)
        high = word_value(w, offset + 4)
        index = tile * 128 + lane * 8
        left0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            xv(x[index]),
            xv(x[index + 1]),
            xv(x[index + 2]),
            xv(x[index + 3]),
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            xv(x[index + 4]),
            xv(x[index + 5]),
            xv(x[index + 6]),
            xv(x[index + 7]),
        )
        if rounded:
            right0 = T.call_extern(
                "float32x4",
                "vec4<f32>",
                wv(decoder(w, row, index)),
                wv(decoder(w, row, index + 1)),
                wv(decoder(w, row, index + 2)),
                wv(decoder(w, row, index + 3)),
            )
            right1 = T.call_extern(
                "float32x4",
                "vec4<f32>",
                wv(decoder(w, row, index + 4)),
                wv(decoder(w, row, index + 5)),
                wv(decoder(w, row, index + 6)),
                wv(decoder(w, row, index + 7)),
            )
        else:
            q0 = T.cast((low >> shift) & 15, "float32")
            q1 = T.cast((low >> 8 + shift) & 15, "float32")
            q2 = T.cast((low >> 16 + shift) & 15, "float32")
            q3 = T.cast((low >> 24 + shift) & 15, "float32")
            q4 = T.cast((high >> shift) & 15, "float32")
            q5 = T.cast((high >> 8 + shift) & 15, "float32")
            q6 = T.cast((high >> 16 + shift) & 15, "float32")
            q7 = T.cast((high >> 24 + shift) & 15, "float32")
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

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q5k_term(acc: T.Ref, x, w, base, tile, lane, row, scale, minimum, d, dmin):
        group = (tile % 2) * 4 + lane // 4
        offset = base + 48 + (group // 2) * 32 + (lane % 4) * 8
        shift = 4 * (group % 2)
        low = word_value(w, offset)
        high = word_value(w, offset + 4)
        high_bits = word_value(w, base + 16 + (lane % 4) * 8)
        high_bits_hi = word_value(w, base + 20 + (lane % 4) * 8)
        index = tile * 128 + lane * 8
        left0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            xv(x[index]),
            xv(x[index + 1]),
            xv(x[index + 2]),
            xv(x[index + 3]),
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            xv(x[index + 4]),
            xv(x[index + 5]),
            xv(x[index + 6]),
            xv(x[index + 7]),
        )
        if rounded:
            right0 = T.call_extern(
                "float32x4",
                "vec4<f32>",
                wv(decoder(w, row, index)),
                wv(decoder(w, row, index + 1)),
                wv(decoder(w, row, index + 2)),
                wv(decoder(w, row, index + 3)),
            )
            right1 = T.call_extern(
                "float32x4",
                "vec4<f32>",
                wv(decoder(w, row, index + 4)),
                wv(decoder(w, row, index + 5)),
                wv(decoder(w, row, index + 6)),
                wv(decoder(w, row, index + 7)),
            )
        else:
            q0 = (
                T.cast((low >> shift) & 15, "float32")
                + T.cast((high_bits >> group) & 1, "float32") * 16
            )
            q1 = (
                T.cast((low >> (8 + shift)) & 15, "float32")
                + T.cast((high_bits >> (8 + group)) & 1, "float32") * 16
            )
            q2 = (
                T.cast((low >> (16 + shift)) & 15, "float32")
                + T.cast((high_bits >> (16 + group)) & 1, "float32") * 16
            )
            q3 = (
                T.cast((low >> (24 + shift)) & 15, "float32")
                + T.cast((high_bits >> (24 + group)) & 1, "float32") * 16
            )
            q4 = (
                T.cast((high >> shift) & 15, "float32")
                + T.cast((high_bits_hi >> group) & 1, "float32") * 16
            )
            q5 = (
                T.cast((high >> (8 + shift)) & 15, "float32")
                + T.cast((high_bits_hi >> (8 + group)) & 1, "float32") * 16
            )
            q6 = (
                T.cast((high >> (16 + shift)) & 15, "float32")
                + T.cast((high_bits_hi >> (16 + group)) & 1, "float32") * 16
            )
            q7 = (
                T.cast((high >> (24 + shift)) & 15, "float32")
                + T.cast((high_bits_hi >> (24 + group)) & 1, "float32") * 16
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

    # DSPARK-EXPERIMENTAL
    def q4_terms(acc, x, w, row, index, scale, packed, slot):
        if dot_q4:
            for component in range(2):
                vector_term(acc[slot][0], x, w, row, index, scale, packed, component)
        else:
            for component in range(4):
                chain = component if p.get("gemv_accumulators", 1) == 4 else slot
                scalar_term(
                    acc[chain][0],
                    x,
                    w,
                    row,
                    index + component,
                    scale,
                    packed,
                    component * 8,
                    0,
                )
                scalar_term(
                    acc[chain][0],
                    x,
                    w,
                    row,
                    index + component,
                    scale,
                    packed,
                    component * 8 + 4,
                    16,
                )

    # DSPARK-EXPERIMENTAL
    def q6_terms(acc, x, w, base, tile, lane, row, slot, scale):
        # A 16-lane subgroup owns both nibbles of each packed byte.
        if dot_q6 and lanes == 16:
            for half in range(2):
                if rounded:
                    q6_pair_rounded(acc[slot][0], x, w, row, tile, lane, half)
                else:
                    q6_pair(acc[slot][0], x, w, base, tile, lane, half, scale)
            return
        for segment in range(32 // lanes):
            logical_lane = lane + segment * lanes
            if dot_q6:
                for half in range(2):
                    if rounded:
                        q6_vector_rounded(
                            acc[slot][0], x, w, row, tile, logical_lane, half
                        )
                    else:
                        q6_vector(
                            acc[slot][0], x, w, base, tile, logical_lane, half, scale
                        )
            else:
                for group in range(8):
                    if rounded:
                        q6_scalar_rounded(
                            acc[slot][0], x, w, row, tile, logical_lane, group
                        )
                    else:
                        q6_scalar(
                            acc[slot][0], x, w, base, tile, logical_lane, group, scale
                        )

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q6_pair_rounded(acc: T.Ref, x, w, row, tile, lane, half):
        j = tile * 256 + half * 128 + lane * 4
        acc = acc + xv(x[j]) * wv(decoder(w, row, j))
        acc = acc + xv(x[j + 1]) * wv(decoder(w, row, j + 1))
        acc = acc + xv(x[j + 2]) * wv(decoder(w, row, j + 2))
        acc = acc + xv(x[j + 3]) * wv(decoder(w, row, j + 3))
        acc = acc + xv(x[j + 64]) * wv(decoder(w, row, j + 64))
        acc = acc + xv(x[j + 65]) * wv(decoder(w, row, j + 65))
        acc = acc + xv(x[j + 66]) * wv(decoder(w, row, j + 66))
        acc = acc + xv(x[j + 67]) * wv(decoder(w, row, j + 67))

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q6_vector_rounded(acc: T.Ref, x, w, row, tile, lane, half):
        j = tile * 256 + half * 128 + lane * 4
        acc = acc + xv(x[j]) * wv(decoder(w, row, j))
        acc = acc + xv(x[j + 1]) * wv(decoder(w, row, j + 1))
        acc = acc + xv(x[j + 2]) * wv(decoder(w, row, j + 2))
        acc = acc + xv(x[j + 3]) * wv(decoder(w, row, j + 3))

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q6_scalar_rounded(acc: T.Ref, x, w, row, tile, lane, group):
        index = tile * 256 + group * 32 + lane
        acc = acc + xv(x[index]) * wv(decoder(w, row, index))

    # DSPARK-EXPERIMENTAL
    @T.macro
    def scalar_term(acc: T.Ref, x, w, row, index, scale, packed, shift, offset):
        if rounded:
            acc = acc + xv(x[index + offset]) * wv(decoder(w, row, index + offset))
        else:
            acc = acc + x[index + offset] * (
                scale * (T.cast(packed >> shift & 15, "float32") - 8)
            )

    # DSPARK-EXPERIMENTAL
    @T.macro
    def vector_term(acc: T.Ref, x, w, row, index, scale, packed, component):
        if rounded:
            left = T.call_extern(
                "float32x4",
                "vec4<f32>",
                xv(x[index + component * 16]),
                xv(x[index + component * 16 + 1]),
                xv(x[index + component * 16 + 2]),
                xv(x[index + component * 16 + 3]),
            )
            right = T.call_extern(
                "float32x4",
                "vec4<f32>",
                wv(decoder(w, row, index + component * 16)),
                wv(decoder(w, row, index + component * 16 + 1)),
                wv(decoder(w, row, index + component * 16 + 2)),
                wv(decoder(w, row, index + component * 16 + 3)),
            )
            acc = acc + T.call_extern("float32", "dot", left, right)
        else:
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

    # DSPARK-EXPERIMENTAL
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
        acc = acc + xv(x[tile * 256 + group * 32 + lane]) * wv(
            scale * signed_scale * (T.cast(value, "float32") - 32)
        )

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q6_pair(acc: T.Ref, x, w, base, tile, lane, half, scale):
        low = word_value(w, base + half * 64 + lane // 8 % 2 * 32 + lane % 8 * 4)
        high = word_value(w, base + 128 + half * 32 + lane % 8 * 4)
        j = tile * 256 + half * 128 + lane * 4
        left0 = T.call_extern(
            "float32x4", "vec4<f32>", xv(x[j]), xv(x[j + 1]), xv(x[j + 2]), xv(x[j + 3])
        )
        left1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            xv(x[j + 64]),
            xv(x[j + 65]),
            xv(x[j + 66]),
            xv(x[j + 67]),
        )
        low_shift = lane // 16 * 4
        high_shift = lane // 8 * 2
        bits0 = byte(w, base + 192 + half * 8 + lane // 4)
        bits1 = byte(w, base + 192 + half * 8 + 4 + lane // 4)
        signed0 = T.cast(
            (T.cast(bits0, "int32") ^ 128) - 128,
            "float32",
        )
        signed1 = T.cast(
            (T.cast(bits1, "int32") ^ 128) - 128,
            "float32",
        )
        right0 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            wv(
                scale
                * signed0
                * (
                    T.cast(
                        (low >> low_shift) & 15 | ((high >> high_shift) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed0
                * (
                    T.cast(
                        (low >> (8 + low_shift)) & 15
                        | ((high >> (8 + high_shift)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed0
                * (
                    T.cast(
                        (low >> (16 + low_shift)) & 15
                        | ((high >> (16 + high_shift)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed0
                * (
                    T.cast(
                        (low >> (24 + low_shift)) & 15
                        | ((high >> (24 + high_shift)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
        )
        right1 = T.call_extern(
            "float32x4",
            "vec4<f32>",
            wv(
                scale
                * signed1
                * (
                    T.cast(
                        (low >> (low_shift + 4)) & 15
                        | ((high >> (high_shift + 4)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed1
                * (
                    T.cast(
                        (low >> (8 + low_shift + 4)) & 15
                        | ((high >> (8 + high_shift + 4)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed1
                * (
                    T.cast(
                        (low >> (16 + low_shift + 4)) & 15
                        | ((high >> (16 + high_shift + 4)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed1
                * (
                    T.cast(
                        (low >> (24 + low_shift + 4)) & 15
                        | ((high >> (24 + high_shift + 4)) & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
        )
        acc = acc + T.call_extern("float32", "dot", left0, right0)
        acc = acc + T.call_extern("float32", "dot", left1, right1)

    # DSPARK-EXPERIMENTAL
    @T.macro
    def q6_vector(acc: T.Ref, x, w, base, tile, lane, half, scale):
        low = word_value(w, base + half * 64 + lane // 8 % 2 * 32 + lane % 8 * 4)
        high = word_value(w, base + 128 + half * 32 + lane % 8 * 4)
        j = tile * 256 + half * 128 + lane * 4
        left = T.call_extern(
            "float32x4", "vec4<f32>", xv(x[j]), xv(x[j + 1]), xv(x[j + 2]), xv(x[j + 3])
        )
        bits = byte(w, base + 192 + half * 8 + lane // 4)
        signed_scale = T.cast(
            T.cast(bits, "int32")
            - T.if_then_else(T.cast(bits, "int32") >= 128, 256, 0),
            "float32",
        )
        right = T.call_extern(
            "float32x4",
            "vec4<f32>",
            wv(
                scale
                * signed_scale
                * (
                    T.cast(
                        low >> lane // 16 * 4 & 15 | (high >> lane // 8 * 2 & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed_scale
                * (
                    T.cast(
                        low >> 8 + lane // 16 * 4 & 15
                        | (high >> 8 + lane // 8 * 2 & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed_scale
                * (
                    T.cast(
                        low >> 16 + lane // 16 * 4 & 15
                        | (high >> 16 + lane // 8 * 2 & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
            wv(
                scale
                * signed_scale
                * (
                    T.cast(
                        low >> 24 + lane // 16 * 4 & 15
                        | (high >> 24 + lane // 8 * 2 & 3) << 4,
                        "float32",
                    )
                    - 32
                )
            ),
        )
        acc = acc + T.call_extern("float32", "dot", left, right)

    # DSPARK-EXPERIMENTAL
    @T.macro
    def update_native(acc: T.Ref, x, w, tile, lane, row, bx):
        index = tile * 128 + lane * 4
        left = T.call_extern(
            "float32x4",
            "vec4<f32>",
            xv(x[index]),
            xv(x[index + 1]),
            xv(x[index + 2]),
            xv(x[index + 3]),
        )
        base = (bx * 4 + row) * k + index
        right = T.call_extern(
            "float32x4",
            "vec4<f32>",
            wv(T.cast(w[base], "float32")),
            wv(T.cast(w[base + 1], "float32")),
            wv(T.cast(w[base + 2], "float32")),
            wv(T.cast(w[base + 3], "float32")),
        )
        acc = acc + T.call_extern("float32", "dot", left, right)

    # DSPARK-EXPERIMENTAL
    @T.macro
    def update_scalar(acc: T.Ref, x, w, tile, lane, row, bx):
        acc = acc + xv(x[tile * 32 + lane]) * wv(
            decoder(w, bx * row_count + row, tile * 32 + lane)
        )

    # DSPARK-EXPERIMENTAL
    @T.macro
    def compute(acc, x, w, tile, lane, row, bx, slot):
        if fast_q4:
            block = (bx * row_count + row) * (k // 32) + tile * (lanes // 4) + lane // 4
            if planar:
                scale = T.call_extern(
                    "float32",
                    "tensor_unpack_f16",
                    w[blocks * 4 + block // 2] >> (block % 2 * 16) & T.uint32(65535),
                )
                packed = w[block * 4 + lane % 4]
            else:
                base = block * 18
                scale = half_value(w, base)
                packed = word_value(w, base + 2 + lane % 4 * 4)
            index = tile * (lanes * 8) + lane // 4 * 32 + lane % 4 * 4
            q4_terms(acc, x, w, bx * row_count + row, index, scale, packed, slot)
        elif q == 12:
            base = ((bx * row_count + row) * (k // 256) + tile // 2) * 144
            group = (tile % 2) * 4 + lane // 4
            scale = T.if_then_else(
                group < 4,
                byte(w, base + 4 + group) & 63,
                (byte(w, base + 8 + group) & 15) | (byte(w, base + group) >> 6 << 4),
            )
            minimum = T.if_then_else(
                group < 4,
                byte(w, base + 8 + group) & 63,
                (byte(w, base + 8 + group) >> 4)
                | (byte(w, base + 4 + group) >> 6 << 4),
            )
            q4k_term(
                acc[slot][0],
                x,
                w,
                base,
                tile,
                lane,
                bx * row_count + row,
                T.cast(scale, "float32"),
                T.cast(minimum, "float32"),
                half_value(w, base),
                half_value(w, base + 2),
            )
        elif q == 13:
            base = ((bx * row_count + row) * (k // 256) + tile // 2) * 176
            group = (tile % 2) * 4 + lane // 4
            scale = T.if_then_else(
                group < 4,
                byte(w, base + 4 + group) & 63,
                (byte(w, base + 8 + group) & 15) | (byte(w, base + group) >> 6 << 4),
            )
            minimum = T.if_then_else(
                group < 4,
                byte(w, base + 8 + group) & 63,
                (byte(w, base + 8 + group) >> 4)
                | (byte(w, base + 4 + group) >> 6 << 4),
            )
            q5k_term(
                acc[slot][0],
                x,
                w,
                base,
                tile,
                lane,
                bx * row_count + row,
                T.cast(scale, "float32"),
                T.cast(minimum, "float32"),
                half_value(w, base),
                half_value(w, base + 2),
            )
        elif q == 14:
            base = ((bx * row_count + row) * (k // 256) + tile) * 210
            scale = half_value(w, base + 208)
            q6_terms(acc, x, w, base, tile, lane, bx * row_count + row, slot, scale)
        elif q in (0, 1) and k % 128 == 0:
            update_native(acc[slot][0], x, w, tile, lane, row, bx)
        elif q == 2:
            base = ((bx * row_count + row) * (k // 32) + tile) * 18
            scale = half_value(w, base)
            packed = byte(w, base + 2 + lane)
            scalar_term(
                acc[slot][0],
                x,
                w,
                bx * row_count + row,
                tile * 32 + lane,
                scale,
                packed,
                0,
                0,
            )
            scalar_term(
                acc[slot][0],
                x,
                w,
                bx * row_count + row,
                tile * 32 + lane,
                scale,
                packed,
                4,
                16,
            )
        else:
            update_scalar(acc[slot][0], x, w, tile, lane, row, bx)

    return compute


def integer_rhs(shape, *, prepacked=False, layout="raw"):
    """Q4_0 logical words/scales for an integer matrix consumer."""
    from .definition import integer_layout

    k = shape[-1]
    blocks = shape[0] * k // 32
    if layout not in ("raw", "planar") or prepacked and layout != "raw":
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

    return storage, read_word, read_scale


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
    from .definition import weight_storage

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

    return size, word, scale


def q8_dot(k, o):
    """Packed Q8 activation × Q4_0 weight dot with inline correction sums."""
    if k <= 0 or k % 128:
        raise ValueError(
            "packed Q8 dot requires depth divisible by 128; use quantized_linear for other shapes"
        )
    import tilelang.language as T
    from akas.kernels.webgpu import segmented_reduce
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


def dequantize(spec, schedule):
    from .kernel import dequantize

    return dequantize(spec, schedule, provider="webgpu")


AVAILABLE = "webgpu" in dict(FORMAT.providers)
CAPABILITIES = ("read", "read_tile", "dot_float", "dequantize")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "webgpu")


def packed_dot_float(shape):
    """A 32-lane, 256-channel tile with original F32 coefficients/operands."""
    import tilelang.language as T
    from tensor.compiler.webgpu.schedules.registers import vector
    from akas.quantization.storage.packing import packed_loads

    byte, half, word = packed_loads()
    depth = shape[-1]
    row_bytes = depth // 32 * 18

    def activation(x, channel):
        return vector([x[channel + i] for i in range(4)])

    def coefficients(packed, scale, offset):
        return vector(
            [
                (T.cast((packed >> (i * 8 + offset)) & 15, "float32") - 8) * scale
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


def supports(capability, shape, *, encoding, layout="raw"):
    from .definition import validate_layout

    validate_layout(shape, encoding=encoding, layout=layout)
    if layout == "planar":
        return capability in ("read", "read_tile", "dot_float")
    if capability == "dot_float":
        return encoding == 2 and shape[-1] % 256 == 0
    return capability in CAPABILITIES


def planar_dot_float(shape):
    """A 32-lane, 256-channel tile with original F32 coefficients/operands."""
    from math import prod
    import tilelang.language as T
    from tensor.compiler.webgpu.schedules.registers import vector
    from akas.quantization.storage.packing import packed_loads

    byte, half, word = packed_loads()
    depth = shape[-1]
    scales_offset = prod(shape) // 2

    def activation(x, channel):
        return vector([x[channel + i] for i in range(4)])

    def coefficients(packed, scale, offset):
        return vector(
            [
                (T.cast((packed >> (i * 8 + offset)) & 15, "float32") - 8) * scale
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


def planar_binding(shape, *, encoding):
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader
    from .definition import FORMAT
    from .kernel import planar_reader

    storage = FORMAT.storage(
        shape, provider="webgpu", encoding=encoding, layout="planar"
    )
    read = planar_reader(shape)
    return Codec(
        storage, read, bind_reader(read, shape)[1], dot_float=planar_dot_float(shape)
    )
