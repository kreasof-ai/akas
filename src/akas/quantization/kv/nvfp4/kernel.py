"""Packed E2M1 values and E4M3 block-16 scales for KV caches."""


def macros():
    import tilelang.language as T

    @T.macro
    def e2m1_code(value, scale):
        magnitude = T.abs(value)
        code = (
            T.cast(magnitude > 0.25 * scale, "int32")
            + T.cast(magnitude >= 0.75 * scale, "int32")
            + T.cast(magnitude > 1.25 * scale, "int32")
            + T.cast(magnitude >= 1.75 * scale, "int32")
            + T.cast(magnitude > 2.5 * scale, "int32")
            + T.cast(magnitude >= 3.5 * scale, "int32")
            + T.cast(magnitude > 5.0 * scale, "int32")
        )
        sign = T.cast(T.reinterpret("uint32", value) >> 31, "int32")
        return code | (sign << 3)

    @T.macro
    def e2m1_decode(code):
        code = T.cast(code, "int32")
        magnitude_code = T.cast(code & 7, "int32")
        magnitude = T.if_then_else(
            magnitude_code < 4,
            T.cast(magnitude_code, "float32") * 0.5,
            T.if_then_else(
                magnitude_code < 6,
                T.cast(magnitude_code, "float32") - 2.0,
                T.cast(magnitude_code, "float32") * 2.0 - 8.0,
            ),
        )
        return T.if_then_else(code < 8, magnitude, -magnitude)

    @T.macro
    def scale(maximum):
        raw = T.min(T.max(maximum * T.float32(1.0 / 6.0), T.float32(2**-9)), 448.0)
        bits = T.call_extern("uint32", "tensor_encode_e4m3", raw)
        return bits, T.call_extern("float32", "tensor_decode_e4m3", bits)

    return e2m1_code, e2m1_decode, scale


def bind(shape, *, chunk=1, value_offset=0, **_options):
    import tilelang.language as T

    from akas.quantization.formats import Codec
    from akas.quantization.kv.nvfp4.definition import FORMAT

    if len(shape) != 4:
        raise ValueError("KV access requires [slots, heads, capacity, channels]")
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("KV access requires a positive chunk")
    storage = FORMAT.storage(shape)
    depth = shape[-1]
    blocks = depth // 16
    e2m1_code, e2m1_decode, scale = macros()

    @T.macro
    def read(encoded, slot, head, position, channel):
        packed = T.cast(encoded[0][slot, head, position, channel // 2], "uint32")
        code = T.cast((packed >> ((channel & 1) * 4)) & 15, "int32")
        scale_bits = T.cast(encoded[1][slot, head, position, channel // 16], "uint32")
        factor = T.call_extern("float32", "tensor_decode_e4m3", scale_bits)
        return e2m1_decode(code) * factor

    @T.macro
    def write_pair(keys, values, row, head, slot, position, key_encoded, value_encoded):
        for block in T.Parallel(blocks):
            key_max = T.alloc_var("float32")
            value_max = T.alloc_var("float32")
            key_max = 0
            value_max = 0
            for j in T.serial(16):
                key_value = T.cast(keys[block * 16 + j], "float32")
                value_value = T.cast(
                    T.cast(
                        values[row, value_offset + head * depth + block * 16 + j],
                        "bfloat16",
                    ),
                    "float32",
                )
                key_max = T.max(key_max, T.abs(key_value))
                value_max = T.max(value_max, T.abs(value_value))
            key_scale_bits, key_scale = scale(key_max)
            value_scale_bits, value_scale = scale(value_max)
            key_encoded[1][slot, head, position, block] = T.cast(
                key_scale_bits, "uint8"
            )
            value_encoded[1][slot, head, position, block] = T.cast(
                value_scale_bits, "uint8"
            )
            for pair in T.serial(8):
                key_low = T.cast(keys[block * 16 + pair * 2], "float32")
                key_high = T.cast(keys[block * 16 + pair * 2 + 1], "float32")
                value_low = T.cast(
                    T.cast(
                        values[
                            row, value_offset + head * depth + block * 16 + pair * 2
                        ],
                        "bfloat16",
                    ),
                    "float32",
                )
                value_high = T.cast(
                    T.cast(
                        values[
                            row,
                            value_offset + head * depth + block * 16 + pair * 2 + 1,
                        ],
                        "bfloat16",
                    ),
                    "float32",
                )
                key_encoded[0][slot, head, position, block * 8 + pair] = T.cast(
                    e2m1_code(key_low, key_scale)
                    | (e2m1_code(key_high, key_scale) << 4),
                    "uint8",
                )
                value_encoded[0][slot, head, position, block * 8 + pair] = T.cast(
                    e2m1_code(value_low, value_scale)
                    | (e2m1_code(value_high, value_scale) << 4),
                    "uint8",
                )

    return Codec(storage, read, write_pair=write_pair)


def quantize(spec, schedule, *, provider="cuda"):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel
    from akas.quantization.kv.nvfp4.definition import FORMAT
    from akas.quantization.storage.access import bind_arguments

    p = {**spec.parameters, **schedule}
    slots, heads, depth, capacity = (
        p[name] for name in ("slots", "kv_heads", "d", "capacity")
    )
    chunk = p.get("chunk", 1)
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("KV operation requires a positive chunk")
    rows = slots * chunk
    codec = FORMAT.bind((slots, heads, capacity, depth), provider=provider)
    encode = bind_arguments(codec, "write_pair")
    payload, scales = codec.storage.buffers

    @kernel
    def compute(
        keys: Tensor((rows, heads * depth), "float32"),
        values: Tensor((rows, heads * depth), "float32"),
        positions: Tensor((rows,), "int32"),
        active: Tensor((rows,), "int32"),
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(scales.shape, scales.dtype),
        vs: Tensor(scales.shape, scales.dtype),
    ) -> tuple[
        Tensor(payload.shape, payload.dtype),
        Tensor(payload.shape, payload.dtype),
        Tensor(scales.shape, scales.dtype),
        Tensor(scales.shape, scales.dtype),
    ]:
        with T.Kernel(rows, heads, threads=128) as (row, head):
            if active[row] != 0:
                prepared = T.alloc_shared((depth,), "bfloat16")
                for j in T.Parallel(depth):
                    prepared[j] = keys[row, head * depth + j]
                T.sync_threads()
                encode(
                    prepared,
                    values,
                    row,
                    head,
                    row // chunk,
                    positions[row],
                    kc,
                    vc,
                    ks,
                    vs,
                )
        return kc, vc, ks, vs

    return compute


def dequantize(spec, schedule, *, provider="cuda"):
    import tilelang.language as T

    from akas.kernels.kernel import Tensor, kernel, output
    from akas.quantization.kv.nvfp4.definition import FORMAT

    p = {**spec.parameters, **schedule}
    slots, heads, capacity, depth = (
        p[name] for name in ("slots", "kv_heads", "capacity", "d")
    )
    shape = (slots, heads, capacity, depth)
    codec = FORMAT.bind(shape, provider=provider)
    payload, scales = codec.storage.buffers

    @kernel
    def compute(
        kc: Tensor(payload.shape, payload.dtype),
        vc: Tensor(payload.shape, payload.dtype),
        ks: Tensor(scales.shape, scales.dtype),
        vs: Tensor(scales.shape, scales.dtype),
    ) -> tuple[Tensor(shape, "float32"), Tensor(shape, "float32")]:
        keys = output(shape, "float32")
        values = output(shape, "float32")
        with T.Kernel(slots, heads, capacity, threads=128) as (slot, head, position):
            for channel in T.Parallel(depth):
                keys[slot, head, position, channel] = codec.read(
                    (kc, ks), slot, head, position, channel
                )
                values[slot, head, position, channel] = codec.read(
                    (vc, vs), slot, head, position, channel
                )
        return keys, values

    return compute
