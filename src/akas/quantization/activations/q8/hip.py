"""HIP bindings for Q8 activation storage."""

from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def quantize(spec, schedule):
    from .kernel import quantize as implementation

    return implementation(spec, schedule, provider="hip")


def dequantize(spec, schedule):
    from .kernel import dequantize as implementation

    return implementation(spec, schedule, provider="hip")


def quantize_packed(spec, schedule):
    """Q8 activation quantization with fused scale/metadata packing."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    r, k = p.get("r", 1), p["k"]
    blocks = r * k // 32
    block_major = p.get("block_major", False)

    @T.macro
    def divide(value, divisor):
        estimate = value / divisor
        residual = T.call_extern("float32", "fma", -estimate, divisor, value)
        return estimate + residual / divisor

    @kernel
    def compute(
        x: Tensor((r * k,), "float32"),
    ) -> tuple[
        Tensor((r * k // 4,), "uint32"),
        Tensor((blocks,), "float32"),
        Tensor((blocks,), "int32"),
        Tensor((blocks,), "uint32"),
        Tensor((blocks,), "float16"),
    ]:
        packed = output((r * k // 4,), "uint32")
        scales = output((blocks,), "float32")
        sums = output((blocks,), "int32")
        packed_meta = output((blocks,), "uint32")
        fp16_scales = output((blocks,), "float16")
        with T.Kernel(blocks, threads=32) as block:
            tx = T.get_thread_binding()
            source = (block % r) * (k // 32) + block // r if block_major else block
            value = x[source * 32 + tx]
            factor = T.max(
                divide(
                    T.call_extern("float32", "subgroupMax", T.abs(value)),
                    T.float32(127),
                ),
                1e-20,
            )
            quant = T.cast(T.round(divide(value, factor)), "int32")
            bits = (
                T.reinterpret(
                    "uint32",
                    T.call_extern(
                        "int32", "subgroupShuffle", quant, T.uint32(tx // 4 * 4)
                    ),
                )
                & 255
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 1),
                        ),
                    )
                    & 255
                )
                << 8
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 2),
                        ),
                    )
                    & 255
                )
                << 16
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 3),
                        ),
                    )
                    & 255
                )
                << 24
            )
            total = T.call_extern("int32", "subgroupAdd", quant)
            if tx % 4 == 0:
                packed[block * 8 + tx // 4] = bits
            if tx == 0:
                scales[block] = factor
                sums[block] = total
                fp16 = T.cast(factor, "float16")
                fp16_scales[block] = fp16
                packed_meta[block] = (
                    T.cast(T.reinterpret("uint16", fp16), "uint32") & T.uint32(0xFFFF)
                ) | (T.cast(-8 * total, "uint32") << 16)
        return packed, scales, sums, packed_meta, fp16_scales

    return compute


def quantize_residual(spec, schedule):
    """Q8 residual quantization against a previously packed activation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    r, k = p.get("r", 1), p["k"]
    blocks = r * k // 32
    block_major = p.get("block_major", False)

    @T.macro
    def divide(value, divisor):
        estimate = value / divisor
        residual = T.call_extern("float32", "fma", -estimate, divisor, value)
        return estimate + residual / divisor

    @kernel
    def compute(
        x: Tensor((r * k,), "float32"),
        packed0: Tensor((r * k // 4,), "uint32"),
        scales0: Tensor((blocks,), "float32"),
    ) -> tuple[
        Tensor((r * k // 4,), "uint32"),
        Tensor((blocks,), "float32"),
        Tensor((blocks,), "int32"),
        Tensor((blocks,), "uint32"),
        Tensor((blocks,), "float16"),
    ]:
        packed = output((r * k // 4,), "uint32")
        scales = output((blocks,), "float32")
        sums = output((blocks,), "int32")
        packed_meta = output((blocks,), "uint32")
        fp16_scales = output((blocks,), "float16")
        with T.Kernel(blocks, threads=32) as block:
            tx = T.get_thread_binding()
            source = (block % r) * (k // 32) + block // r if block_major else block
            word = packed0[block * 8 + tx // 4]
            code = (word >> ((tx % 4) * 8)) & T.uint32(255)
            signed = T.cast(code, "int32")
            signed = T.if_then_else(signed >= 128, signed - 256, signed)
            value = x[source * 32 + tx] - T.cast(signed, "float32") * scales0[block]
            factor = T.max(
                divide(
                    T.call_extern("float32", "subgroupMax", T.abs(value)),
                    T.float32(127),
                ),
                1e-20,
            )
            quant = T.cast(T.round(divide(value, factor)), "int32")
            bits = (
                T.reinterpret(
                    "uint32",
                    T.call_extern(
                        "int32", "subgroupShuffle", quant, T.uint32(tx // 4 * 4)
                    ),
                )
                & 255
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 1),
                        ),
                    )
                    & 255
                )
                << 8
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 2),
                        ),
                    )
                    & 255
                )
                << 16
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 3),
                        ),
                    )
                    & 255
                )
                << 24
            )
            total = T.call_extern("int32", "subgroupAdd", quant)
            if tx % 4 == 0:
                packed[block * 8 + tx // 4] = bits
            if tx == 0:
                scales[block] = factor
                sums[block] = total
                fp16 = T.cast(factor, "float16")
                fp16_scales[block] = fp16
                packed_meta[block] = (
                    T.cast(T.reinterpret("uint16", fp16), "uint32") & T.uint32(0xFFFF)
                ) | (T.cast(-8 * total, "uint32") << 16)
        return packed, scales, sums, packed_meta, fp16_scales

    return compute


def quantize_residual_second(spec, schedule):
    """Third Q8 plane for the residual left by two packed activation planes."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    r, k = p.get("r", 1), p["k"]
    blocks = r * k // 32
    block_major = p.get("block_major", False)

    @T.macro
    def divide(value, divisor):
        estimate = value / divisor
        residual = T.call_extern("float32", "fma", -estimate, divisor, value)
        return estimate + residual / divisor

    @T.macro
    def code(packed, block, tx):
        word = packed[block * 8 + tx // 4]
        value = (word >> ((tx % 4) * 8)) & T.uint32(255)
        signed = T.cast(value, "int32")
        return T.if_then_else(signed >= 128, signed - 256, signed)

    @kernel
    def compute(
        x: Tensor((r * k,), "float32"),
        packed0: Tensor((r * k // 4,), "uint32"),
        scales0: Tensor((blocks,), "float32"),
        packed1: Tensor((r * k // 4,), "uint32"),
        scales1: Tensor((blocks,), "float32"),
    ) -> tuple[
        Tensor((r * k // 4,), "uint32"),
        Tensor((blocks,), "float32"),
        Tensor((blocks,), "int32"),
        Tensor((blocks,), "uint32"),
        Tensor((blocks,), "float16"),
    ]:
        packed = output((r * k // 4,), "uint32")
        scales = output((blocks,), "float32")
        sums = output((blocks,), "int32")
        packed_meta = output((blocks,), "uint32")
        fp16_scales = output((blocks,), "float16")
        with T.Kernel(blocks, threads=32) as block:
            tx = T.get_thread_binding()
            source = (block % r) * (k // 32) + block // r if block_major else block
            value = (
                x[source * 32 + tx]
                - T.cast(code(packed0, block, tx), "float32") * scales0[block]
                - T.cast(code(packed1, block, tx), "float32") * scales1[block]
            )
            factor = T.max(
                divide(
                    T.call_extern("float32", "subgroupMax", T.abs(value)),
                    T.float32(127),
                ),
                1e-20,
            )
            quant = T.cast(T.round(divide(value, factor)), "int32")
            bits = (
                T.reinterpret(
                    "uint32",
                    T.call_extern(
                        "int32", "subgroupShuffle", quant, T.uint32(tx // 4 * 4)
                    ),
                )
                & 255
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 1),
                        ),
                    )
                    & 255
                )
                << 8
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 2),
                        ),
                    )
                    & 255
                )
                << 16
                | (
                    T.reinterpret(
                        "uint32",
                        T.call_extern(
                            "int32",
                            "subgroupShuffle",
                            quant,
                            T.uint32(tx // 4 * 4 + 3),
                        ),
                    )
                    & 255
                )
                << 24
            )
            total = T.call_extern("int32", "subgroupAdd", quant)
            if tx % 4 == 0:
                packed[block * 8 + tx // 4] = bits
            if tx == 0:
                scales[block] = factor
                sums[block] = total
                fp16 = T.cast(factor, "float16")
                fp16_scales[block] = fp16
                packed_meta[block] = (
                    T.cast(T.reinterpret("uint16", fp16), "uint32") & T.uint32(0xFFFF)
                ) | (T.cast(-8 * total, "uint32") << 16)
        return packed, scales, sums, packed_meta, fp16_scales

    return compute


def pack_scales(spec, schedule):
    """Pack FP16 activation scales and -8*sum(code) for the Q4 INT8 kernel."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    blocks = spec.parameters["blocks"]
    packed_mode = spec.parameters.get("packed", True)
    out_dtype = "uint32" if packed_mode else "float16"

    @kernel
    def compute(
        scales: Tensor((blocks,), "float32"),
        sums: Tensor((blocks,), "int32"),
    ) -> Tensor((blocks,), out_dtype):
        out = output((blocks,), out_dtype)
        with T.Kernel(T.ceildiv(blocks, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < blocks:
                    if packed_mode:
                        scale = T.cast(
                            T.reinterpret("uint16", T.cast(scales[index], "float16")),
                            "uint32",
                        )
                        bias = T.cast(-8 * sums[index], "uint32")
                        out[index] = (scale & T.uint32(0xFFFF)) | (bias << 16)
                    else:
                        out[index] = T.cast(scales[index], "float16") + T.cast(
                            sums[index] == 2147483647, "float16"
                        )
        return out

    return compute


def bind(shape):
    from akas.quantization.formats import Codec
    from akas.quantization.storage.access import bind_reader
    from .kernel import reader

    storage = FORMAT.storage(shape, provider="hip")
    read = reader(shape)
    return Codec(
        storage, read, bind_reader(read, shape)[1], read_fields=("values", "scales")
    )


AVAILABLE = "hip" in dict(FORMAT.providers)
CAPABILITIES = ("quantize", "dequantize", "read", "read_tile")
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
