"""Native Majorana 1.716-bit trellis decoding kernels.

The released ``inkling_packed_v1`` experts are decoded into a compact
execution scratch bank. The packed representation is owned by
``definition.py``; this module contains only device computation.
"""


def decode(spec, schedule, *, provider):
    """Decode native Majorana trellis banks into reusable FP16 expert scratch.

    Each workgroup owns one expert at a time.  The packed bytes are the
    released ``inkling_packed_v1`` representation; the operation reconstructs
    the source's radix-12 Hadamard transform in place before writing FP16.
    """
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    part = p["part"]
    subpart = p.get("subpart", 0)
    debug = p.get("debug", 4)
    experts = p.get("experts", 128)
    columns, depth = p["columns"], p["depth"]
    m, n = p["m"], p["n"]
    workers = p.get("workers", 16)
    block_in, block_out = p["block_in"], p["block_out"]
    subparts = 1
    entries = experts * columns * depth
    fp4_shape = tuple(p["fp4_shape"])

    @T.macro
    def byte(buffer, offset):
        word = T.cast(buffer[offset >> 2], "uint32")
        return (word >> T.cast((offset & 3) * 8, "uint32")) & 255

    @T.macro
    def u16(buffer, offset):
        return byte(buffer, offset) | byte(buffer, offset + 1) << 8

    @T.macro
    def f16(buffer, offset):
        return T.call_extern("float32", "tensor_unpack_f16", u16(buffer, offset))

    @T.macro
    def f32(buffer, offset):
        bits = (
            byte(buffer, offset)
            | byte(buffer, offset + 1) << 8
            | byte(buffer, offset + 2) << 16
            | byte(buffer, offset + 3) << 24
        )
        return T.reinterpret("float32", bits)

    @T.macro
    def fwht_block(work, base, stride, block, length, lut):
        if block == 0 or block == length:
            if length & (length - 1):
                if length % 12:
                    raise ValueError("unsupported radix-12 transform length")
                width = length // 12
            else:
                for stage in T.serial(length.bit_length() - 1):
                    h = 1 << stage
                    for j in T.serial(length):
                        if j % (2 * h) < h:
                            left = base + j * stride
                            right = left + h * stride
                            a = work[left]
                            b = work[right]
                            work[left] = a + b
                            work[right] = a - b
                for j in T.serial(length):
                    work[base + j * stride] = work[base + j * stride] * (
                        1.0 / (float(length) ** 0.5)
                    )
                return
        else:
            width = block // 12
        radix = 12
        values = T.alloc_local((radix,), "float32")
        # The source applies the power-of-two FWHT first and then the
        # radix-12 Hadamard factor. Both act on independent axes.
        for k in T.serial(radix):
            for stage in T.serial(6):
                h = 1 << stage
                if h < width:
                    for j in T.serial(width):
                        if j % (2 * h) < h:
                            left = base + (k * width + j) * stride
                            right = left + h * stride
                            a = work[left]
                            b = work[right]
                            work[left] = a + b
                            work[right] = a - b
            for j in T.serial(width):
                work[base + (k * width + j) * stride] = work[
                    base + (k * width + j) * stride
                ] * (1.0 / (float(width) ** 0.5))
        for j in T.serial(width):
            for k in T.serial(radix):
                values[k] = work[base + (k * width + j) * stride]
            for i in T.serial(radix):
                total = T.alloc_var("float32")
                total = 0.0
                for k in T.serial(radix):
                    total += (
                        T.cast(lut[p["lut_rows"] - 1, i * 12 + k, 0], "float32")
                        * values[k]
                    )
                work[base + (i * width + j) * stride] = total * (1.0 / (12.0**0.5))

    @kernel
    def compute(
        native: Tensor((p["native_words"],), "uint32"),
        descriptions: Tensor((p["description_count"],), "int32"),
        lut: Tensor((p["lut_rows"], 65536, 4), "float16"),
        wave: Tensor((p["tiles"],), "int32"),
        counts: Tensor((experts,), "int32"),
        fp4: Tensor(fp4_shape, "float16"),
    ) -> tuple[
        Tensor((workers * columns * depth,), "float32"),
        Tensor((entries,), "float16"),
    ]:
        work = output((workers * columns * depth,), "float32")
        out = output((entries,), "float16")
        with T.Kernel(workers, threads=256) as worker:
            tx = T.get_thread_binding()
            for slot in T.serial(T.ceildiv(experts, workers)):
                expert_raw = worker + slot * workers
                expert = T.min(expert_raw, experts - 1)
                enabled = T.alloc_var("int32")
                enabled = 0
                if expert_raw < experts:
                    if counts[expert] > 0:
                        enabled = 1
                for sub in T.serial(subparts):
                    descriptor = (subpart * experts + expert) * 12
                    kind = descriptions[descriptor]
                    lut_code = T.alloc_var("int32")
                    tbits = T.alloc_var("int32")
                    vector = T.alloc_var("int32")
                    trellis = T.alloc_var("int32")
                    gamma_base = T.alloc_var("int32")
                    scale = T.alloc_var("float32")
                    su_base = T.alloc_var("int32")
                    sv_base = T.alloc_var("int32")
                    words = T.alloc_var("int32")
                    lut_code = 0
                    tbits = 0
                    vector = 1
                    trellis = 0
                    gamma_base = 0
                    scale = 0.0
                    su_base = 0
                    sv_base = 0
                    words = 1
                    if kind >= 0:
                        lut_code = descriptions[descriptor + 1]
                        tbits = descriptions[descriptor + 2]
                        vector = descriptions[descriptor + 3]
                        trellis = descriptions[descriptor + 4]
                        gamma_base = descriptions[descriptor + 5]
                        scale = f32(native, descriptions[descriptor + 6])
                        su_base = descriptions[descriptor + 7]
                        sv_base = descriptions[descriptor + 8]
                        words = descriptions[descriptor + 9]
                    row_base = 0
                    steps = 256 // vector
                    tiles_n = n // 16
                    states = p["tiles"] * steps
                    if enabled != 0:
                        if kind == 2:
                            fp4_index = descriptions[descriptor + 10]
                            for index in T.Parallel(m * n):
                                row = index // n
                                column = index - row * n
                                out[(expert * columns + (row)) * depth + column] = fp4[
                                    fp4_index, row, column
                                ]
                        elif kind >= 0:
                            for base in T.serial(T.ceildiv(states, 256)):
                                index = base * 256 + tx
                                if index < states:
                                    tile = index // steps
                                    step = index - tile * steps
                                    bit = step * tbits
                                    word_index = bit // 16
                                    shift = bit - word_index * 16
                                    offset = trellis + tile * words * 2
                                    low = u16(
                                        native,
                                        offset + word_index * 2,
                                    )
                                    high = u16(
                                        native,
                                        offset + ((word_index + 1) % words) * 2,
                                    )
                                    state = T.cast(
                                        T.if_then_else(
                                            shift == 0,
                                            low,
                                            (
                                                (
                                                    low
                                                    & (
                                                        T.shift_left(
                                                            T.uint32(1),
                                                            T.cast(
                                                                16 - shift, "uint32"
                                                            ),
                                                        )
                                                        - T.uint32(1)
                                                    )
                                                )
                                                << T.cast(shift, "uint32")
                                            )
                                            | (high >> T.cast(16 - shift, "uint32")),
                                        ),
                                        "int32",
                                    )
                                    tile_row = tile // tiles_n
                                    tile_column = tile - tile_row * tiles_n
                                    row = tile_row * 16 + step // (16 // vector)
                                    column = (
                                        tile_column * 16
                                        + (step % (16 // vector)) * vector
                                    )
                                    gamma = f16(
                                        native,
                                        gamma_base + wave[tile] * 2,
                                    )
                                    for component in T.serial(vector):
                                        value = T.cast(
                                            lut[lut_code, state, component],
                                            "float32",
                                        )
                                        work[
                                            (worker * columns + row_base + row) * depth
                                            + column
                                            + component
                                        ] = value * gamma * scale
                    T.sync_threads()
                    if enabled != 0:
                        if kind >= 0:
                            if kind != 2:
                                if debug >= 2:
                                    # First transform: depth blocks of block_in.
                                    vectors = m * (n // block_in)
                                    for base in T.serial(T.ceildiv(vectors, 256)):
                                        index = base * 256 + tx
                                        if index < vectors:
                                            local_row = index // (n // block_in)
                                            block = index - local_row * (n // block_in)
                                            fwht_block(
                                                work,
                                                (
                                                    worker * columns
                                                    + row_base
                                                    + local_row
                                                )
                                                * depth
                                                + block * block_in,
                                                1,
                                                block_in,
                                                n,
                                                lut,
                                            )
                    T.sync_threads()
                    if enabled != 0:
                        if kind >= 0:
                            if kind != 2:
                                if debug >= 3:
                                    for index in T.Parallel(m * n):
                                        row = index // n
                                        column = index - row * n
                                        sign_bit = (
                                            byte(native, su_base + column // 8)
                                            >> (7 - column % 8)
                                        ) & 1
                                        sign = T.cast(sign_bit, "float32") * 2.0 - 1.0
                                        work[
                                            (worker * columns + row_base + row) * depth
                                            + column
                                        ] *= sign
                    T.sync_threads()
                    if enabled != 0:
                        if kind >= 0:
                            if kind != 2:
                                if debug >= 4:
                                    # Second transform: output blocks of block_out.
                                    vectors = n * (m // block_out)
                                    for base in T.serial(T.ceildiv(vectors, 256)):
                                        index = base * 256 + tx
                                        if index < vectors:
                                            column = index // (m // block_out)
                                            block = index - column * (m // block_out)
                                            fwht_block(
                                                work,
                                                (
                                                    worker * columns
                                                    + row_base
                                                    + block * block_out
                                                )
                                                * depth
                                                + column,
                                                depth,
                                                block_out,
                                                m,
                                                lut,
                                            )
                    T.sync_threads()
                    if enabled != 0:
                        if kind >= 0:
                            if kind != 2:
                                if debug >= 4:
                                    for index in T.Parallel(m * n):
                                        row = index // n
                                        column = index - row * n
                                        sign_bit = (
                                            byte(native, sv_base + row // 8)
                                            >> (7 - row % 8)
                                        ) & 1
                                        sign = T.cast(sign_bit, "float32") * 2.0 - 1.0
                                        value = (
                                            work[
                                                (worker * columns + row_base + row)
                                                * depth
                                                + column
                                            ]
                                            * sign
                                        )
                                        out[
                                            (
                                                expert * columns
                                                + (
                                                    2 * row + sub
                                                    if part == "w13"
                                                    else row
                                                )
                                            )
                                            * depth
                                            + column
                                        ] = T.cast(value, "float16")
                                else:
                                    for index in T.Parallel(m * n):
                                        row = index // n
                                        column = index - row * n
                                        out[
                                            (
                                                expert * columns
                                                + (
                                                    2 * row + sub
                                                    if part == "w13"
                                                    else row
                                                )
                                            )
                                            * depth
                                            + column
                                        ] = work[
                                            (worker * columns + row_base + row) * depth
                                            + column
                                        ]
        return work, out

    return compute
