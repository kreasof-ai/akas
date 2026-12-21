from akas.kernels.kernel import Tensor, kernel, output
def _quantized_matmul(p, left, right, *, provider):
    """Stage each decoded tile once; the provider owns its compute schedule."""
    import tilelang.language as T

    rows, depth, columns = p["r"], p["k"], p["o"]
    if rows == 1:
        read_left, read_right = left.read, right.read

        @T.macro
        def gemv(x, w, out):
            with T.Kernel(T.ceildiv(columns, 4), threads=128) as block:
                tx = T.get_thread_binding()
                row, lane = tx // 32, tx % 32
                source = T.alloc_shared((128,), "float32")
                scratch = T.alloc_shared((128,), "float32")
                accum = T.alloc_var("float32")
                accum = 0
                for tile in T.serial(T.ceildiv(depth, 128)):
                    source[tx] = T.if_then_else(
                        tile * 128 + tx < depth, read_left(x, 0, tile * 128 + tx), 0
                    )
                    T.sync_threads()
                    if block * 4 + row < columns:
                        for step in T.unroll(4):
                            channel = tile * 128 + step * 32 + lane
                            if channel < depth:
                                value = T.cast(
                                    read_right(w, block * 4 + row, channel), "float32"
                                )
                                accum = accum + T.cast(
                                    source[step * 32 + lane], "float32"
                                ) * T.cast(value, "float32")
                    T.sync_threads()
                scratch[tx] = accum
                T.sync_threads()
                for step in T.unroll(5):
                    if lane < (16 >> step):
                        scratch[tx] = scratch[tx] + scratch[tx + (16 >> step)]
                    T.sync_threads()
                if lane == 0 and block * 4 + row < columns:
                    out[0, block * 4 + row] = scratch[tx]

        return gemv
    defaults = (32, 64, 32) if provider == "cuda" else (16, 32, 32)
    bm, bn, bk = (
        p.get(name, value)
        for name, value in zip(("block_m", "block_n", "block_k"), defaults)
    )
    load_left, load_right = left.require("read_tile"), right.require("read_tile")

    @T.macro
    def matmul(x, w, out):
        with T.Kernel(T.ceildiv(rows, bm), T.ceildiv(columns, bn), threads=128) as (
            by,
            bx,
        ):
            lhs = T.alloc_shared((bm, bk), "float32")
            rhs = T.alloc_shared((bn, bk), "float32")
            if provider == "cuda":
                accum = T.alloc_fragment((bm, bn), "float32")
                T.clear(accum)
                for block in T.Pipelined(T.ceildiv(depth, bk), num_stages=2):
                    load_left(x, lhs, by * bm, block * bk)
                    load_right(w, rhs, bx * bn, block * bk)
                    T.gemm(lhs, rhs, accum, transpose_B=True)
                for i, j in T.Parallel(bm, bn):
                    if by * bm + i < rows and bx * bn + j < columns:
                        out[by * bm + i, bx * bn + j] = accum[i, j]
            else:
                tx = T.get_thread_binding()
                row, column = tx // 16 * 2, tx % 16 * 2
                accum = T.alloc_local((2, 2), "float32")
                T.clear(accum)
                for block in T.serial(T.ceildiv(depth, bk)):
                    load_left(x, lhs, by * bm, block * bk)
                    load_right(w, rhs, bx * bn, block * bk)
                    T.sync_threads()
                    for k in T.serial(bk):
                        for i in T.unroll(2):
                            for j in T.unroll(2):
                                accum[i, j] = accum[i, j] + T.cast(
                                    lhs[row + i, k], "float32"
                                ) * T.cast(rhs[column + j, k], "float32")
                    T.sync_threads()
                for i in T.unroll(2):
                    for j in T.unroll(2):
                        if by * bm + row + i < rows and bx * bn + column + j < columns:
                            out[by * bm + row + i, bx * bn + column + j] = accum[i, j]

    return matmul

def projection(spec, schedule, *, provider='hip'):
    """Tiled fused projection over independently encoded weight pieces."""
    import tilelang.language as T
    from akas.quantization import Codec, Storage
    from akas.quantization.storage.access import bind_reader
    from akas.quantization.weights import bind_parts
    from akas.memory.state import BufferSpec

    p = {**spec.parameters, **schedule}
    rows, depth, columns = p["r"], p["k"], p["o"]
    dtype = p.get("input_dtype", "bfloat16")
    right = bind_parts(p["weight_parts"], depth, provider=provider)

    @T.macro
    def read_left(encoded, row, column):
        return T.cast(encoded[0][row, column], "float32")

    left = Codec(
        Storage(BufferSpec((rows, depth), dtype)),
        read_left,
        bind_reader(read_left, (rows, depth))[1],
    )
    algorithm = _quantized_matmul(p, left, right, provider=provider)
    buffers = right.storage.buffers
    count = len(buffers)
    if count == 1:
        w0 = buffers[0]

        @kernel
        def compute(
            x: Tensor((rows, depth), dtype), w: Tensor(w0.shape, w0.dtype)
        ) -> Tensor((rows, columns), "float32"):
            out = output((rows, columns), "float32")
            algorithm((x,), (w,), out)
            return out

    elif count == 2:
        w0, w1 = buffers

        @kernel
        def compute(
            x: Tensor((rows, depth), dtype),
            w: Tensor(w0.shape, w0.dtype),
            weight1: Tensor(w1.shape, w1.dtype),
        ) -> Tensor((rows, columns), "float32"):
            out = output((rows, columns), "float32")
            algorithm((x,), (w, weight1), out)
            return out

    elif count == 3:
        w0, w1, w2 = buffers

        @kernel
        def compute(
            x: Tensor((rows, depth), dtype),
            w: Tensor(w0.shape, w0.dtype),
            weight1: Tensor(w1.shape, w1.dtype),
            weight2: Tensor(w2.shape, w2.dtype),
        ) -> Tensor((rows, columns), "float32"):
            out = output((rows, columns), "float32")
            algorithm((x,), (w, weight1, weight2), out)
            return out

    else:
        w0, w1, w2, w3 = buffers

        @kernel
        def compute(
            x: Tensor((rows, depth), dtype),
            w: Tensor(w0.shape, w0.dtype),
            weight1: Tensor(w1.shape, w1.dtype),
            weight2: Tensor(w2.shape, w2.dtype),
            weight3: Tensor(w3.shape, w3.dtype),
        ) -> Tensor((rows, columns), "float32"):
            out = output((rows, columns), "float32")
            algorithm((x,), (w, weight1, weight2, weight3), out)
            return out

    return compute

def projection_validation(kind, p, signature):
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.weights.ggml.kernel import repack_host
    from akas.quantization.weights.ggml.validation import sample_weight
    from akas.quantization.host import restore_order

    values = sample_arguments(signature)
    depth = p["k"]
    weights = []
    for index, part in enumerate(p["weight_parts"]):
        name = "w" if index == 0 else f"weight{index}"
        options = part["options"]
        encoding = options["encoding"]
        decoded = sample_weight(values[name], encoding, seed=31 + index).reshape(
            part["rows"], depth
        )
        if options.get("layout") == "planar":
            raw = values[name].view("uint8").reshape(-1)
            raw[:] = repack_host(raw, encoding=encoding)
        decoded = restore_order(decoded, 0, part.get("row_order"))
        decoded = restore_order(decoded, 1, part.get("column_order"))
        weights.append(decoded)
    x = values["x"]
    expected = {
        name: value.copy() if name == "out" else value for name, value in values.items()
    }
    webgpu_gemv = p["r"] == 1 and any(row["dtype"] == "uint32" for row in signature)
    x_f = x.astype("float64")
    col = 0
    for weight in weights:
        rows = weight.shape[0]
        for start in range(0, rows, 4096):
            stop = min(rows, start + 4096)
            w_slice = weight[start:stop]
            w_part = (
                w_slice.astype("float64")
                if webgpu_gemv
                else w_slice.astype("float64")
            )
            expected["out"][:, col + start : col + stop] = x_f @ w_part.T
        col += rows
    return ValidationCase(values, expected, rtol=0.002, atol=0.002)
