"""Offline projection and recurrent-state schedule development."""

from akas.kernels.kernel import Tensor, kernel, output


def hyper_project_mix(spec, schedule):
    """Fuse the up projection with the residual-branch sigmoid reduction."""
    import tilelang.language as T

    p = spec.parameters
    rows, width, groups, depth = (p[name] for name in ("r", "width", "count", "k"))
    m, n, k = schedule.get("tile", (32, 32, 64))
    stages = schedule.get("stages", 2)
    if width % n or depth % k:
        raise ValueError("hyper-connection projection requires full channel tiles")

    @kernel
    def compute(
        normed: Tensor((rows, groups * width), "bfloat16"),
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((groups * width, depth), "bfloat16"),
    ) -> Tensor((rows, width), "bfloat16"):
        out = output((rows, width), "bfloat16")
        with T.Kernel(width // n, T.ceildiv(rows, m), threads=128) as (column, row):
            T.use_swizzle(8)
            lhs = T.alloc_shared((m, k), "bfloat16")
            rhs = T.alloc_shared((groups * n, k), "bfloat16")
            accum = T.alloc_fragment((m, groups * n), "float32")
            T.clear(accum)
            for block in T.Pipelined(depth // k, num_stages=stages):
                T.copy(x[row * m : row * m + m, block * k : block * k + k], lhs)
                for branch in T.unroll(groups):
                    first = branch * width + column * n
                    T.copy(
                        w[first : first + n, block * k : block * k + k],
                        rhs[branch * n : (branch + 1) * n, :],
                    )
                T.gemm(lhs, rhs, accum, transpose_B=True)
            gate = T.alloc_shared((m, groups * n), "float32")
            T.copy(accum, gate)
            for i, j in T.Parallel(m, n):
                if row * m + i < rows:
                    total = T.alloc_var("float32")
                    total = 0
                    for branch in T.unroll(groups):
                        rounded = T.cast(
                            T.cast(gate[i, branch * n + j], "bfloat16"), "float32"
                        )
                        value = T.cast(
                            normed[row * m + i, branch * width + column * n + j],
                            "float32",
                        )
                        gate_value = 1 / (1 + T.exp(-rounded))
                        total += value * gate_value
                    out[row * m + i, column * n + j] = total / groups
        return out

    return compute


def hyper_update_norm(spec, schedule):
    """Update the residual and normalize the BF16 value before it leaves the CTA."""
    import tilelang.language as T

    p = spec.parameters
    rows, width, groups, injection_width, offset, epsilon = (
        p[name] for name in ("r", "width", "count", "injection_width", "injection_offset", "eps")
    )
    threads = schedule.get("threads", 128)
    sigmoid = 0.25

    @kernel
    def compute(
        hyper: Tensor((rows, groups * width), "bfloat16"),
        block: Tensor((rows, width), "float32"),
        injection: Tensor((rows, injection_width), "float32"),
        w: Tensor((groups * width,), "bfloat16"),
    ) -> tuple[Tensor((rows, groups * width), "bfloat16"), Tensor((rows, groups * width), "bfloat16")]:
        normed = output((rows, groups * width), "bfloat16")
        with T.Kernel(rows, groups, threads=threads) as (row, group):
            values = T.alloc_fragment((width,), "float32")
            squares = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            gate = T.alloc_shared((1,), "float32")
            if T.get_thread_binding() == 0:
                rounded = T.cast(T.cast(injection[row, offset + group], "bfloat16"), "float32")
                gate[0] = 2 / (1 + T.exp(-rounded * sigmoid))
            T.sync_threads()
            for j in T.Parallel(width):
                col = group * width + j
                value = T.cast(T.cast(block[row, j], "bfloat16"), "float32")
                residual = T.ieee_fmaf(value, gate[0], T.cast(hyper[row, col], "float32"))
                rounded = T.cast(residual, "bfloat16")
                hyper[row, col] = rounded
                values[j] = rounded
                squares[j] = values[j] * values[j]
            T.reduce_sum(squares, total, dim=0)
            for j in T.Parallel(width):
                col = group * width + j
                normed[row, col] = values[j] * T.rsqrt(total[0] / width + epsilon) * (1 + T.cast(w[col], "float32"))
        return hyper, normed

    return compute


def streamed_bf16(spec, schedule):
    """Use contiguous, asynchronously staged panels for dense BF16 projections."""
    import tilelang.language as T

    rows, depth, columns = (spec.parameters[name] for name in ("r", "k", "o"))
    m, n, k = schedule.get("tile", (64, 64, 64))
    stages = schedule.get("stages", 3)
    threads = schedule.get("threads", 128)
    if depth % k:
        raise ValueError("projection depth must be tiled without a tail")

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((columns, depth), "bfloat16"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(T.ceildiv(columns, n), T.ceildiv(rows, m), threads=threads) as (
            column,
            row,
        ):
            T.use_swizzle(8)
            a = T.alloc_shared((m, k), "bfloat16")
            b = T.alloc_shared((n, k), "bfloat16")
            c = T.alloc_fragment((m, n), "float32")
            T.clear(c)
            for block in T.Pipelined(depth // k, num_stages=stages):
                T.copy(x[row * m : row * m + m, block * k : block * k + k], a)
                T.copy(w[column * n : column * n + n, block * k : block * k + k], b)
                T.gemm(a, b, c, transpose_B=True)
            T.copy(c, out[row * m : row * m + m, column * n : column * n + n])
        return out

    return compute


def vector_w8(spec, schedule):
    """Apply per-output INT8 scales after the BF16-input dot product."""
    import tilelang.language as T

    rows, depth, columns = (spec.parameters[name] for name in ("r", "k", "o"))
    threads = schedule.get("threads", 128)
    vector = schedule.get("vector", 8)
    warps = threads // 32
    step = 32 * vector
    if depth % step:
        raise ValueError("W8 GEMV requires full load vectors")

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((columns, depth), "int8"),
        scale: Tensor((columns,), "float32"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(T.ceildiv(columns, warps), threads=threads) as tile:
            thread = T.get_thread_binding()
            lane = thread % 32
            column = tile * warps + thread // 32
            if column < columns:
                weights = T.alloc_local((vector,), "int8")
                activations = T.alloc_local((vector,), "bfloat16")
                accum = T.alloc_local((rows, vector), "float32")
                T.clear(accum)
                for block in T.serial(depth // step):
                    offset = block * step + lane * vector
                    for j in T.vectorized(vector):
                        weights[j] = w[column, offset + j]
                    for row in T.unroll(rows):
                        for j in T.vectorized(vector):
                            activations[j] = x[row, offset + j]
                        for j in T.unroll(vector):
                            accum[row, j] = T.ieee_fmaf(
                                T.cast(activations[j], "float32"),
                                T.cast(weights[j], "float32"),
                                accum[row, j],
                            )
                for row in T.unroll(rows):
                    total = T.alloc_var("float32")
                    total = 0
                    for j in T.unroll(vector):
                        total += accum[row, j]
                    for shift in T.unroll(5):
                        total += T.shfl_down(total, 16 >> shift)
                    if lane == 0:
                        out[row, column] = total * scale[column]
        return out

    return compute


def encode_bf16_panels(bits):
    """Store exact BF16 values with 4-bit panel exponents and rare full panels."""
    import numpy as np

    rows, depth = bits.shape
    panels = bits.reshape(rows, depth // 128, 128)
    exponent = ((panels >> 7) & 255).astype("int16")
    first = np.maximum(exponent.max(axis=-1) - 14, 1)
    needs_spill = np.any(
        (exponent != 0) & ((exponent < first[..., None]) | (exponent == 255)), axis=-1
    )
    codes = np.clip(exponent - first[..., None], 0, 14).astype("uint8")
    codes[exponent == 0] = 15
    exponents = (codes[..., ::2] | (codes[..., 1::2] << 4)).reshape(rows, depth // 2)
    payload = ((panels & 127) | ((panels >> 8) & 128)).astype("uint8").reshape(rows, depth)
    index = first.astype("int32")
    spills = panels[needs_spill]
    index[needs_spill] = np.arange(len(spills), dtype="int32") + 256
    if not len(spills):
        spills = np.zeros((1, 128), dtype="uint16")
    return payload, exponents, index, spills


def lossless_panel_gemv(spec, schedule):
    """Decode BF16 bits from coalesced payloads before the existing FP32 dot."""
    import tilelang.language as T

    rows, depth, columns, spilled = (
        spec.parameters[key] for key in ("r", "k", "o", "spills")
    )
    threads = schedule.get("threads", 128)
    vector = schedule.get("vector", 8)
    warps, step = threads // 32, 32 * vector
    if vector not in (4, 8, 16) or depth % step or depth % 128:
        raise ValueError("lossless BF16 GEMV requires full panels")

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        payload: Tensor((columns, depth), "uint8"),
        exponents: Tensor((columns, depth // 2), "uint8"),
        index: Tensor((columns, depth // 128), "int32"),
        spills: Tensor((spilled, 128), "uint16"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(T.ceildiv(columns, warps), threads=threads) as tile:
            thread = T.get_thread_binding()
            lane = thread % 32
            column = tile * warps + thread // 32
            if column < columns:
                coefficients = T.alloc_local((vector,), "float32")
                low = T.alloc_local((vector,), "uint8")
                high = T.alloc_local((vector // 2,), "uint8")
                saved = T.alloc_local((vector,), "uint16")
                activation = T.alloc_local((vector,), "bfloat16")
                accum = T.alloc_local((rows, vector), "float32")
                T.clear(accum)
                for block in T.serial(depth // step):
                    offset = block * step + lane * vector
                    entry = index[column, offset // 128]
                    if entry >= 256:
                        for j in T.vectorized(vector):
                            saved[j] = spills[entry - 256, offset % 128 + j]
                        for j in T.unroll(vector):
                            coefficients[j] = T.cast(T.reinterpret(saved[j], "bfloat16"), "float32")
                    else:
                        for j in T.vectorized(vector):
                            low[j] = payload[column, offset + j]
                        for j in T.vectorized(vector // 2):
                            high[j] = exponents[column, offset // 2 + j]
                        for j in T.unroll(vector):
                            code = (T.cast(high[j // 2], "int32") >> (j % 2 * 4)) & 15
                            exp = T.if_then_else(code == 15, 0, code + entry)
                            raw = (exp << 7) | (T.cast(low[j], "int32") & 127) | (
                                (T.cast(low[j], "int32") & 128) << 8
                            )
                            coefficients[j] = T.cast(
                                T.reinterpret(T.cast(raw, "uint16"), "bfloat16"), "float32"
                            )
                    for row in T.unroll(rows):
                        for j in T.vectorized(vector):
                            activation[j] = x[row, offset + j]
                        for j in T.unroll(vector):
                            accum[row, j] = T.ieee_fmaf(
                                T.cast(activation[j], "float32"), coefficients[j], accum[row, j]
                            )
                for row in T.unroll(rows):
                    total = T.alloc_var("float32")
                    total = 0
                    for j in T.unroll(vector):
                        total += accum[row, j]
                    for shift in T.unroll(5):
                        total += T.shfl_down(total, 16 >> shift)
                    if lane == 0:
                        out[row, column] = total
        return out

    return compute


def compare_lossless(checkpoint_path, bundle, history):
    """Measure lossless BF16 projection on actual dense checkpoint tensors."""
    from contextlib import ExitStack
    import json
    from pathlib import Path

    import numpy as np
    import tensor
    from tensor.compiler.tuning import cuda_working_set, measure_cuda
    from tensor.runtime.dtypes import decode_bfloat16

    from akas.artifacts.read import artifact_path, read_program
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.compilation.emit import build_artifact
    from akas.compilation.source import export_kernel
    from akas.execution.plan import ExecutionPlan
    from akas.kernels.spec import KernelSpec
    from akas.models.qwen4.weights import Qwen4Checkpoint

    bundle = Path(bundle)
    program = read_program(bundle)
    target = program["target"]
    checkpoint = Qwen4Checkpoint(checkpoint_path, tokenizer=False)
    metadata = dict(
        protocol="qwen4-lossless-bf16-checkpoint-projection",
        program_sha256=digest(bundle / "program.json"), target=target, checks=[],
    )
    run = Recorder(
        history, metadata, kind="diagnostic",
        dependency_sources={"tensor": Path(tensor.__file__).resolve().parents[1]},
    )
    run.artifact(__file__, "probe.py")
    status = "failed"
    try:
        phases = {
            phase["rows"]: json.loads(artifact_path(bundle, phase).read_text())["kernels"]
            for phase in program["phases"] if phase["phase"] == "decode" and phase["rows"] in (1, 4)
        }
        names = (
            "lm_head.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        )
        with tensor.Device() as device, cuda_working_set(
            device, 128 << 20, target=target, out=run.directory / "working-set",
        ) as (flush, working_set):
            metadata["working_set"] = working_set
            for name in names:
                bits = checkpoint.read(name)
                columns, depth = bits.shape
                packed = encode_bf16_panels(bits)
                with ExitStack() as storage:
                    dense = device.from_numpy(decode_bfloat16(bits), dtype="bfloat16")
                    storage.callback(dense.release)
                    compressed = []
                    for component in packed:
                        data = device.from_numpy(component)
                        storage.callback(data.release)
                        compressed.append(data)
                    for rows, kernels in sorted(phases.items()):
                        p = dict(r=rows, k=depth, o=columns)
                        entry = next(k for k in kernels.values()
                                     if k["kind"] == "bf16_linear" and k["parameters"] == p)
                        options = entry.get("schedule") or {}
                        schedule = dict(vector=options.get("vector", 8), threads=options.get("threads", 128))
                        path = run.directory / f"{rows}-{columns}.py"
                        spec = KernelSpec("bf16_linear", dict(p, spills=len(packed[-1])))
                        path.write_text("from akas.kernels.spec import KernelSpec\n" + export_kernel(
                            "qwen4_dense_prototype", "lossless_panel_gemv", spec, schedule
                        ))
                        binary = path.with_suffix(".tbin")
                        build_artifact(path, binary, target=target)
                        item = dict(
                            tensor=name, rows=rows, original_sha256=entry["sha256"],
                            packed_sha256=digest(binary),
                            packed_fraction=sum(x.nbytes for x in packed) / bits.nbytes,
                        )
                        with ExitStack() as launches:
                            rng = np.random.default_rng(rows)
                            x = device.from_numpy(
                                rng.normal(size=(rows, depth)).astype("float32"), dtype="bfloat16"
                            )
                            y = device.empty((rows, columns), "float32")
                            for buffer in (x, y):
                                launches.callback(buffer.release)
                            outputs = {}
                            for tag, artifact, args in (
                                ("dense", artifact_path(bundle, entry), (x, dense, y)),
                                ("packed", binary, (x, *compressed, y)),
                            ):
                                exe = device.load(artifact)
                                launches.callback(exe.release)
                                exe.launch(*args)
                                outputs[tag] = y.to_numpy().copy()
                                plan = ExecutionPlan(device)
                                plan.bind(exe, args)
                                graph = plan.capture(resources=(exe, *args))
                                launches.callback(graph.close)
                                item[tag] = measure_cuda(
                                    device, graph.launch, reset=flush, warmup=3, samples=7, repeats=1,
                                )
                            delta = outputs["dense"] - outputs["packed"]
                            item["bitwise"] = bool(np.array_equal(outputs["dense"], outputs["packed"]))
                            item["max_abs"] = float(np.max(np.abs(delta)))
                            np.testing.assert_allclose(outputs["packed"], outputs["dense"], rtol=1e-4, atol=5e-5)
                        metadata["checks"].append(item)
                        print("LOSSLESS CUDA PROJECTION", name, rows, item["bitwise"],
                              item["dense"]["median_gpu_seconds"], item["packed"]["median_gpu_seconds"],
                              flush=True)
        status = "passed" if metadata["checks"] else "failed"
    finally:
        run.update(dict(metadata=metadata, results=[]), final=True, status=status)
        print("LOSSLESS CUDA RUN", run.id, status, flush=True)


def skinny_bf16(spec, schedule):
    """Fill the grid even for a one-column, deep projection."""
    import tilelang.language as T

    rows, depth, columns = (spec.parameters[name] for name in ("r", "k", "o"))
    threads = schedule.get("threads", 128)
    vector = schedule.get("vector", 8)
    if depth % (threads * vector):
        raise ValueError("skinny projection requires complete thread vectors")

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((columns, depth), "bfloat16"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(columns, rows, threads=threads) as (column, row):
            thread = T.get_thread_binding()
            sums = T.alloc_local((vector,), "float32")
            a = T.alloc_local((vector,), "bfloat16")
            b = T.alloc_local((vector,), "bfloat16")
            for j in T.unroll(vector):
                sums[j] = 0
            for tile in T.serial(depth // (threads * vector)):
                offset = (tile * threads + thread) * vector
                for j in T.vectorized(vector):
                    a[j] = x[row, offset + j]
                    b[j] = w[column, offset + j]
                for j in T.unroll(vector):
                    sums[j] = T.ieee_fmaf(T.cast(a[j], "float32"), T.cast(b[j], "float32"), sums[j])
            shared = T.alloc_shared((threads // 32,), "float32")
            total = T.alloc_var("float32")
            total = 0
            for j in T.unroll(vector):
                total += sums[j]
            for shift in T.unroll(5):
                total += T.shfl_down(total, 16 >> shift)
            if thread % 32 == 0:
                shared[thread // 32] = total
            T.sync_threads()
            if thread == 0:
                total = 0
                for warp in T.unroll(threads // 32):
                    total += shared[warp]
                out[row, column] = total
        return out

    return compute


def vector_recurrent(spec, schedule):
    """Map slots explicitly and vectorize each warp's state load/store."""
    import tilelang.language as T

    p = spec.parameters
    slots, pool, heads, key, value = (
        p[name] for name in ("slots", "pool", "heads", "key", "value")
    )
    state_dtype = p.get("state_dtype", "float32")
    warps = schedule.get("warps", 4)
    rows_per_warp = schedule.get("rows_per_warp", 4)
    tile = warps * rows_per_warp
    vector = key // 32
    if key != 128 or value % tile:
        raise ValueError("unsupported recurrent warp tile")

    @kernel
    def compute(
        q: Tensor((slots, heads, key), "float32"),
        k: Tensor((slots, heads, key), "float32"),
        v: Tensor((slots, heads, value), "float32"),
        log_decay: Tensor((slots, heads), "float32"),
        beta: Tensor((slots, heads), "float32"),
        active: Tensor((slots,), "int32"),
        state: Tensor((pool, heads, value, key), state_dtype),
        mapping: Tensor((slots,), "int32"),
    ) -> tuple[
        Tensor((pool, heads, value, key), state_dtype), Tensor((slots, heads, value), "float32")
    ]:
        out = output((slots, heads, value), "float32")
        with T.Kernel(value // tile, heads, slots, threads=warps * 32) as (part, head, slot):
            tx = T.get_thread_binding()
            lane = tx % 32
            first_value = part * tile + tx // 32 * rows_per_warp
            request = mapping[slot]
            if (active[slot] != 0) & (request >= 0) & (request < pool):
                query = T.alloc_local((vector,), "float32")
                keys = T.alloc_local((vector,), "float32")
                rows = T.alloc_local((vector,), state_dtype)
                matrix = T.alloc_local((vector,), "float32")
                decay = T.exp(log_decay[slot, head])
                gain = beta[slot, head]
                for j in T.vectorized(vector):
                    query[j] = q[slot, head, lane * vector + j]
                    keys[j] = k[slot, head, lane * vector + j]
                for i in T.unroll(rows_per_warp):
                    row = first_value + i
                    for j in T.vectorized(vector):
                        rows[j] = state[request, head, row, lane * vector + j]
                    prediction = T.alloc_var("float32")
                    prediction = 0
                    for j in T.unroll(vector):
                        matrix[j] = T.cast(rows[j], "float32") * decay
                        prediction += matrix[j] * keys[j]
                    for shift in T.unroll(5):
                        prediction += T.shfl_down(prediction, 16 >> shift)
                    residual = v[slot, head, row] - T.shfl_sync(prediction, 0)
                    result = T.alloc_var("float32")
                    result = 0
                    for j in T.unroll(vector):
                        matrix[j] += (keys[j] * gain) * residual
                        result += matrix[j] * query[j]
                        rows[j] = T.cast(matrix[j], state_dtype)
                    for j in T.vectorized(vector):
                        state[request, head, row, lane * vector + j] = rows[j]
                    for shift in T.unroll(5):
                        result += T.shfl_down(result, 16 >> shift)
                    if lane == 0:
                        out[slot, head, row] = result
            elif lane == 0:
                for i in T.unroll(rows_per_warp):
                    out[slot, head, first_value + i] = 0
        return state, out

    return compute


def split_qsa(spec, schedule):
    """Compute sparse attention over independent ranges of selected tokens."""
    import tilelang.language as T

    p = spec.parameters
    slots, chunk, pool, capacity, selected, splits = (
        p[n] for n in ("slots", "chunk", "pool", "capacity", "selected", "splits")
    )
    rows, depth, group = slots * chunk, 256, 8
    tokens = schedule.get("tokens", 32)
    threads = tokens * 2
    tiles_per_split = T.ceildiv(T.ceildiv(selected, tokens), splits)
    partial_shape = rows, 2, splits, group, depth
    stat_shape = rows, 2, splits, group, 2

    @kernel
    def compute(
        q: Tensor((rows, 16, depth), "bfloat16"),
        kc: Tensor((pool, 2, capacity, depth), "bfloat16"),
        vc: Tensor((pool, 2, capacity, depth), "bfloat16"),
        indices: Tensor((rows, selected), "int32"),
        mapping: Tensor((slots,), "int32"),
    ) -> tuple[Tensor(partial_shape, "float32"), Tensor(stat_shape, "float32")]:
        partial = output(partial_shape, "float32")
        stats = output(stat_shape, "float32")
        with T.Kernel(rows, 2, splits, threads=threads) as (row, head, split):
            request = mapping[row // chunk]
            query = T.alloc_shared((group, depth), "bfloat16")
            key = T.alloc_shared((tokens, depth), "bfloat16")
            value = T.alloc_shared((tokens, depth), "bfloat16")
            valid = T.alloc_shared((tokens,), "int32")
            probability = T.alloc_shared((tokens, group), "bfloat16")
            score = T.alloc_fragment((tokens, group), "float32")
            result = T.alloc_fragment((depth, group), "float32")
            maximum = T.alloc_fragment((group,), "float32")
            previous = T.alloc_fragment((group,), "float32")
            correction = T.alloc_fragment((group,), "float32")
            total = T.alloc_fragment((group,), "float32")
            normalizer = T.alloc_fragment((group,), "float32")
            T.fill(maximum, -T.infinity("float32"))
            T.clear(normalizer)
            T.clear(result)
            T.copy(q[row, head * group : (head + 1) * group, :], query)
            for local in T.serial(tiles_per_split):
                begin = (split * tiles_per_split + local) * tokens
                for i in T.Parallel(tokens):
                    valid[i] = T.if_then_else(begin + i < selected, indices[row, begin + i], -1)
                for i, j in T.Parallel(tokens, depth):
                    index = valid[i]
                    live = (index >= 0) & (index < capacity) & (request >= 0) & (request < pool)
                    key[i, j] = T.if_then_else(live, kc[T.max(request, 0), head, T.max(index, 0), j], 0)
                    value[i, j] = T.if_then_else(live, vc[T.max(request, 0), head, T.max(index, 0), j], 0)
                T.gemm(key, query, score, transpose_B=True, clear_accum=True)
                T.copy(maximum, previous)
                for i, j in T.Parallel(tokens, group):
                    index = valid[i]
                    live = (index >= 0) & (index < capacity) & (request >= 0) & (request < pool)
                    score[i, j] = T.if_then_else(live, score[i, j] / 16, -T.infinity("float32"))
                T.reduce_max(score, maximum, dim=0, clear=False)
                for j in T.Parallel(group):
                    correction[j] = T.if_then_else(T.isfinite(previous[j]), T.exp(previous[j] - maximum[j]), 0)
                    normalizer[j] = normalizer[j] * correction[j]
                for i, j in T.Parallel(tokens, group):
                    score[i, j] = T.if_then_else(T.isfinite(maximum[j]), T.exp(score[i, j] - maximum[j]), 0)
                T.reduce_sum(score, total, dim=0)
                for j in T.Parallel(group):
                    normalizer[j] += total[j]
                for i, j in T.Parallel(depth, group):
                    result[i, j] = T.call_extern("float32", "__fmul_rn", result[i, j], correction[j])
                T.copy(score, probability)
                T.gemm(value, probability, result, transpose_A=True)
            for j, i in T.Parallel(group, depth):
                partial[row, head, split, j, i] = result[i, j]
            for j in T.Parallel(group):
                stats[row, head, split, j, 0] = T.if_then_else(normalizer[j] > 0, maximum[j], 0)
                stats[row, head, split, j, 1] = normalizer[j]
        return partial, stats

    return compute


def merge_qsa(spec, schedule):
    """Merge split softmax states before the original BF16 sigmoid gate."""
    import tilelang.language as T

    p = spec.parameters
    rows, splits = p["slots"] * p["chunk"], p["splits"]
    depth, group = 256, 8
    partial_shape = rows, 2, splits, group, depth
    stat_shape = rows, 2, splits, group, 2

    @kernel
    def compute(
        partial: Tensor(partial_shape, "float32"),
        stats: Tensor(stat_shape, "float32"),
        projection: Tensor((rows, 8192), "float32"),
    ) -> Tensor((rows, 4096), "bfloat16"):
        out = output((rows, 4096), "bfloat16")
        with T.Kernel(rows, 16, threads=128) as (row, head):
            factors = T.alloc_shared((splits,), "float32")
            denominator = T.alloc_shared((1,), "float32")
            if T.get_thread_binding() == 0:
                maximum = T.alloc_var("float32")
                maximum = -T.infinity("float32")
                denominator[0] = 0
                for s in T.serial(splits):
                    if stats[row, head // group, s, head % group, 1] > 0:
                        maximum = T.max(maximum, stats[row, head // group, s, head % group, 0])
                for s in T.serial(splits):
                    norm = stats[row, head // group, s, head % group, 1]
                    factors[s] = T.if_then_else(
                        norm > 0, T.exp(stats[row, head // group, s, head % group, 0] - maximum), 0
                    )
                    denominator[0] += norm * factors[s]
            T.sync_threads()
            for j in T.Parallel(depth):
                total = T.alloc_var("float32")
                total = 0
                for s in T.serial(splits):
                    total += factors[s] * partial[row, head // group, s, head % group, j]
                rounded = T.cast(T.cast(T.if_then_else(denominator[0] > 0, total / denominator[0], 0), "bfloat16"), "float32")
                gate = T.cast(T.cast(projection[row, head * depth * 2 + depth + j], "bfloat16"), "float32")
                out[row, head * depth + j] = T.cast(rounded / (1 + T.exp(-gate)), "bfloat16")
        return out

    return compute
