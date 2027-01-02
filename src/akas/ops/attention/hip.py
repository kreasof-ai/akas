"""HIP specializations and shared bindings.

The HIP provider registers portable implementations from kernel.py. Provider-
specific specializations remain in this module.
"""

from . import kernel as _kernel
from .definition import (
    IMPLEMENTATIONS as _CHOICES,
    SHARED_KERNELS as _SHARED_KERNELS,
)


def _exp_u20(T):
    """SLEEF-style exp used by ATen's AVX2 vector math."""
    import struct

    def float_bits(word):
        return struct.unpack("f", struct.pack("I", word))[0]

    ln_min_value = float_bits(0xC2AEAC50)
    ln_max_value = float_bits(0x42B17218)
    log2e_value = float_bits(0x3FB8AA3B)
    ln2_value = float_bits(0x3F317218)

    @T.macro
    def exp_u20(value):
        ln_min = T.float32(ln_min_value)
        ln_max = T.float32(ln_max_value)
        log2e = T.float32(log2e_value)
        ln2 = T.float32(ln2_value)
        less = value < ln_min
        src = T.min(T.max(value, ln_min), ln_max)
        fx = T.floor(T.ieee_fmaf(src, log2e, T.float32(0.5)))
        poly = T.ieee_fmaf(-fx, ln2, src)
        res = T.alloc_var("float32")
        res = T.ieee_fmaf(poly, T.float32(0.00828929059), T.float32(0.0418978221))
        res = T.ieee_fmaf(poly, res, T.float32(0.166676521))
        res = T.ieee_fmaf(poly, res, T.float32(0.499991506))
        res = T.ieee_fmaf(poly, res, T.float32(0.999999701))
        res = T.ieee_fmaf(poly, res, T.float32(1.0))
        number = (T.cast(fx, "int32") - 1 + 127) << 23
        power = T.alloc_var("float32")
        power = T.reinterpret("float32", number)
        power = T.if_then_else(less, T.float32(0.0), power)
        return (res * power) * T.float32(2.0)

    return exp_u20


_HIP_BINDINGS = {"mapped_webgpu": "mapped_webgpu"}


def __getattr__(name):
    target = _HIP_BINDINGS.get(name)
    if target is not None:

        def factory(spec, schedule):
            return getattr(_kernel, target)(spec, schedule, provider="hip")

        return factory
    if name.startswith("_kernel_"):
        return getattr(_kernel, name.removeprefix("_kernel_"))
    if name in _SHARED_KERNELS:
        return getattr(_kernel, _SHARED_KERNELS[name])
    try:
        return getattr(_kernel, name)
    except AttributeError:
        pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def rms_rope(spec, schedule):
    """Forward a normalized head through a workgroup tile to rotary mixing."""
    from tensor.compiler.pdl import Trigger, plan
    from tensor.compiler.transforms import plan as transform_plan
    from akas.kernels.spec import KernelSpec
    from akas.ops.normalization.kernel import rms

    p = dict(spec.parameters)
    reduction = p.pop("norm_algorithm")
    norm = rms(
        KernelSpec("rms", dict(r=p["r"] * p["h"], c=p["d"], eps=p.pop("eps"))),
        {"algorithm": "serial-tree"}
        if reduction == "serial-tree"
        else {"algorithm": "parallel-tree", "sg": reduction == "subgroup"},
    )
    rope = _kernel.rope(KernelSpec("rope", p), {})
    mapping = [
        dict(x="x", w="w", out="tmp"),
        dict(x="tmp", out="out", positions="positions"),
    ]
    permute = schedule.get("permute", False)
    if permute and reduction != "subgroup":
        (tree,) = transform_plan([norm], mapping[:1]).wave_tree(subgroup_size=32)
        if tree.kernel.same_as(norm):
            raise ValueError("unsupported rotary normalization tree")
        norm = tree.kernel
    placement = schedule.get("placement", "ordered")
    table = schedule.get("table", False)
    if (
        placement not in ("ordered", "prefix", "sink", "early")
        or type(permute) is not bool
        or type(table) is not bool
    ):
        raise ValueError("invalid rotary schedule")
    region = plan([norm, rope], mapping)
    if placement == "early":
        # Start after accumulation, before the first cross-lane reduction.
        _, wait = region.operations
        region = plan([norm, rope], mapping, operations=(Trigger(0, 2), wait))
    result = region.fuse_tiles(
        identical_views={"tmp"},
        private={"tmp"},
        max_shared_bytes=512,
        overlap=placement != "ordered",
        sink_reads=placement == "sink",
    )
    if len(result) != 1 or tuple(n for _, n in result[0].bindings) != (
        "x",
        "w",
        "out",
        "positions",
    ):
        raise ValueError("unsupported rotary tile")
    kernel = result[0].kernel
    if table:
        kernel = kernel.with_attr("tensor.hip.constant_lookup", "table")
    return kernel.with_attr("tensor.hip.shuffle_xor", "permute") if permute else kernel


def tile_attention(spec, schedule):
    """Version just the shared-memory copies in the existing attention loops."""
    from tensor.compiler.transforms import plan

    kernel = (
        _kernel.channel_partial(spec, {"key_rows": 16})
        if spec.kind == "tile_attention_partial"
        else _kernel.window_prefill(spec, {})
    )
    mode = schedule.get("tile_loads", "masked")
    if mode == "masked":
        return kernel
    if mode not in ("full", "bounded"):
        raise ValueError("unknown attention tile load schedule")
    names = {b.name: b.name for b in kernel.buffer_map.values()}
    (result,) = plan([kernel], [names]).specialize_tiles(
        bound_indices=mode == "bounded"
    )
    if result.kernel.same_as(kernel):
        raise ValueError("unsupported masked attention tile")
    return result.kernel


def grouped_attention(spec, schedule):
    """Change lane ownership only on the proven complete KV copy path."""
    from dataclasses import replace
    from tensor.compiler.transforms import plan

    parent = replace(spec, kind="tile_" + spec.kind.removeprefix("grouped_"))
    kernel = tile_attention(parent, {"tile_loads": spec.parameter("copy_mode")})
    elements = schedule.get("copy_elements", 1)
    names = {b.name: b.name for b in kernel.buffer_map.values()}
    (result,) = plan([kernel], [names]).group_tile_loads(elements=elements)
    if elements != 1 and result.kernel.same_as(kernel):
        raise ValueError("unsupported grouped attention copy")
    return result.kernel


def pipelined_attention(spec, schedule):
    """Stage immutable KV reads with the parent's exact copy geometry."""
    from dataclasses import replace
    from tensor.compiler.transforms import plan

    parameters = dict(spec.parameters)
    width = parameters.pop("copy_elements")
    parent = replace(
        spec,
        kind="grouped_" + spec.kind.removeprefix("pipelined_"),
        parameters=parameters,
    )
    kernel = grouped_attention(parent, {"copy_elements": width})
    modes = schedule.get("tile_pipeline", "original").split("+")
    for mode in modes:
        if mode == "original":
            continue
        names = {b.name: b.name for b in kernel.buffer_map.values()}
        layout, _, rows = mode.partition("-")
        if mode in ("broadcast", "readlane"):
            from tensor.compiler.hip.subgroup import fold_subgroup_guards

            decode = spec.kind == "pipelined_attention_partial"
            folded = kernel if decode else fold_subgroup_guards(kernel)
            (result,) = plan([folded], [names]).broadcast_rows(
                "probabilities" if decode else "probs", subgroup_size=32
            )
            if result.kernel.same_as(folded):
                raise ValueError("unsupported attention probability broadcast")
            kernel = result.kernel
        elif layout in ("keys", "values", "kv"):
            stride = 17 if spec.kind == "pipelined_attention_partial" else 33
            for name, pitch in (("keys", stride), ("values", spec.parameter("d"))):
                if layout in (name, "kv"):
                    (result,) = plan([kernel], [names]).interleave_rows(
                        name, stride=pitch, rows=int(rows)
                    )
                    if result.kernel.same_as(kernel):
                        raise ValueError("unsupported attention tile layout")
                    kernel = result.kernel
        else:
            (result,) = plan([kernel], [names]).pipeline_tiles(
                mode=mode, max_shared_bytes=65536
            )
            if result.kernel.same_as(kernel):
                raise ValueError("unsupported attention tile pipeline")
            kernel = result.kernel
    if "readlane" in modes:
        kernel = kernel.with_attr("tensor.hip.broadcast", "readlane")
    if schedule.get("permute", False):
        kernel = kernel.with_attr("tensor.hip.shuffle_xor", "permute")
    return kernel


def persistent_scores(spec, schedule):
    return _kernel.persistent_scores(spec, schedule)


def adaptive_values(spec, schedule):
    return _kernel.adaptive_values(spec, schedule)


def full_attention_small_heads_blocked(spec, schedule):
    """Small-head attention with independent FP32 value accumulators."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce

    p = spec.parameters
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    threads = schedule.get("threads", 32)
    ways = schedule.get("value_ways", 1)
    scale_query = True
    if not 0 < d <= threads or rows % chunk or not 0 < chunk <= 2048:
        raise ValueError("unsupported small-head attention geometry")
    if ways not in (1, 2, 4, 8, 16):
        raise ValueError("unsupported value accumulator count")
    shape = (rows, heads * d)
    reduce_max, reduce_sum = tree_reduce(threads, "max"), tree_reduce(threads)

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, rows, threads=threads) as (head, row):
            lane = T.get_thread_binding()
            base = row // chunk * chunk
            query = T.alloc_shared((d,), "float32")
            scores = T.alloc_shared((chunk,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            peak = T.alloc_var("float32")
            peak = -1e30
            if lane < d:
                query[lane] = q[row, head * d + lane] * d**-0.5
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    score = T.alloc_var("float32")
                    score = 0.0
                    for channel in T.serial(d):
                        score += query[channel] * k[base + index, head * d + channel]
                    if scale_query:
                        scaled = score
                    else:
                        scaled = score * d**-0.5
                    scores[index] = scaled
                    peak = T.max(peak, scaled)
            scratch[lane] = peak
            T.sync_threads()
            reduce_max(scratch, lane)
            maximum = T.alloc_var("float32")
            maximum = scratch[0]
            T.sync_threads()
            total = T.alloc_var("float32")
            total = 0.0
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    probability = T.exp(scores[index] - maximum)
                    scores[index] = probability
                    total += probability
            scratch[lane] = total
            T.sync_threads()
            reduce_sum(scratch, lane)
            if lane < d:
                values = T.alloc_local((ways,), "float32")
                for j in T.serial(ways):
                    values[j] = 0.0
                for index in T.serial(chunk):
                    values[index % ways] += (
                        scores[index] * v[base + index, head * d + lane]
                    )
                value = T.alloc_var("float32")
                value = 0.0
                for j in T.serial(ways):
                    value += values[j]
                out[row, head * d + lane] = value / scratch[0]
        return out

    return compute


def full_attention_small_heads_reference(spec, schedule):
    """Mirror FP32 reference MHA accumulation for small-head decoder attention."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce
    from akas.ops.activation.hip import sleef_exp

    p = spec.parameters
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    threads = schedule.get("threads", 32)
    if d != 24 or chunk not in (300, 400) or rows % chunk:
        raise ValueError(
            "reference small-head attention expects d=24 and chunk 300/400"
        )
    shape = (rows, heads * d)
    reduce_max = tree_reduce(threads, "max")
    scale = d**-0.5
    den_ways = 8
    qk_ways = 1
    exp = sleef_exp(T)
    den_blocked = False
    den_block = 75
    den_combine = 0
    den_offset = 0
    value_block = 150 if chunk == 300 else 192
    value_blocks = (chunk + value_block - 1) // value_block

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, rows, threads=threads) as (head, row):
            lane = T.get_thread_binding()
            base = row // chunk * chunk
            query = T.alloc_shared((d,), "float32")
            scores = T.alloc_shared((chunk,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            peak = T.alloc_var("float32")
            peak = -1e30
            if lane < d:
                query[lane] = q[row, head * d + lane] * scale
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    score = T.alloc_var("float32")
                    score = 0.0
                    if qk_ways == 1:
                        for channel in T.serial(d):
                            score = T.ieee_fmaf(
                                query[channel],
                                k[base + index, head * d + channel],
                                score,
                            )
                    else:
                        partials = T.alloc_local((qk_ways,), "float32")
                        for j in T.serial(qk_ways):
                            partials[j] = 0.0
                        for channel in T.serial(d):
                            partials[channel % qk_ways] = T.ieee_fmaf(
                                query[channel],
                                k[base + index, head * d + channel],
                                partials[channel % qk_ways],
                            )
                        for j in T.serial(qk_ways):
                            score += partials[j]
                    scores[index] = score
                    peak = T.max(peak, score)
            scratch[lane] = peak
            T.sync_threads()
            reduce_max(scratch, lane)
            maximum = T.alloc_var("float32")
            maximum = scratch[0]
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    scores[index] = exp(scores[index] - maximum)
            T.sync_threads()
            if lane == 0:
                totals = T.alloc_local((den_ways,), "float32")
                for j in T.serial(den_ways):
                    totals[j] = 0.0
                    if den_blocked:
                        for i in T.serial(den_block):
                            index = j * den_block + i
                            if index < chunk:
                                totals[j] += scores[index]
                if not den_blocked:
                    for index in T.serial(chunk):
                        totals[(index + den_offset) % den_ways] += scores[index]
                total = T.alloc_var("float32")
                total = 0.0
                if den_combine == 1:
                    total = (totals[0] + totals[1]) + (totals[2] + totals[3])
                elif den_combine == 2:
                    total = totals[3]
                    total += totals[2]
                    total += totals[1]
                    total += totals[0]
                elif den_combine == 3:
                    total = (totals[0] + totals[2]) + (totals[1] + totals[3])
                elif den_combine == 4:
                    total = (totals[0] + totals[3]) + (totals[1] + totals[2])
                else:
                    for j in T.serial(den_ways):
                        total += totals[j]
                scratch[0] = total
            T.sync_threads()
            inverse = T.float32(1.0) / scratch[0]
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    scores[index] = scores[index] * inverse
            T.sync_threads()
            if lane < d:
                values = T.alloc_local((value_blocks,), "float32")
                for j in T.serial(value_blocks):
                    values[j] = 0.0
                for index in T.serial(chunk):
                    values[index // value_block] = T.ieee_fmaf(
                        scores[index],
                        v[base + index, head * d + lane],
                        values[index // value_block],
                    )
                value = T.alloc_var("float32")
                value = 0.0
                for j in T.serial(value_blocks):
                    value += values[j]
                out[row, head * d + lane] = value
        return out

    return compute


def full_attention_small_heads_reference_32(spec, schedule):
    """Mirror FP32 reference MHA accumulation for depth-32 attention."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce
    from akas.ops.activation.hip import sleef_exp

    p = spec.parameters
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    threads = schedule.get("threads", 32)
    if d != 32 or chunk not in (300, 400) or rows % chunk:
        raise ValueError(
            "reference small-head attention expects d=32 and chunk 300/400"
        )
    shape = (rows, heads * d)
    reduce_max = tree_reduce(threads, "max")
    scale = d**-0.5
    den_ways = 8
    exp = sleef_exp(T)
    value_block = 150 if chunk == 300 else 192
    value_blocks = (chunk + value_block - 1) // value_block

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, rows, threads=threads) as (head, row):
            lane = T.get_thread_binding()
            base = row // chunk * chunk
            query = T.alloc_shared((d,), "float32")
            scores = T.alloc_shared((chunk,), "float32")
            scratch = T.alloc_shared((threads,), "float32")
            peak = T.alloc_var("float32")
            peak = -1e30
            if lane < d:
                query[lane] = q[row, head * d + lane] * scale
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    score = T.alloc_var("float32")
                    score = 0.0
                    for channel in T.serial(d):
                        score = T.ieee_fmaf(
                            query[channel],
                            k[base + index, head * d + channel],
                            score,
                        )
                    scores[index] = score
                    peak = T.max(peak, score)
            scratch[lane] = peak
            T.sync_threads()
            reduce_max(scratch, lane)
            maximum = T.alloc_var("float32")
            maximum = scratch[0]
            T.sync_threads()
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    scores[index] = exp(scores[index] - maximum)
            T.sync_threads()
            if lane == 0:
                totals = T.alloc_local((den_ways,), "float32")
                for j in T.serial(den_ways):
                    totals[j] = 0.0
                for index in T.serial(chunk):
                    totals[index % den_ways] += scores[index]
                total = T.alloc_var("float32")
                total = 0.0
                for j in T.serial(den_ways):
                    total += totals[j]
                scratch[0] = total
            T.sync_threads()
            inverse = T.float32(1.0) / scratch[0]
            for tile in T.serial(T.ceildiv(chunk, threads)):
                index = tile * threads + lane
                if index < chunk:
                    scores[index] = scores[index] * inverse
            T.sync_threads()
            if lane < d:
                values = T.alloc_local((value_blocks,), "float32")
                for j in T.serial(value_blocks):
                    values[j] = 0.0
                for index in T.serial(chunk):
                    values[index // value_block] = T.ieee_fmaf(
                        scores[index],
                        v[base + index, head * d + lane],
                        values[index // value_block],
                    )
                value = T.alloc_var("float32")
                value = 0.0
                for j in T.serial(value_blocks):
                    value += values[j]
                out[row, head * d + lane] = value
        return out

    return compute


def full_attention_reference_flash(spec, schedule):
    """Mirror the CPU flash-attention block order for FP32 vision attention."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output
    from akas.kernels.reductions import tree_reduce
    from akas.ops.activation.hip import msvc_expf

    p = spec.parameters
    rows, heads, d, chunk = (p[n] for n in ("r", "h", "d", "chunk"))
    if d != 64 or chunk > 2048:
        raise ValueError("reference flash attention expects depth 64")
    shape = (rows, heads * d)
    reduce_max = tree_reduce(64, "max")
    scale = d**-0.5
    import struct

    scalar_exp = msvc_expf(T)

    def float_bits(word):
        return struct.unpack("f", struct.pack("I", word))[0]

    ln_min_value = float_bits(0xC2AEAC50)
    ln_max_value = float_bits(0x42B17218)
    log2e_value = float_bits(0x3FB8AA3B)
    ln2_value = float_bits(0x3F317218)

    @T.macro
    def exp_u20(value):
        ln_min = T.float32(ln_min_value)
        ln_max = T.float32(ln_max_value)
        log2e = T.float32(log2e_value)
        ln2 = T.float32(ln2_value)
        less = value < ln_min
        src = T.min(T.max(value, ln_min), ln_max)
        fx = T.floor(T.ieee_fmaf(src, log2e, T.float32(0.5)))
        poly = T.ieee_fmaf(-fx, ln2, src)
        res = T.alloc_var("float32")
        res = T.ieee_fmaf(poly, T.float32(0.00828929059), T.float32(0.0418978221))
        res = T.ieee_fmaf(poly, res, T.float32(0.166676521))
        res = T.ieee_fmaf(poly, res, T.float32(0.499991506))
        res = T.ieee_fmaf(poly, res, T.float32(0.999999701))
        res = T.ieee_fmaf(poly, res, T.float32(1.0))
        number = (T.cast(fx, "int32") - 1 + 127) << 23
        power = T.alloc_var("float32")
        power = T.reinterpret("float32", number)
        power = T.if_then_else(less, T.float32(0.0), power)
        return (res * power) * T.float32(2.0)

    @kernel
    def compute(
        q: Tensor(shape, "float32"),
        k: Tensor(shape, "float32"),
        v: Tensor(shape, "float32"),
    ) -> Tensor(shape, "float32"):
        out = output(shape, "float32")
        with T.Kernel(heads, rows, threads=64) as (head, row):
            lane = T.get_thread_binding()
            query = T.alloc_shared((d,), "float32")
            scores = T.alloc_shared((512,), "float32")
            probabilities = T.alloc_shared((512,), "float32")
            accumulators = T.alloc_shared((d,), "float32")
            scratch = T.alloc_shared((64,), "float32")
            peak = T.alloc_var("float32")
            total = T.alloc_var("float32")
            peak = -1e30
            total = 0.0
            query[lane] = q[row, head * d + lane]
            T.sync_threads()
            for block in T.serial(T.ceildiv(chunk, 512)):
                start = block * 512
                for tile in T.serial(8):
                    index = start + tile * 64 + lane
                    if index < chunk and index < start + 512:
                        score = T.alloc_var("float32")
                        score = 0.0
                        for channel in T.serial(d):
                            score = T.ieee_fmaf(
                                query[channel],
                                k[index, head * d + channel],
                                score,
                            )
                        scores[index - start] = score * scale
                T.sync_threads()
                local_peak = T.alloc_var("float32")
                local_peak = -1e30
                for tile in T.serial(8):
                    index = start + tile * 64 + lane
                    if index < chunk and index < start + 512:
                        local_peak = T.max(local_peak, scores[index - start])
                scratch[lane] = local_peak
                T.sync_threads()
                reduce_max(scratch, lane)
                block_peak = T.alloc_var("float32")
                block_peak = scratch[0]
                next_peak = T.alloc_var("float32")
                next_peak = T.max(peak, block_peak)
                T.sync_threads()
                for tile in T.serial(8):
                    index = start + tile * 64 + lane
                    if index < chunk and index < start + 512:
                        offset = index - start
                        block_size = T.min(512, chunk - start)
                        vector_end = (block_size // 8) * 8
                        delta = scores[offset] - next_peak
                        if offset >= vector_end:
                            probabilities[offset] = scalar_exp(delta)
                        else:
                            probabilities[offset] = exp_u20(delta)
                T.sync_threads()
                if lane == 0:
                    totals = T.alloc_local((8,), "float32")
                    for j in T.serial(8):
                        totals[j] = 0.0
                    block_size = T.min(512, chunk - start)
                    vector_end = (block_size // 8) * 8
                    for i in T.serial(512):
                        if i < vector_end:
                            totals[i % 8] += probabilities[i]
                    block_total = T.alloc_var("float32")
                    block_total = totals[0]
                    for j in T.serial(1, 8):
                        block_total = T.call_extern(
                            "float32", "__fadd_rn", block_total, totals[j]
                        )
                    for i in T.serial(512):
                        if i >= vector_end and start + i < chunk:
                            block_total = T.call_extern(
                                "float32",
                                "__fadd_rn",
                                block_total,
                                probabilities[i],
                            )
                    factor = scalar_exp(peak - next_peak)
                    scaled_total = T.call_extern("float32", "__fmul_rn", factor, total)
                    scaled_total = T.call_extern(
                        "float32", "tensor_round_f32", scaled_total
                    )
                    total = T.call_extern(
                        "float32",
                        "__fadd_rn",
                        block_total,
                        scaled_total,
                    )
                    scratch[0] = factor
                    scratch[1] = total
                T.sync_threads()
                factor = T.alloc_var("float32")
                factor = scratch[0]
                total = scratch[1]
                peak = next_peak
                T.sync_threads()
                dst = T.alloc_var("float32")
                dst = 0.0
                value_block_size = T.min(512, chunk - start)
                for sub in T.serial(T.ceildiv(512, 192)):
                    part = T.alloc_var("float32")
                    part = 0.0
                    for i in T.serial(sub * 192, (sub + 1) * 192):
                        if i < value_block_size:
                            part = T.ieee_fmaf(
                                probabilities[i],
                                v[start + i, head * d + lane],
                                part,
                            )
                    if sub == 0:
                        if block == 0:
                            dst = part
                        else:
                            scaled_previous = T.call_extern(
                                "float32",
                                "__fmul_rn",
                                accumulators[lane],
                                factor,
                            )
                            scaled_previous = T.call_extern(
                                "float32", "tensor_round_f32", scaled_previous
                            )
                            dst = T.call_extern(
                                "float32",
                                "__fadd_rn",
                                part,
                                scaled_previous,
                            )
                    else:
                        dst = T.call_extern("float32", "__fadd_rn", dst, part)
                accumulators[lane] = dst
                T.sync_threads()
            out[row, head * d + lane] = accumulators[lane] * (1.0 / total)
        return out

    return compute


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
