"""Nanbeige looped dense composition over shared operations."""

from akas.models.definition import Composition, Definition
from akas.models.nanbeige.weights import NanbeigeCheckpoint


def compose(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="webgpu",
    phase=None,
    kv_dtype="fp8",
    prefill_chunk=512,
    decode_splits=32,
    fuse_qkv=True,
):
    from dataclasses import replace

    from akas.graph import Graph

    provider = "webgpu" if provider == "hip" else provider
    c = checkpoint.config
    if provider not in ("cuda", "webgpu"):
        raise ValueError("Nanbeige requires CUDA or WebGPU")
    if kv_dtype not in ("float16", "fp8"):
        raise ValueError("Nanbeige KV cache must be float16 or fp8")
    if provider == "cuda" and kv_dtype != "float16":
        raise ValueError("Nanbeige CUDA currently requires float16 KV")
    if (
        phase not in (None, "decode", "prefill")
        or not 1 <= rows <= max_requests
        or not 1 <= chunk <= max_context <= c.max_context
        or chunk > prefill_chunk
        or type(decode_splits) is not int
        or not 1 <= decode_splits <= 128
        or decode_splits & (decode_splits - 1)
    ):
        raise ValueError("invalid Nanbeige request geometry or phase")
    g = Graph(contract="reference", phase="forward")
    b, w = rows * chunk, c.width
    weights = checkpoint.graph_weights(g, provider=provider)

    stride = min(1024, max_context)
    blocks = (max_context + stride - 1) // stride
    g.buffer("rope.fine", (stride, c.rotary), "float32", role="weight")
    g.buffer("rope.coarse", (blocks, c.rotary), "float32", role="weight")
    g.buffer("rope.tables", (stride + blocks, c.rotary), "float32", role="weight")

    tokens = g.buffer("tokens", (rows,), "int32", role="input")
    pos = g.buffer("positions", (max_requests,), "int32", role="state")
    active = g.buffer("active", (rows,), "int32", role="input")
    mapping = g.buffer("mapping", (rows,), "int32", role="input")
    row_pos, row_active, source = pos, active, tokens
    if chunk > 1:
        source = g.buffer("prefill_tokens", (b,), "int32", role="input")
        row_pos = g.buffer("row_positions", (b,), "int32")
        row_active = g.buffer("row_active", (b,), "int32")
        g("chunk_controls", dict(r=rows, chunk=chunk), pos, active, row_pos, row_active)
    controls = None
    if kv_dtype == "fp8":
        controls = g.buffer("row_controls", (b,), "float32")
        g("relative_controls", dict(r=b), row_pos, row_active, controls)

    def scratch(name, width, count=b, dtype="float32"):
        return g.buffer(name, (count * width,), dtype)

    def decode_parameters(weight, k, o):
        if chunk > 1:
            return {}
        kind = weights.parameters(weight).get("type")
        if kind == 8:
            return dict(vector_q8_webgpu=True, lanes=32, threads=256)
        if kind == 12:
            return {
                "decode_layout": (
                    12 if (k, o) == (w, c.ff) else 14 if k == c.ff else 12
                )
            }
        if kind == 13:
            return dict(
                sg=True,
                gemv_lanes=16,
                gemv_threads=128,
                gemv_unroll=4,
                gemv_chains=4,
            )
        if kind == 14:
            tiles = k // 256
            return dict(
                gemv_q6_dot=True,
                sg=True,
                gemv_threads=256,
                gemv_lanes=16,
                gemv_unroll=2 if tiles % 2 == 0 else 4,
                gemv_chains=1,
            )
        return {}

    def prefill_parameters(weight, k, o):
        if chunk <= 1:
            return {}
        kind = weights.parameters(weight).get("type")
        if b <= 32:
            layouts = {
                (12, w, c.ff): 0,
                (12, c.ff, w): 6,
                (12, c.heads * c.head_dim, w): 6,
                (12, w, c.heads * c.head_dim): 6,
                (12, w, c.kv_heads * c.head_dim): 6,
                (13, c.heads * c.head_dim, w): 6,
                (14, w, c.heads * c.head_dim): 32,
                (14, w, c.kv_heads * c.head_dim): 6,
            }
        else:
            layouts = {
                (12, w, c.ff): 22,
                (12, c.ff, w): 12,
                (12, c.heads * c.head_dim, w): 12,
                (12, w, c.heads * c.head_dim): 12,
                (12, w, c.kv_heads * c.head_dim): 12,
                (13, c.heads * c.head_dim, w): 12,
                (14, w, c.heads * c.head_dim): 33,
                (14, w, c.kv_heads * c.head_dim): 14,
            }
        return {
            "half_accum": True,
            "half_layout": layouts.get((kind, k, o), 1),
        }

    def project(name, x, weight, k, o, count=b, out=None):
        if out is None:
            out = scratch(name, o, count)
        for wb, start, n in weights.matrix(weight):
            g(
                "linear",
                dict(
                    r=count,
                    k=k,
                    o=n,
                    optimized=True,
                    short_packed=True,
                    tiled_packed=True,
                    vector_q8=True,
                    **prefill_parameters(weight, k, n),
                    output_stride=o,
                    output_offset=start,
                    **decode_parameters(weight, k, n),
                    **weights.parameters(weight),
                ),
                x,
                wb,
                out,
            )
        return out

    def project_parts(name, x, weight, k, o, count=b):
        parts = weights.matrix(weight)
        outputs = []
        for index, (wb, _start, n) in enumerate(parts):
            out = scratch(f"{name}.{index}", n, count)
            g(
                "linear",
                dict(
                    r=count,
                    k=k,
                    o=n,
                    optimized=True,
                    short_packed=True,
                    tiled_packed=True,
                    vector_q8=True,
                    **prefill_parameters(weight, k, n),
                    **decode_parameters(weight, k, n),
                    **weights.parameters(weight),
                ),
                x,
                wb,
                out,
            )
            outputs.append(out)
        return parts, outputs

    def norm(name, x, weight, count=b, width=w):
        out = scratch(name, width, count)
        g(
            "rms",
            dict(
                r=count,
                c=width,
                eps=c.epsilon,
                algorithm="parallel-tree",
                sg=True,
            ),
            x,
            weights[weight],
            out,
        )
        return out

    def add(name, x, y):
        out = scratch(name, w)
        g("add", dict(r=b, c=w), x, y, out)
        return out

    def add_norm(name, residual, x, weight, count=b, width=w):
        out = scratch(name, width, count)
        residual_out = scratch(name + ".residual", width, count)
        g(
            "add_rms",
            dict(
                r=count,
                c=width,
                eps=c.epsilon,
                algorithm="parallel-tree",
                sg=True,
            ),
            x,
            residual,
            residual_out,
            weights[weight],
            out,
        )
        return residual_out, out

    def state_buffers(index):
        shape = (max_requests, c.kv_heads, max_context, c.head_dim)
        if kv_dtype == "fp8":
            from akas.quantization.kv import pair_layout

            specs = pair_layout(kv_dtype, shape, provider=provider)
        else:
            from akas.memory.state import BufferSpec

            specs = (
                BufferSpec(shape, kv_dtype),
                BufferSpec(shape, kv_dtype),
            )
        buffers = []
        for field, spec in zip(("kc", "vc", "ks", "vs"), specs):
            buffer = g.buffer(
                f"state.{index}.{field}", spec.shape, spec.dtype, role="state"
            )
            buffers.append(buffer)
            resets.append(buffer.name)
        return buffers

    embedding_parts = []
    for index, (wb, start, n) in enumerate(weights.matrix("token_embd.weight")):
        part = scratch(f"embedding.{index}", w)
        g(
            "embedding_offset",
            dict(
                r=b,
                c=w,
                v=n,
                start=start,
                provider=provider,
                **weights.parameters("token_embd.weight"),
            ),
            source,
            wb,
            part,
        )
        embedding_parts.append(part)
    hidden = embedding_parts[0]
    for index, part in enumerate(embedding_parts[1:], 1):
        hidden = add(f"embedding.sum{index}", hidden, part)
    resets = ["positions"]
    cache = [state_buffers(i) for i in range(len(c.layers))]
    for logical in range(len(c.layers)):
        physical = logical % c.physical_layers
        p = f"blk.{physical}."
        if kv_dtype == "fp8":
            kc, vc, ks, vs = cache[logical]
        else:
            kc, vc = cache[logical]
        normal = norm(f"blk.{logical}.normalized", hidden, p + "attn_norm.weight")
        qkv_width = (c.heads + 2 * c.kv_heads) * c.head_dim
        rotary = dict(
            r=b,
            d=c.head_dim,
            theta=c.theta,
            rotary=c.rotary,
            capacity=max_context,
            stride=stride,
            blocks=blocks,
            full_head_pairs=True,
            provider=provider,
        )
        if kv_dtype == "fp8" and fuse_qkv and chunk == 1:
            fused_name = f"blk.{physical}.attn_qkv.weight"
            fused = weights.matrix(fused_name)
            if len(fused) != 1:
                raise ValueError("Nanbeige fused QKV must stay in one binding")
            wb, start, n = fused[0]
            qkv = scratch(f"blk.{logical}.qkv", qkv_width)
            g(
                "linear",
                dict(
                    r=b,
                    k=w,
                    o=n,
                    optimized=True,
                    short_packed=True,
                    tiled_packed=True,
                    vector_q8=True,
                    **prefill_parameters(fused_name, w, n),
                    output_offset=start,
                    **decode_parameters(fused_name, w, n),
                    **weights.parameters(fused_name),
                ),
                normal,
                wb,
                qkv,
            )
            g(
                "rotary_cache_q8",
                dict(
                    r=b,
                    hq=c.heads,
                    hk=c.kv_heads,
                    kh=c.kv_heads,
                    d=c.head_dim,
                    capacity=max_context,
                    chunk=chunk,
                    rotary=c.rotary,
                    stride=stride,
                    blocks=blocks,
                    full_head_pairs=True,
                    provider=provider,
                    kv_dtype=kv_dtype,
                    kv_quant="q8",
                ),
                qkv,
                kc,
                vc,
                ks,
                vs,
                controls,
                g.buffers["rope.tables"],
            )
            attention_source = qkv
            q_stride = qkv_width
        else:
            q = project(
                f"blk.{logical}.q",
                normal,
                p + "attn_q.weight",
                w,
                c.heads * c.head_dim,
            )
            k = project(
                f"blk.{logical}.k",
                normal,
                p + "attn_k.weight",
                w,
                c.kv_heads * c.head_dim,
            )
            v = project(
                f"blk.{logical}.v",
                normal,
                p + "attn_v.weight",
                w,
                c.kv_heads * c.head_dim,
            )
            qr = g.buffer(f"blk.{logical}.qr", (b, c.heads * c.head_dim), "float32")
            kr = g.buffer(f"blk.{logical}.kr", (b, c.kv_heads * c.head_dim), "float32")
            g(
                "rotary_pair",
                dict(rotary, hq=c.heads, hk=c.kv_heads),
                q,
                k,
                qr,
                kr,
                row_pos,
                g.buffers["rope.fine"],
                g.buffers["rope.coarse"],
            )
            values = g.view(f"blk.{logical}.v_matrix", v, (b, c.kv_heads * c.head_dim))
            if kv_dtype == "fp8":
                write_parameters = dict(
                    r=b,
                    h=c.heads,
                    kh=c.kv_heads,
                    d=c.head_dim,
                    capacity=max_context,
                    chunk=chunk,
                    kv_dtype=kv_dtype,
                    kv_quant="q8",
                    provider=provider,
                )
                g(
                    "cache_write_pair",
                    write_parameters,
                    kr,
                    values,
                    kc,
                    vc,
                    ks,
                    vs,
                    controls,
                )
            attention_source = g.view(
                f"blk.{logical}.qr_flat", qr, (b * c.heads * c.head_dim,)
            )
            q_stride = c.heads * c.head_dim
        if kv_dtype == "fp8":
            attention_parameters = dict(
                r=b,
                h=c.heads,
                kh=c.kv_heads,
                d=c.head_dim,
                capacity=max_context,
                chunk=chunk,
                kv_dtype=kv_dtype,
                kv_quant="q8",
                provider=provider,
                optimized=True,
                block_q=1 if chunk == 1 else 4,
                block_k=32,
                key_pad=1,
                shared_dtype="float16",
                dot_width=4,
                splits=decode_splits if chunk == 1 else 1,
                q_stride=q_stride,
            )
            if chunk == 1:
                parts = scratch(
                    f"blk.{logical}.attention_parts",
                    c.heads * decode_splits * (c.head_dim + 2),
                )
                g(
                    "attention_fp8",
                    attention_parameters,
                    attention_source,
                    kc,
                    vc,
                    ks,
                    vs,
                    parts,
                    controls,
                )
                attended = scratch(f"blk.{logical}.attended", c.heads * c.head_dim)
                g(
                    "attention_merge_fp8",
                    attention_parameters,
                    parts,
                    attended,
                    controls,
                )
            else:
                attended = scratch(f"blk.{logical}.attended", c.heads * c.head_dim)
                g(
                    "attention_fp8",
                    attention_parameters,
                    attention_source,
                    kc,
                    vc,
                    ks,
                    vs,
                    attended,
                    controls,
                )
        else:
            window = dict(
                r=b,
                h=c.heads,
                kh=c.kv_heads,
                d=c.head_dim,
                capacity=max_context,
                chunk=chunk,
                window=0,
                key_rows=32,
            )
            g(
                "window_cache",
                dict(window, h=c.heads),
                kr,
                values,
                kc,
                vc,
                row_pos,
                row_active,
            )
            splits = decode_splits if chunk == 1 else 1
            parts = scratch(
                f"blk.{logical}.attention_parts",
                c.heads * splits * (c.head_dim + 2),
            )
            attention = dict(window, splits=splits)
            if chunk == 1:
                g(
                    "window_grouped",
                    dict(attention, key_unroll=4),
                    qr,
                    kc,
                    vc,
                    row_pos,
                    row_active,
                    parts,
                )
            else:
                g(
                    "window_attention",
                    dict(attention, query_rows=4),
                    qr,
                    kc,
                    vc,
                    row_pos,
                    row_active,
                    parts,
                )
            attended = scratch(f"blk.{logical}.attended", c.heads * c.head_dim)
            g("window_merge", attention, parts, attended, row_active)
        mixed = project(
            f"blk.{logical}.attn_output",
            attended,
            p + "attn_output.weight",
            c.heads * c.head_dim,
            w,
        )
        hidden, normal = add_norm(
            f"blk.{logical}.ffn_normalized",
            hidden,
            mixed,
            p + "ffn_norm.weight",
        )
        gate = project(f"blk.{logical}.gate", normal, p + "ffn_gate.weight", w, c.ff)
        up = project(f"blk.{logical}.up", normal, p + "ffn_up.weight", w, c.ff)
        activated = scratch(f"blk.{logical}.activated", c.ff)
        g("swiglu", dict(r=b, c=c.ff), gate, up, activated)
        down = project(
            f"blk.{logical}.ffn_output", activated, p + "ffn_down.weight", c.ff, w
        )
        hidden = add(f"blk.{logical}.output", hidden, down)
        if (
            (logical + 1) % c.physical_layers == 0
            and logical + 1 < len(c.layers)
            and not c.skip_loop_final_norm
        ):
            hidden = norm(
                f"loop.{logical // c.physical_layers}.normalized",
                hidden,
                "output_norm.weight",
            )

    if chunk > 1:
        last = scratch("last_hidden", w, rows)
        g("chunk_last", dict(r=rows, c=w, chunk=chunk), hidden, last, active)
        hidden = last
    hidden = norm("normalized_output", hidden, "output_norm.weight", rows)
    head = "output.weight" if not c.tied else "token_embd.weight"
    head_parts, logit_parts = project_parts("logits", hidden, head, w, c.vocab, rows)
    if len(logit_parts) == 1:
        logits = logit_parts[0]
    else:
        if len(logit_parts) != 5:
            raise ValueError("Nanbeige output head requires five partitions")
        logits = scratch("logits", c.vocab, rows)
        g(
            "concat_parts",
            dict(
                r=rows,
                sizes=tuple(n for _, _, n in head_parts),
                offsets=tuple(start for _, start, _ in head_parts),
            ),
            *logit_parts,
            logits,
        )
    g.buffers["logits"] = replace(logits, role="output")
    sampled = g.buffer("sampled", (rows,), "int32", role="output")
    g("argmax", dict(r=rows, c=c.vocab), logits, sampled, active)
    g("next_tokens", dict(r=rows), sampled, tokens)
    g("advance", dict(r=rows, **({"chunk": chunk} if chunk > 1 else {})), pos, active)
    g.bind_requests(
        inputs={"tokens": source.name, "mapping": mapping.name, "lengths": active.name},
        prediction="sampled",
        features={"logits": "logits"},
        reset=resets,
    )
    from akas.compilation.rewrites import optimize

    g = optimize(g)
    return Composition(g)


class Nanbeige(Definition):
    """Nanbeige 4.3 dense looped text model."""

    checkpoint_type = NanbeigeCheckpoint
    checkpoint_architectures = ("nanbeige",)
    model_defaults = {
        "kv_dtype": "fp8",
        "prefill_chunk": 512,
        "decode_splits": 64,
        "fuse_qkv": True,
    }
