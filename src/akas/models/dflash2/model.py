"""DFlash2 draft head: target-context injection and parallel candidate proposal."""

from akas.models.definition import Composition, Definition
from akas.models.dflash2.weights import DFlash2DraftCheckpoint


def compose(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="cuda",
    phase=None,
    kv_dtype="float16",
    optimized=True,
    int8_hip=False,
    draft_vocab=0,
    draft_vocab_ids=None,
    attention_window=0,
    allow_context_extension=False,
    full_attention_splits=None,
    selector_candidates=None,
    sample_path=False,
    zero_entropy=False,
    zero_entropy_beta=0.25,
    zero_entropy_seed=0,
):
    """Inject target hidden features or propose a DFlash2 candidate chain."""
    from akas.graph import Graph
    from akas.ops.attention.definition import cache_storage, floating_attention

    config = checkpoint.config
    if sample_path and (
        selector_candidates != 50 or rows != max_requests or config.block_size > 64
    ):
        raise ValueError("sampled path requires 50 candidates and dense request rows")
    phase = "proposal" if phase is None else phase
    hip_int8 = int8_hip or provider == "hip"
    weight_provider = "hip" if hip_int8 else provider
    draft_vocab = int(draft_vocab or 0)
    if selector_candidates is not None:
        from dataclasses import replace

        if type(selector_candidates) is not int or not (
            config.selector_top_k
            <= selector_candidates
            <= min(64, draft_vocab or config.vocab)
        ):
            raise ValueError("invalid expanded selector candidate count")
        # Candidate embeddings are indexed by token, independent of shortlist size.
        config = replace(config, selector_top_k=selector_candidates)
    if draft_vocab < 0 or draft_vocab % 32:
        raise ValueError("draft vocabulary must be a multiple of 32")
    attention_window = int(attention_window or 0)
    if attention_window < 0:
        raise ValueError("draft attention window must be non-negative")
    if full_attention_splits is not None and (
        type(full_attention_splits) is not int
        or full_attention_splits < 1
        or attention_window
    ):
        raise ValueError(
            "full_attention_splits requires a positive count and full attention"
        )
    if type(allow_context_extension) is not bool:
        raise ValueError("allow_context_extension must be a boolean")
    context_limit = config.max_context
    if allow_context_extension:
        if attention_window:
            raise ValueError("extended draft context requires full attention")
        # RoPE is evaluated from absolute positions. Keep the checkpoint's
        # original limit in its metadata so extrapolation remains visible.
        context_limit = min(131072, checkpoint.target_checkpoint.config.max_context)
    if type(zero_entropy) is not bool:
        raise ValueError("zero_entropy must be a boolean")
    zero_entropy_beta = float(zero_entropy_beta)
    if not 0 < zero_entropy_beta:
        raise ValueError("zero entropy beta must be positive")
    if type(zero_entropy_seed) is not int:
        raise ValueError("zero entropy seed must be an integer")
    if draft_vocab:
        if draft_vocab_ids is None or len(draft_vocab_ids) != draft_vocab:
            raise ValueError("draft vocabulary requires matching token ids")
        if any(not 0 <= int(token) < config.vocab for token in draft_vocab_ids):
            raise ValueError("draft vocabulary id is outside the target vocabulary")
    checkpoint.draft_vocab = draft_vocab if phase == "proposal" else 0
    if phase not in ("context", "proposal"):
        raise ValueError("DFlash2 requires a context or proposal phase")
    if provider not in ("cuda", "webgpu", "hip"):
        raise ValueError("DFlash2 requires a GPU graph provider")
    if kv_dtype != "float16":
        raise ValueError("DFlash2 currently requires native F16 KV")
    if (
        type(rows) is not int
        or type(chunk) is not int
        or not 1 <= rows <= max_requests
        or not 1 <= chunk <= max_context <= context_limit
    ):
        raise ValueError(
            "DFlash2 geometry exceeds the compiled request or context capacity"
        )
    if phase == "proposal" and chunk != config.block_size:
        raise ValueError("DFlash2 proposal requires its trained block geometry")

    graph = Graph(contract="reference", phase=phase)
    weights = checkpoint.graph_weights(graph, provider=weight_provider)
    count, width = rows * chunk, config.width
    tokens = graph.buffer("tokens", (rows,), "int32", role="input")
    source = (
        tokens
        if chunk == 1
        else graph.buffer("prefill_tokens", (count,), "int32", role="input")
    )
    positions = graph.buffer("positions", (rows,), "int32", role="state")
    active = graph.buffer("active", (rows,), "int32", role="input")
    mapping = graph.buffer("mapping", (rows,), "int32", role="input")
    row_positions, row_active = positions, active
    if chunk > 1:
        row_positions = graph.buffer("row_positions", (count,), "int32")
        row_active = graph.buffer("row_active", (count,), "int32")
        graph(
            "chunk_controls",
            dict(r=rows, chunk=chunk),
            positions,
            active,
            row_positions,
            row_active,
        )

    def scratch(name, channels, *, n=count, role="scratch", dtype="float32"):
        return graph.buffer(name, (n * channels,), dtype, role=role)

    quantized_inputs = {}

    def quantized(name, x, depth, count, *, block_major):
        from akas.quantization import get

        key = (x.name, block_major)
        if key not in quantized_inputs:
            storage = get("activations", "q8").storage((count, depth), provider="cuda")
            packed = graph.buffer(
                name + ".q8", storage.values.shape, storage.values.dtype
            )
            scale, total = [
                graph.buffer(name + suffix, spec.shape, spec.dtype)
                for suffix, spec in zip((".q8_scales", ".q8_sums"), storage.metadata)
            ]
            packed_meta = graph.buffer(
                name + ".q8_packed_scales", (count * depth // 32,), "uint32"
            )
            fp16_scales = graph.buffer(
                name + ".q8_fp16_scales", (count * depth // 32,), "float16"
            )
            graph(
                "quantize_q8_packed",
                dict(
                    r=count,
                    k=depth,
                    input_dtype=x.dtype,
                    packed_outputs=True,
                    block_major=block_major,
                    blocks_per_warp=1,
                    quant_version=2,
                ),
                x,
                packed,
                scale,
                total,
                packed_meta,
                fp16_scales,
            )
            quantized_inputs[key] = packed, packed_meta, fp16_scales
        return quantized_inputs[key]

    def project(name, x, weight, depth, channels, *, n=count):
        out = scratch(name, channels, n=n)
        exact = 2 <= n <= 16
        weight_type = weights.parameters(weight).get("type")
        if hip_int8 and n == 16 and weight_type in (2, 14):
            corrected = weight_type == 14 or (depth, channels) not in (
                (2048, 2048),
                (6144, 2048),
                (2048, 512),
            )
            block_major = weight != "head" and (depth, channels) not in (
                (2048, 6144),
                (2048, 128000),
            )
            packed, packed_meta, fp16_scales = quantized(
                name, x, depth, n, block_major=block_major
            )
            parameters = dict(
                r=n,
                k=depth,
                o=channels,
                ggml=True,
                type=weight_type,
                signed_q8_input=True,
                output_dtype="float32",
                accumulation_version=16,
                serial_reduction=True,
            )
            if weight_type == 2:
                parameters.update(
                    weight_layout="planar16",
                    q4_interleave=16,
                    q8_stripe=1 if block_major else 0,
                    q8_correction=corrected,
                )
                weight_buffer = weights[weight + ".planar16"]
            else:
                parameters.update(q6_interleave=32)
                weight_buffer = weights[weight]
            graph(
                "linear",
                parameters,
                packed,
                packed_meta if corrected else fp16_scales,
                weight_buffer,
                out,
            )
            return out
        graph(
            "linear",
            dict(
                r=n,
                k=depth,
                o=channels,
                optimized=optimized,
                **({"exact_rows": True} if exact else {}),
                **weights.parameters(weight),
            ),
            x,
            weights[weight],
            out,
        )
        return out

    def norm(name, x, weight, *, channels=width, n=count):
        out = scratch(name, channels, n=n)
        graph("rms", dict(r=n, c=channels, eps=config.epsilon), x, weights[weight], out)
        return out

    def add(name, left, right, *, channels=width, n=count):
        out = scratch(name, channels, n=n)
        graph("add", dict(r=n, c=channels), left, right, out)
        return out

    def rotate(name, x, heads):
        out = graph.buffer(name, (count, heads * config.head_dim), "float32")
        graph(
            "rope",
            dict(
                r=count,
                h=heads,
                d=config.head_dim,
                theta=config.theta,
                provider=provider,
                position_limit=max_context,
            ),
            x,
            out,
            row_positions,
        )
        return out

    def dynamic_conv(name, hidden, dynamic, base, side, *, n=count):
        # GGUF stores these as (2, taps, width) and (rows, 2*taps*groups).
        groups = width // config.conv_group
        hidden_view = graph.view(name + ".hidden", hidden, (n, width))
        dynamic_view = graph.view(
            name + ".dynamic", dynamic, (n, 2 * config.conv_kernel * groups)
        )
        base_view = graph.view(name + ".base", base, (2, config.conv_kernel, width))
        out = graph.buffer(name, (n * width,), "float32")
        out_view = graph.view(name + ".matrix", out, (n, width))
        graph(
            "dflash_dynamic_conv",
            dict(
                rows=n // chunk,
                chunk=chunk,
                width=width,
                kernel=config.conv_kernel,
                group=config.conv_group,
                side=side,
            ),
            hidden_view,
            dynamic_view,
            base_view,
            out_view,
        )
        return out

    parameters = dict(
        r=count,
        h=config.heads,
        kh=config.kv_heads,
        d=config.head_dim,
        capacity=max_context,
        kv_dtype=kv_dtype,
        unit_scales=True,
        provider=provider,
        optimized=optimized,
        **({"chunk": chunk} if chunk > 1 else {}),
    )
    storage = cache_storage(parameters)
    attention_parameters = {**parameters, "provider": "hip"}
    window_parameters = {
        **attention_parameters,
        "window": attention_window,
        "splits": full_attention_splits or 1,
        **({"query_rows": 4, "key_rows": 32} if full_attention_splits else {}),
    }
    caches = []
    for layer in range(config.depth):
        prefix = f"blk.{layer}."
        caches.append(
            tuple(
                graph.buffer(
                    prefix + name,
                    storage.values.shape,
                    storage.values.dtype,
                    role="state",
                )
                if name in ("kc", "vc")
                else graph.buffer(
                    prefix + name, storage.metadata[0].shape, "float32", role="state"
                )
                for name in ("kc", "vc", "ks", "vs")
            )
        )

    def write_cache(layer, hidden):
        prefix = f"blk.{layer}."
        key = project(
            prefix + "key",
            hidden,
            prefix + "attn_k.weight",
            width,
            config.kv_heads * config.head_dim,
        )
        key = norm(
            prefix + "key_norm",
            key,
            prefix + "attn_k_norm.weight",
            channels=config.head_dim,
            n=count * config.kv_heads,
        )
        key = rotate(prefix + "key_rotary", key, config.kv_heads)
        value = project(
            prefix + "value",
            hidden,
            prefix + "attn_v.weight",
            width,
            config.kv_heads * config.head_dim,
        )
        value = value.view((count, config.kv_heads * config.head_dim))
        graph(
            "cache_write",
            parameters,
            key,
            value,
            *caches[layer],
            row_positions,
            row_active,
        )

    features = {}
    if phase == "context":
        gathered = len(config.target_layers) == 5 and config.feature_width == 5 * width
        target_hidden = scratch("target_hidden", config.feature_width, role="input")
        if gathered:
            paths = graph.buffer("context_paths", (count,), "int32", role="input")
            sources = [
                graph.buffer(
                    f"context_source_{layer}",
                    (count * width,),
                    "float32",
                    role="input",
                )
                for layer in range(5)
            ]
            context_hidden = scratch("context_gathered", config.feature_width)
            graph(
                "dflash_context_gather",
                dict(rows=rows, chunk=chunk, width=width),
                paths,
                target_hidden,
                *sources,
                context_hidden,
            )
        else:
            context_hidden = target_hidden
        hidden = project(
            "context_projection",
            context_hidden,
            "fc.weight",
            config.feature_width,
            width,
        )
        hidden = norm("context_normalized", hidden, "enc.output_norm.weight")
        for layer in range(config.depth):
            write_cache(layer, hidden)
        graph("advance", dict(r=rows, chunk=chunk), positions, active)
        features["hidden_input"] = target_hidden.name
        prediction = tokens.name
    else:
        hidden = scratch("embedding", width)
        graph(
            "embedding",
            dict(
                r=count,
                c=width,
                v=config.vocab,
                start=0,
                **weights.parameters("embedding"),
            ),
            source,
            weights["embedding"],
            hidden,
        )
        limits = graph.buffer("block_limits", (count,), "int32")
        graph("block_limits", dict(r=rows, chunk=chunk), positions, active, limits)
        anchor = graph.buffer("anchor", (rows,), "int32", role="input")
        features["anchor_input"] = anchor.name
        normal = None
        for layer in range(config.depth):
            prefix = f"blk.{layer}."
            if normal is None:
                normal = norm(
                    prefix + "normalized", hidden, prefix + "attn_norm.weight"
                )
            attn_dynamic = project(
                prefix + "attn_conv_dynamic",
                normal,
                prefix + "attn_conv_proj.weight",
                width,
                2 * config.conv_kernel * (width // config.conv_group),
            )
            attn_input = dynamic_conv(
                prefix + "attn_conv_input",
                normal,
                attn_dynamic,
                weights[prefix + "attn_conv_base"],
                0,
            )
            query = project(
                prefix + "query", attn_input, prefix + "attn_q.weight", width, width
            )
            query = norm(
                prefix + "query_norm",
                query,
                prefix + "attn_q_norm.weight",
                channels=config.head_dim,
                n=count * config.heads,
            )
            query = rotate(prefix + "query_rotary", query, config.heads)
            write_cache(layer, attn_input)
            attended = scratch(prefix + "attended", width)
            if attention_window or full_attention_splits:
                # With window=0 the tiled kernel starts at key zero. Splits
                # partition the full prefix for reduction without evicting KV.
                parts = scratch(
                    prefix + "attention_parts",
                    config.heads * (config.head_dim + 2) * window_parameters["splits"],
                )
                graph(
                    "window_attention",
                    window_parameters,
                    query,
                    caches[layer][0],
                    caches[layer][1],
                    limits,
                    row_active,
                    parts,
                )
                graph(
                    "window_merge",
                    window_parameters,
                    parts,
                    attended,
                    row_active,
                )
            else:
                floating_attention(
                    graph,
                    attention_parameters,
                    query,
                    *caches[layer],
                    attended,
                    limits,
                    row_active,
                )
            projected = project(
                prefix + "attention_output",
                attended,
                prefix + "attn_output.weight",
                width,
                width,
            )
            attn_output = dynamic_conv(
                prefix + "attn_conv_output",
                projected,
                attn_dynamic,
                weights[prefix + "attn_conv_base"],
                1,
            )
            ffn_input = scratch(prefix + "attention_residual", width)
            normal = scratch(prefix + "ffn_normalized", width)
            graph(
                "add_rms",
                dict(r=count, c=width, eps=config.epsilon),
                hidden,
                attn_output,
                ffn_input,
                weights[prefix + "ffn_norm.weight"],
                normal,
            )
            ffn_dynamic = project(
                prefix + "ffn_conv_dynamic",
                normal,
                prefix + "ffn_conv_proj.weight",
                width,
                2 * config.conv_kernel * (width // config.conv_group),
            )
            ffn_input_conv = dynamic_conv(
                prefix + "ffn_conv_input",
                normal,
                ffn_dynamic,
                weights[prefix + "ffn_conv_base"],
                0,
            )
            gate = project(
                prefix + "gate",
                ffn_input_conv,
                prefix + "ffn_gate.weight",
                width,
                config.ff,
            )
            up = project(
                prefix + "up",
                ffn_input_conv,
                prefix + "ffn_up.weight",
                width,
                config.ff,
            )
            activated = scratch(prefix + "activated", config.ff)
            graph("swiglu", dict(r=count, c=config.ff), gate, up, activated)
            down = project(
                prefix + "down", activated, prefix + "ffn_down.weight", config.ff, width
            )
            ffn_output = dynamic_conv(
                prefix + "ffn_conv_output",
                down,
                ffn_dynamic,
                weights[prefix + "ffn_conv_base"],
                1,
            )
            hidden = scratch(prefix + "output", width)
            next_prefix = f"blk.{layer + 1}." if layer + 1 < config.depth else ""
            next_weight = (
                next_prefix + "attn_norm.weight"
                if next_prefix
                else "output_norm.weight"
            )
            normal = scratch(
                next_prefix + "normalized" if next_prefix else "normalized_output",
                width,
            )
            graph(
                "add_rms",
                dict(r=count, c=width, eps=config.epsilon),
                ffn_input,
                ffn_output,
                hidden,
                weights[next_weight],
                normal,
            )

        hidden = normal
        head_vocab = draft_vocab or config.vocab
        logits = project("base_logits", hidden, "head", width, head_vocab)
        selector_gate = project(
            "selector_gate",
            hidden,
            "selector_hidden.weight",
            width,
            config.selector_rank,
        )
        candidates = graph.buffer(
            "candidates", (count * config.selector_top_k,), "int32"
        )
        unary = graph.buffer(
            "candidate_unary", (count * config.selector_top_k,), "float32"
        )
        mass = graph.buffer("candidate_mass", (count,), "float32")
        graph(
            "dflash_topk",
            dict(
                rows=count,
                vocab=head_vocab,
                k=config.selector_top_k,
                topk_algorithm="shortlist",
                topk_shortlist=4,
            ),
            logits,
            candidates,
            unary,
            mass,
        )
        if draft_vocab:
            mapped = graph.buffer(
                "candidate_ids", (count * config.selector_top_k,), "int32"
            )
            graph(
                "dflash_vocab_map",
                dict(rows=count * config.selector_top_k, vocab=head_vocab),
                candidates,
                weights["draft_vocab_ids"],
                mapped,
            )
            candidates = mapped
        successor = graph.buffer(
            "successor_embeddings",
            (count * config.selector_top_k * config.selector_rank,),
            "float32",
        )
        predecessor = graph.buffer(
            "predecessor_embeddings",
            (count * config.selector_top_k * config.selector_rank,),
            "float32",
        )
        for name, weight in (
            ("successor_embeddings", "selector_successor.weight"),
            ("predecessor_embeddings", "selector_predecessor.weight"),
        ):
            graph(
                "embedding",
                dict(
                    r=count * config.selector_top_k,
                    c=config.selector_rank,
                    v=config.vocab,
                    start=0,
                    **weights.parameters(weight),
                ),
                candidates,
                weights[weight],
                successor if name == "successor_embeddings" else predecessor,
            )
        anchor_predecessor = scratch("anchor_predecessor", config.selector_rank, n=rows)
        graph(
            "embedding",
            dict(
                r=rows,
                c=config.selector_rank,
                v=config.vocab,
                start=0,
                **weights.parameters("selector_predecessor.weight"),
            ),
            anchor,
            weights["selector_predecessor.weight"],
            anchor_predecessor,
        )
        lattice = graph.buffer(
            "lattice",
            (rows * (chunk - 1) * config.selector_top_k * config.selector_top_k,),
            "float32",
        )
        graph(
            "dflash_lattice",
            dict(
                rows=rows,
                chunk=chunk,
                k=config.selector_top_k,
                rank=config.selector_rank,
            ),
            unary,
            successor,
            predecessor,
            selector_gate,
            anchor_predecessor,
            mass,
            lattice,
        )
        tree_lattice = lattice
        if zero_entropy:
            tree_lattice = graph.buffer(
                "ze_lattice",
                (rows * (chunk - 1) * config.selector_top_k * config.selector_top_k,),
                "float32",
            )
            graph(
                "dflash_ze_lattice",
                dict(
                    rows=rows,
                    chunk=chunk,
                    k=config.selector_top_k,
                    beta=zero_entropy_beta,
                    seed=zero_entropy_seed,
                ),
                lattice,
                mass,
                candidates,
                positions,
                tree_lattice,
            )
        tree_packed = graph.buffer("tree_packed", (3 * count,), "int32")
        graph(
            "dflash_tree_lattice",
            dict(rows=rows, chunk=chunk, k=config.selector_top_k),
            tree_lattice,
            candidates,
            anchor,
            tree_packed,
        )
        predicted = graph.buffer("draft_tokens", (count,), "int32", role="output")
        graph(
            "dflash_path_lattice",
            dict(
                rows=rows,
                chunk=chunk,
                k=config.selector_top_k,
            ),
            lattice,
            candidates,
            anchor,
            predicted,
        )
        prediction = predicted.name
        if sample_path:
            history = graph.buffer("draft_history", (rows, 64), "int32", role="input")
            sampled_path = graph.buffer(
                "sampled_path", (count,), "int32", role="output"
            )
            graph(
                "dflash_sample_path",
                dict(
                    rows=rows,
                    chunk=chunk,
                    k=50,
                    window=64,
                    seed=0,
                    penalty=1.1,
                    temperature=0.1,
                ),
                tree_lattice,
                candidates,
                anchor,
                positions,
                history,
                unary,
                sampled_path,
            )
            features["sampled_path"] = sampled_path.name
        features.update(
            tokens=predicted.name,
            candidates=candidates.name,
            candidate_unary=unary.name,
            candidate_mass=mass.name,
            lattice=lattice.name,
            tree_packed=tree_packed.name,
        )

    graph.resize_state_rows(max_requests)
    graph.bind_requests(
        inputs=dict(tokens=source.name, mapping=mapping.name, lengths=active.name),
        prediction=prediction,
        reset=["positions"],
        features=features,
    )
    return Composition(graph)


class DFlash2Proposer:
    """Use the common DSpark context handoff with DFlash2's sequential selector."""

    stream_prefill = True
    tree_partial = True

    @property
    def proposal_span(self):
        return self.config.block_size

    gpu_tree = True
    gpu_context_gather = True

    def __init__(self, target, draft):
        from akas.models.dspark.proposer import DSparkProposer

        self._delegate = DSparkProposer(target, draft)
        self.target, self.draft = target, draft
        self.config = draft.config
        self.closed = False
        self._tree_parents = {}

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def propose(self, requests, limits, *, target, sampling=None, choose_width=None):
        import numpy as np

        from akas.models.dspark.proposer import DSparkProposer

        DSparkProposer._check_target(self._delegate, target)
        if len(requests) != len(limits) or any(
            type(limit) is not int or not 0 <= limit <= self.config.draft_tokens
            for limit in limits
        ):
            raise ValueError("DFlash2 proposal exceeds its trained block geometry")
        if not requests or not max(limits):
            return [[] for _ in requests]
        slots = [request.slot for request in requests]
        if not (self.draft.positions[slots] == target.positions[slots]).all():
            raise ValueError("draft context is not aligned with the target prefix")
        frame = self.draft.batches.select(
            len(requests), self.config.block_size, phase="proposal"
        )
        anchors = [int(request.output[-1]) for request in requests]
        sequences = [
            [anchor, *([self.config.mask_token] * (frame.chunk - 1))]
            for anchor in anchors
        ]
        self.draft._validate_batch(slots, sequences, frame.chunk)
        frame.prepare(slots, sequences, self.draft.positions)
        values = np.zeros(frame.rows, dtype="int32")
        values[: len(anchors)] = anchors
        frame.write(frame.features["anchor_input"], values)
        sampled_path = "sampled_path" in frame.features
        if sampled_path:
            if sampling is not None and sampling != (0.1, 50, 1.1, 64, 0):
                raise ValueError("sampling parameters differ from compiled path")
            history = np.full((frame.rows, 64), -1, dtype="int32")
            for row, request in enumerate(requests):
                tail = request.output[-64:]
                history[row, 64 - len(tail) :] = tail
            frame.write("draft_history", history)
        frame.forward.run()
        self.draft.last_frame = frame
        if choose_width is not None:
            packed = (
                frame.feature("tree_packed")
                .to_numpy()
                .reshape(3, frame.rows, frame.chunk)
            )
            scores = packed[2].view(np.float32)
            widths = [
                choose_width(scores[row], limit, allow_skip=False)
                for row, limit in enumerate(limits)
            ]
            if min(widths) < 2:
                raise ValueError("no adaptive width fits the draft proposal")
        if sampling is not None and sampled_path:
            tokens = (
                frame.feature("sampled_path")
                .to_numpy()
                .reshape(frame.rows, frame.chunk)
            )
        elif sampling is None:
            tokens = frame.feature("tokens").to_numpy().reshape(frame.rows, frame.chunk)
        else:
            tokens = self._sample_block(frame, requests, sampling)
        if choose_width is not None:
            limits = [
                self._path_length(
                    packed[0, row], packed[1, row], tokens[row], width, limit
                )
                for row, (width, limit) in enumerate(zip(widths, limits))
            ]
        return [
            tokens[row, 1 : 1 + limit].astype(int).tolist()
            for row, limit in enumerate(limits)
        ]

    @staticmethod
    def _path_length(nodes, parents, sampled, width, limit):
        """Follow a sampled branch until its first leaf or off-tree draw."""
        node = 0
        for depth in range(1, min(width - 1, limit) + 1):
            children = [i for i in range(node + 1, width) if parents[i] == node]
            if not children:
                return depth - 1
            node = next((i for i in children if nodes[i] == sampled[depth]), None)
            if node is None:
                # The draw itself is part of the proposal and is always emitted.
                return depth
        return min(width - 1, limit)

    def _sample_block(self, frame, requests, sampling):
        """Reuse the matching verification sampler on parallel draft logits."""
        import numpy as np

        from akas.execution.plan import ExecutionPlan
        from akas.memory.transfer import write_many

        temperature, top_k, penalty, window, seed = sampling
        batch = self.target.batches.select(frame.rows, frame.chunk, phase="verify_tree")
        forward = batch.forward
        if getattr(self, "_sample_forward", None) is not forward:
            calls = forward.definition.calls[-4:]
            if [call.kind for call in calls] != [
                "dflash_sampler",
                "dflash_topk",
                "dflash_gumbel",
                "dflash_vocab_map",
            ] or batch.rows != frame.rows:
                raise ValueError("matching compiled draft sampler required")
            options = self.target.program["model_options"]
            ids = options["verify_vocab_ids"]
            if ids != self.draft.program["model_options"]["draft_vocab_ids"]:
                raise ValueError("draft and sampler vocabularies differ")
            self._compact_ids = {token: index for index, token in enumerate(ids)}
            params = calls[0].parameters
            self._sample_settings = (
                params["temperature"],
                calls[1].parameters["k"],
                params["penalty"],
                params["window"],
                calls[2].parameters["seed"],
            )
            self._sample_plan = ExecutionPlan(
                forward.device, forward.plan[-4:], labeled=True
            )
            self._sample_forward = forward
        if (temperature, top_k, penalty, window, seed) != self._sample_settings:
            raise ValueError("sampling parameters differ from compiled GPU sampler")
        history = np.full((frame.rows, window), -1, dtype=np.int32)
        positions = np.zeros((frame.rows, frame.chunk), dtype=np.int32)
        for row, request in enumerate(requests):
            tail = request.output[-window:]
            history[row, : len(tail)] = [self._compact_ids.get(t, -1) for t in tail]
            positions[row] = int(self.target.positions[request.slot]) + np.arange(
                frame.chunk
            )
        buffers = forward.buffers
        # Independent siblings all condition on the same committed prefix.
        write_many(
            forward.device,
            [
                (buffers["history"], history),
                (buffers["tree_parent"], np.zeros(positions.size, dtype=np.int32)),
                (
                    buffers["prefill_tokens"],
                    np.full(positions.size, -1, dtype=np.int32),
                ),
                (buffers["tree_depth_positions"], positions.reshape(-1)),
            ],
        )
        buffers["logits"].copy_from(frame.buffers["base_logits"])
        self._sample_plan.submit()
        return buffers["sampled"].to_numpy().reshape(frame.rows, frame.chunk)

    def propose_tree(self, requests, limits, *, target):
        """Build a best-first candidate tree from the DFlash2 lattice."""
        import numpy as np

        from akas.models.dspark.proposer import DSparkProposer

        DSparkProposer._check_target(self._delegate, target)
        if len(requests) != len(limits) or any(
            type(limit) is not int or not 0 <= limit <= self.config.draft_tokens
            for limit in limits
        ):
            raise ValueError("DFlash2 tree exceeds its trained block geometry")
        if not requests:
            return []
        if not max(limits) and not getattr(self, "tree_partial", False):
            return [([], [-1], []) for _ in requests]
        slots = [request.slot for request in requests]
        if not np.array_equal(self.draft.positions[slots], target.positions[slots]):
            raise ValueError("draft context is not aligned with the target prefix")
        frame = self.draft.batches.select(
            len(requests), self.config.block_size, phase="proposal"
        )
        anchors = [int(request.output[-1]) for request in requests]
        sequences = [
            [anchor, *([self.config.mask_token] * (frame.chunk - 1))]
            for anchor in anchors
        ]
        self.draft._validate_batch(slots, sequences, frame.chunk)
        frame.prepare(slots, sequences, self.draft.positions)
        values = np.zeros(frame.rows, dtype="int32")
        values[: len(anchors)] = anchors
        frame.write(frame.features["anchor_input"], values)
        frame.forward.run()
        self.draft.last_frame = frame
        if self.gpu_tree and "tree_packed" in frame.features:
            packed = (
                frame.feature("tree_packed")
                .to_numpy()
                .reshape(3, frame.rows, frame.chunk)
            )
            tokens = packed[0]
            parents = packed[1]
            scores = packed[2].view(np.float32)
            result = []
            for row, request in enumerate(requests):
                self._tree_parents[request.slot] = np.asarray(
                    parents[row], dtype=np.int32
                )
                result.append(
                    (
                        tokens[row].astype(int).tolist(),
                        parents[row].astype(int).tolist(),
                        scores[row].astype(float).tolist(),
                    )
                )
            return result
        # Backward-compatible host path for bundles without the tree kernel.
        import heapq
        from math import isfinite

        candidates = (
            frame.feature("candidates").to_numpy().reshape(frame.rows, frame.chunk, -1)
        )
        k = candidates.shape[-1]
        lattice = (
            frame.feature("lattice")
            .to_numpy()
            .reshape(frame.rows, frame.chunk - 1, k, k)
        )
        result = []
        for row, request in enumerate(requests):
            anchor = int(request.output[-1])
            tokens = [anchor] + [anchor] * (frame.chunk - 1)
            parents = [-1] * frame.chunk
            scores = [0.0] * frame.chunk
            frontier = []
            lattice_row = lattice[row].tolist()
            candidate_row = candidates[row].tolist()
            for candidate in range(k):
                score = lattice_row[0][0][candidate]
                if isfinite(score):
                    heapq.heappush(frontier, (-score, 1, candidate, 0))
            for node in range(1, frame.chunk):
                if frontier:
                    neg_score, position, candidate, parent = heapq.heappop(frontier)
                    score = -neg_score
                else:
                    position, candidate, parent, score = 1, 0, 0, -3.402823e38
                tokens[node] = candidate_row[position][candidate]
                parents[node] = parent
                scores[node] = score
                if position + 1 < frame.chunk:
                    next_position = position + 1
                    lattice_plane = lattice_row[position][candidate]
                    for child in range(k):
                        child_score = score + lattice_plane[child]
                        if isfinite(child_score):
                            heapq.heappush(
                                frontier,
                                (-child_score, next_position, child, node),
                            )
            self._tree_parents[request.slot] = np.asarray(parents, dtype=np.int32)
            result.append((tokens, parents, scores))
        return result

    def repair_decode(self, requests, outputs, positions, *, target):
        """Refresh draft context after an ordinary target decode step."""
        import numpy as np

        from akas.models.dspark.proposer import DSparkProposer

        DSparkProposer._check_target(self._delegate, target)
        if not (len(requests) == len(outputs) == len(positions)):
            raise ValueError("decode repair requires one output path per request")
        slots = [request.slot for request in requests]
        if not np.array_equal(self.draft.positions[slots], positions):
            raise ValueError("draft context is not aligned with target decode")
        teacher = getattr(target, "last_frame", None)
        if teacher is None:
            raise ValueError("target decode did not retain its feature frame")
        context = self.draft.batches.select(len(requests), 1, phase="context")
        width = self.config.width
        paths = np.zeros((context.rows, 1), dtype="int32")
        buffers = getattr(getattr(context, "forward", None), "buffers", {})
        if self.gpu_context_gather and "context_paths" in buffers:
            context.write("context_paths", paths.reshape(-1))
            for layer, name in enumerate(self.layers):
                buffers[f"context_source_{layer}"].copy_from(teacher.feature(name))
        else:
            if "context_paths" in buffers:
                context.write(
                    "context_paths",
                    np.full((context.rows,), -2, dtype="int32"),
                )
            compact = np.zeros(
                (context.rows, 1, self.config.feature_width), dtype="float32"
            )
            for layer, name in enumerate(self.layers):
                source = (
                    teacher.feature(name).to_numpy().reshape(context.rows, 1, width)
                )
                compact[:, :, layer * width : (layer + 1) * width] = source
            context.write(context.features["hidden_input"], compact.reshape(-1))
        self.draft.run_batch(slots, outputs, chunk=1, phase="context", read=False)
        for request, output in zip(requests, outputs):
            self._delegate._anchor_indices[request.slot] = len(output) - 1
            self._tree_parents.pop(request.slot, None)

    def repair_tree(
        self,
        requests,
        accepted_nodes,
        outputs,
        positions,
        *,
        target,
        chunk,
        linear=False,
    ):
        """Refresh draft KV from the accepted root-to-node feature paths."""
        import numpy as np

        from akas.models.dspark.proposer import DSparkProposer

        DSparkProposer._check_target(self._delegate, target)
        if not (len(requests) == len(accepted_nodes) == len(outputs) == len(positions)):
            raise ValueError("tree repair requires one accepted path per request")
        slots = [request.slot for request in requests]
        if not np.array_equal(self.draft.positions[slots], positions):
            raise ValueError("draft context is not aligned with the verified tree")
        teacher = target.batches.select(len(requests), chunk, phase="verify_tree")
        context = self.draft.batches.select(teacher.rows, chunk, phase="context")
        width = self.config.width
        paths = np.full((context.rows, chunk), -1, dtype=np.int32)
        lengths = []
        for row, (request, node, output) in enumerate(
            zip(requests, accepted_nodes, outputs)
        ):
            parents = (
                range(-1, chunk - 1) if linear else self._tree_parents.get(request.slot)
            )
            if parents is None:
                raise ValueError("accepted tree has no recorded proposal")
            path = []
            cursor = int(node)
            while cursor > 0:
                path.append(cursor)
                cursor = int(parents[cursor])
            path.append(0)
            path.reverse()
            if len(path) != len(output):
                raise ValueError("accepted tree path and output length differ")
            paths[row, : len(path)] = path
            lengths.append(len(path))
        buffers = getattr(getattr(context, "forward", None), "buffers", {})
        if self.gpu_context_gather and "context_paths" in buffers:
            context.write("context_paths", paths.reshape(-1))
            for layer, name in enumerate(self.layers):
                buffers[f"context_source_{layer}"].copy_from(teacher.feature(name))
        else:
            if "context_paths" in buffers:
                context.write(
                    "context_paths",
                    np.full((context.rows * chunk,), -2, dtype=np.int32),
                )
            compact = np.zeros(
                (context.rows, chunk, self.config.feature_width), dtype="float32"
            )
            for row, length in enumerate(lengths):
                path = paths[row, :length]
                for layer, name in enumerate(self.layers):
                    source = (
                        teacher.feature(name)
                        .to_numpy()
                        .reshape(teacher.rows, chunk, width)
                    )
                    compact[
                        row,
                        :length,
                        layer * width : (layer + 1) * width,
                    ] = source[row, path]
            context.write(context.features["hidden_input"], compact.reshape(-1))
        self.draft.run_batch(slots, outputs, chunk=chunk, phase="context", read=False)
        for request, output in zip(requests, outputs):
            self._delegate._anchor_indices[request.slot] = len(output) - 1
            self._tree_parents.pop(request.slot, None)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._delegate.close()


def load(
    target,
    *,
    checkpoint,
    bundle,
    graphs=True,
    checkpoint_sha256=None,
    program_sha256=None,
):
    """Open a paired DFlash2 draft from deployment data."""
    from pathlib import Path

    from akas.benchmarking.provenance import digest as checksum
    from akas.models.dflash2.model import DFlash2Draft

    if (
        checkpoint_sha256 is not None
        and checksum(Path(checkpoint)) != checkpoint_sha256
    ):
        raise ValueError("draft checkpoint bytes have changed")
    if (
        program_sha256 is not None
        and checksum(Path(bundle) / "program.json") != program_sha256
    ):
        raise ValueError("draft program manifest has changed")
    draft = DFlash2Draft(
        checkpoint,
        bundle,
        target.device,
        graphs=graphs,
        checkpoint_options=dict(target=target),
    )
    try:
        if (
            target.program.get("provider") != "hip"
            or draft.program.get("provider") != "hip"
        ):
            raise ValueError("DFlash2 is qualified only on the HIP provider")
        return DFlash2Proposer(target, draft)
    except BaseException:
        draft.close()
        raise


class DFlash2Draft(Definition):
    checkpoint_type = DFlash2DraftCheckpoint
    model_defaults = dict(kv_dtype="float16", optimized=True)
