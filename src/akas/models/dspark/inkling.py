"""Inkling 2 DSpark draft with per-layer context K/V and a Markov/RNN head."""

from dataclasses import dataclass

from akas.checkpoints.gguf import GGUF, GGUFError
from akas.models.definition import Composition, Definition
from akas.models.dspark.weights import DSparkDraftCheckpoint
from akas.quantization.weights.ggml.definition import weight_storage


@dataclass(frozen=True)
class InklingDSparkConfig:
    width: int
    ff: int
    heads: int
    kv_heads: int
    head_dim: int
    depth: int
    vocab: int
    padded_vocab: int
    epsilon: float
    theta: float
    max_context: int
    block_size: int
    markov_rank: int
    target_layers: tuple[int, ...]
    sliding_window: int
    sliding_pattern: tuple[bool, ...]
    mask_token: int = 0
    variant: str = "inkling"

    @property
    def feature_width(self):
        return self.width * len(self.target_layers)

    @property
    def attention_width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim

    @classmethod
    def from_gguf(cls, checkpoint, target):
        m, tensors = checkpoint.metadata, checkpoint.tensors
        if m.get("general.architecture") != "dflash":
            raise GGUFError("Inkling DSpark requires a DFlash sidecar")
        if "joint_proj.weight" not in tensors or "markov_ctx_mix.weight" not in tensors:
            raise GGUFError("Inkling DSpark requires the Markov context head")
        layers = m.get("dflash.target_layers")
        visits = list(target.visits())
        if (
            not isinstance(layers, list)
            or not layers
            or any(type(i) is not int or not 1 <= i <= len(visits) for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise GGUFError("invalid Inkling DSpark target layers")
        width = m["dflash.embedding_length"]
        heads = m["dflash.attention.head_count"]
        head_dim = m.get("dflash.attention.key_length", width // heads)
        rank = tensors["markov_w1.weight"].shape[1]
        depth = m["dflash.block_count"]
        window = m.get("dflash.attention.sliding_window", 0)
        pattern = m.get("dflash.attention.sliding_window_pattern", [False] * depth)
        if (
            type(window) is not int
            or window < 0
            or not isinstance(pattern, list)
            or len(pattern) != depth
            or any(type(flag) is not bool for flag in pattern)
        ):
            raise GGUFError("invalid Inkling DSpark sliding-window geometry")
        config = cls(
            width=width,
            ff=m["dflash.feed_forward_length"],
            heads=heads,
            kv_heads=m["dflash.attention.head_count_kv"],
            head_dim=head_dim,
            depth=depth,
            vocab=target.vocab,
            padded_vocab=getattr(target, "padded_vocab", target.vocab),
            epsilon=m["dflash.attention.layer_norm_rms_epsilon"],
            theta=m["dflash.rope.freq_base"],
            max_context=min(m["dflash.context_length"], target.max_context),
            block_size=m["dflash.block_size"],
            markov_rank=rank,
            target_layers=tuple(i - 1 for i in layers),
            sliding_window=window,
            sliding_pattern=tuple(pattern),
        )
        if (
            config.width != target.width
            or config.heads != target.heads
            or config.kv_heads != target.kv_heads
            or config.block_size < 2
            or config.markov_rank < 1
            or (config.sliding_window == 0) != (not any(config.sliding_pattern))
        ):
            raise GGUFError("unsupported Inkling DSpark geometry")
        return config


def tensor_shapes(config):
    c, f = config.width, config.ff
    kv, attn = config.kv_width, config.attention_width
    result = {
        "joint_proj.weight": (3 * config.markov_rank, 2 * config.markov_rank + 2 * c),
        "joint_proj.bias": (3 * config.markov_rank,),
        "markov_ctx_mix.weight": (len(config.target_layers),),
        "markov_ctx_norm.weight": (c,),
        "markov_w1.weight": (config.vocab, config.markov_rank),
        "markov_w2.weight": (config.vocab, config.markov_rank),
        "markov_w2.bias": (config.vocab,),
        "mask_embd.weight": (config.block_size - 1, c),
        "output_norm.weight": (c,),
        "token_embd_norm.weight": (c,),
    }
    for layer in range(config.depth):
        prefix = f"blk.{layer}."
        result.update(
            {
                prefix + "attn_norm.weight": (c,),
                prefix + "attn_q.weight": (attn, c),
                prefix + "attn_k.weight": (kv, c),
                prefix + "attn_v.weight": (kv, c),
                prefix + "attn_q_norm.weight": (config.head_dim,),
                prefix + "attn_k_norm.weight": (config.head_dim,),
                prefix + "attn_output.weight": (c, attn),
                prefix + "ffn_norm.weight": (c,),
                prefix + "ffn_gate.weight": (f, c),
                prefix + "ffn_up.weight": (f, c),
                prefix + "ffn_down.weight": (c, f),
                prefix + "ctx_mix.weight": (len(config.target_layers),),
                prefix + "ctx_norm.weight": (c,),
                prefix + "attn_k_ctx.weight": (kv, c),
                prefix + "attn_v_ctx.weight": (kv, c),
                prefix + "attn_k_ctx_norm.weight": (config.head_dim,),
            }
        )
    return result


class InklingDSparkDraftCheckpoint(DSparkDraftCheckpoint):
    def __init__(self, path, *, target):
        self.target = target
        self.target_checkpoint = getattr(target, "checkpoint", target)
        if not hasattr(self.target_checkpoint, "gguf"):
            raise ValueError("DSpark currently pairs with an original GGUF target")
        self.gguf = GGUF(path)
        self.config = InklingDSparkConfig.from_gguf(
            self.gguf, self.target_checkpoint.config
        )
        expected = tensor_shapes(self.config)
        if expected.keys() != self.gguf.tensors.keys():
            missing = expected.keys() - self.gguf.tensors.keys()
            extra = self.gguf.tensors.keys() - expected.keys()
            raise GGUFError(
                f"Inkling DSpark sidecar tensors differ: missing={sorted(missing)}, extra={sorted(extra)}"
            )
        for name, shape in expected.items():
            info = self.gguf.tensors[name]
            if info.shape != shape:
                raise GGUFError(f"{name}: Inkling DSpark tensor dimensions differ")
            if len(shape) == 1 and info.type != 0:
                raise GGUFError(f"{name}: expected an F32 vector")
            if len(shape) > 1:
                if info.type not in (0, 1, 2, 8, 12, 13, 14, 30):
                    raise GGUFError(f"{name}: unsupported Inkling DSpark matrix type")
                try:
                    weight_storage(info.type, shape[-1])
                except ValueError as error:
                    raise GGUFError(f"{name}: invalid row encoding") from error
        names = self.target_checkpoint.gguf.tensors
        head_source = (
            "output.weight" if "output.weight" in names else "token_embd.weight"
        )
        self.shared = {"embedding": "embed.weight", "head": "unembed.weight"}
        self.shared_sources = {
            "embed.weight": "token_embd.weight",
            "unembed.weight": head_source,
        }
        from types import SimpleNamespace

        self.shared_infos = {
            name: SimpleNamespace(
                shape=self.target_checkpoint._tensors[name].shape,
                type=names[source].type,
            )
            for name, source in self.shared_sources.items()
        }
        program = getattr(self.target, "program", {})
        q8_layout = program.get("upload_options", {}).get(
            "q8_weight_layout",
            getattr(self.target_checkpoint, "q8_weight_layout", "raw"),
        )
        self.shared_layouts = {
            "embed.weight": "raw",
            "unembed.weight": q8_layout,
        }
        padded_vocab = getattr(
            self.target_checkpoint.config, "padded_vocab", self.config.vocab
        )
        for name in set(self.shared_sources.values()):
            if names[name].shape != (padded_vocab, self.config.width):
                raise GGUFError("DSpark target embedding/head dimensions differ")
        self.tokenizer = getattr(self.target_checkpoint, "tokenizer", None)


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
):
    from akas.graph import Graph
    from akas.ops.attention.definition import cache_storage, floating_attention

    config = checkpoint.config
    phase = "proposal" if phase is None else phase
    if phase not in ("context", "proposal") or provider != "cuda":
        raise ValueError("Inkling DSpark requires CUDA context or proposal phases")
    if kv_dtype != "float16":
        raise ValueError("Inkling DSpark currently requires native F16 KV")
    if (
        type(rows) is not int
        or type(chunk) is not int
        or not 1 <= rows <= max_requests
        or not 1 <= chunk <= max_context <= config.max_context
    ):
        raise ValueError("Inkling DSpark geometry exceeds its compiled capacity")
    if phase == "proposal" and chunk > config.block_size:
        raise ValueError("Inkling DSpark proposal exceeds its trained block")

    graph = Graph(contract="reference", phase=phase)
    weights = checkpoint.graph_weights(graph, provider=provider)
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

    def project(name, x, weight, depth, channels, *, n=count):
        out = scratch(name, channels, n=n)
        graph(
            "linear",
            dict(
                r=n,
                k=depth,
                o=channels,
                optimized=optimized,
                short_packed=True,
                tiled_packed=True,
                vector_q8=True,
                **weights.parameters(weight),
            ),
            x,
            weights[weight],
            out,
        )
        return out

    def norm(name, x, weight, *, channels=width, n=count, dtype="float32"):
        out = scratch(name, channels, n=n, dtype=dtype)
        graph(
            "rms",
            dict(
                r=n,
                c=channels,
                eps=config.epsilon,
                flat=True,
                output_dtype=dtype,
            ),
            x.view((n * channels,)),
            weights[weight],
            out,
        )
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
    caches = []
    layer_settings = []
    for layer in range(config.depth):
        prefix = f"blk.{layer}."
        sliding = config.sliding_pattern[layer]
        capacity = min(max_context, config.sliding_window) if sliding else max_context
        params = dict(parameters, capacity=capacity, chunk=chunk)
        storage = cache_storage(params)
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
        layer_settings.append((params, sliding))

    def context_cache(layer, hidden):
        prefix = f"blk.{layer}."
        key = project(
            prefix + "context_key",
            hidden,
            prefix + "attn_k_ctx.weight",
            width,
            config.kv_width,
        )
        key = norm(
            prefix + "context_key_norm",
            key,
            prefix + "attn_k_ctx_norm.weight",
            channels=config.head_dim,
            n=count * config.kv_heads,
        )
        key = rotate(prefix + "context_key_rotary", key, config.kv_heads)
        value = project(
            prefix + "context_value",
            hidden,
            prefix + "attn_v_ctx.weight",
            width,
            config.kv_width,
        )
        value = value.view((count, config.kv_width))
        params, sliding = layer_settings[layer]
        if sliding:
            graph(
                "window_cache",
                params,
                key,
                value,
                caches[layer][0],
                caches[layer][1],
                row_positions,
                row_active,
            )
        else:
            graph(
                "cache_write",
                params,
                key,
                value,
                *caches[layer],
                row_positions,
                row_active,
            )

    def block_cache(layer, normal):
        prefix = f"blk.{layer}."
        key = project(
            prefix + "key", normal, prefix + "attn_k.weight", width, config.kv_width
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
            prefix + "value", normal, prefix + "attn_v.weight", width, config.kv_width
        )
        value = value.view((count, config.kv_width))
        params, sliding = layer_settings[layer]
        if sliding:
            graph(
                "window_cache",
                params,
                key,
                value,
                caches[layer][0],
                caches[layer][1],
                row_positions,
                row_active,
            )
        else:
            graph(
                "cache_write",
                params,
                key,
                value,
                *caches[layer],
                row_positions,
                row_active,
            )

    features = {}
    if phase == "context":
        target_hidden = scratch("target_hidden", config.feature_width, role="input")
        blocks = target_hidden.view((count, len(config.target_layers), width))
        for layer in range(config.depth):
            prefix = f"blk.{layer}."
            mixed = scratch(prefix + "context_mix", width)
            graph(
                "weighted_block_mix",
                dict(r=count, blocks=len(config.target_layers), c=width),
                blocks,
                weights[prefix + "ctx_mix.weight"],
                mixed.view((count, width)),
            )
            mixed = norm(prefix + "context_norm", mixed, prefix + "ctx_norm.weight")
            context_cache(layer, mixed)
        graph("advance", dict(r=rows, chunk=chunk), positions, active)
        features["hidden_input"] = target_hidden.name
        prediction = tokens.name
    else:
        anchor = graph.buffer("anchor_input", (rows,), "int32", role="input")
        target_features = scratch(
            "target_features", config.feature_width, n=rows, role="input"
        )
        features.update(
            anchor_input=anchor.name,
            target_features=target_features.name,
        )
        anchor_embedding = scratch("anchor_embedding", width, n=rows)
        graph(
            "embedding",
            dict(
                r=rows,
                c=width,
                v=config.padded_vocab,
                start=0,
                **weights.parameters("embedding"),
            ),
            anchor,
            weights["embedding"],
            anchor_embedding,
        )
        anchor_embedding = norm(
            "anchor_normalized", anchor_embedding, "token_embd_norm.weight", n=rows
        )
        masks = weights["mask_embd.weight"].view((config.block_size - 1, width))
        hidden = scratch("block_embeddings", width)
        graph(
            "dspark_block_embedding",
            dict(r=rows, chunk=chunk, c=width, block=config.block_size - 1),
            anchor_embedding.view((rows, width)),
            masks,
            hidden.view((count, width)),
        )
        limits = graph.buffer("block_limits", (count,), "int32")
        graph("block_limits", dict(r=rows, chunk=chunk), positions, active, limits)
        for layer in range(config.depth):
            prefix = f"blk.{layer}."
            normal = norm(prefix + "normalized", hidden, prefix + "attn_norm.weight")
            query = project(
                prefix + "query",
                normal,
                prefix + "attn_q.weight",
                width,
                config.attention_width,
            )
            query = norm(
                prefix + "query_norm",
                query,
                prefix + "attn_q_norm.weight",
                channels=config.head_dim,
                n=count * config.heads,
            )
            query = rotate(prefix + "query_rotary", query, config.heads)
            block_cache(layer, normal)
            attended = scratch(prefix + "attended", config.attention_width)
            params, sliding = layer_settings[layer]
            if sliding:
                parts = scratch(prefix + "parts", config.heads * (config.head_dim + 2))
                graph(
                    "window_attention",
                    dict(
                        r=count,
                        h=config.heads,
                        kh=config.kv_heads,
                        d=config.head_dim,
                        capacity=params["capacity"],
                        chunk=chunk,
                        window=config.sliding_window + chunk - 1,
                        splits=1,
                        provider=provider,
                    ),
                    query,
                    caches[layer][0],
                    caches[layer][1],
                    limits,
                    row_active,
                    parts,
                )
                graph(
                    "window_merge",
                    dict(
                        r=count,
                        h=config.heads,
                        d=config.head_dim,
                        splits=1,
                    ),
                    parts,
                    attended,
                    row_active,
                )
            else:
                floating_attention(
                    graph,
                    parameters,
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
                config.attention_width,
                width,
            )
            hidden = add(prefix + "attention_residual", hidden, projected)
            normal = norm(prefix + "ffn_normalized", hidden, prefix + "ffn_norm.weight")
            gate = project(
                prefix + "gate", normal, prefix + "ffn_gate.weight", width, config.ff
            )
            up = project(
                prefix + "up", normal, prefix + "ffn_up.weight", width, config.ff
            )
            activated = scratch(prefix + "activated", config.ff)
            graph("swiglu", dict(r=count, c=config.ff), gate, up, activated)
            down = project(
                prefix + "down", activated, prefix + "ffn_down.weight", config.ff, width
            )
            hidden = add(prefix + "output", hidden, down)
        pre_norm = hidden
        hidden = norm("normalized_output", pre_norm, "output_norm.weight")
        head_hidden = norm(
            "head_normalized_output",
            pre_norm,
            "output_norm.weight",
            dtype="bfloat16",
        )
        from akas.ops.linear.definition import project as encoded_projection
        from akas.quantization.weights import Weight

        head_info = weights.infos["target.unembed.weight"]
        head_layout = getattr(checkpoint, "shared_layouts", {}).get(
            "unembed.weight", "raw"
        )
        head_weight = Weight(
            (config.vocab, width),
            (weights["head"],),
            (
                dict(
                    rows=config.vocab,
                    format="ggml",
                    options=dict(encoding=head_info.type, layout=head_layout),
                ),
            ),
        )
        # Slot 0 is the bonus anchor and is not a draft token. Project only the
        # masked slots that actually produce proposals.
        head_tail = scratch("head_tail", width, n=count - 1, dtype="bfloat16")
        graph(
            "slice_rows",
            dict(r=count, c=width, start=1, count=count - 1, dtype="bfloat16"),
            head_hidden.view((count, width)),
            head_tail.view((count - 1, width)),
        )
        base = encoded_projection(
            graph,
            head_tail.view((count - 1, width)),
            head_weight,
            width=width,
            name="base_logits",
        )
        base_flat = base.view(((count - 1) * config.vocab,)).name

        f_rnn = scratch("f_rnn", width, n=rows)
        graph(
            "weighted_block_mix",
            dict(r=rows, blocks=len(config.target_layers), c=width),
            target_features.view((rows, len(config.target_layers), width)),
            weights["markov_ctx_mix.weight"],
            f_rnn.view((rows, width)),
        )
        f_rnn = norm("f_rnn_norm", f_rnn, "markov_ctx_norm.weight", n=rows)

        state = scratch("markov_state", config.markov_rank, n=rows)
        graph(
            "zeros",
            dict(r=rows, c=config.markov_rank),
            state.view((rows, config.markov_rank)),
        )
        previous = anchor
        predicted = source
        for index in range(1, chunk):
            prefix = f"sample.{index}."
            latent = scratch(prefix + "markov", config.markov_rank, n=rows)
            graph(
                "embedding",
                dict(
                    r=rows,
                    c=config.markov_rank,
                    v=config.vocab,
                    start=0,
                    **weights.parameters("markov_w1.weight"),
                ),
                previous,
                weights["markov_w1.weight"],
                latent,
            )
            hidden_i = scratch(prefix + "hidden", width, n=rows)
            graph(
                "select_token",
                dict(r=rows, chunk=chunk, c=width, index=index),
                hidden,
                hidden_i,
            )
            joint = scratch(prefix + "joint0", 2 * config.markov_rank, n=rows)
            graph(
                "concatenate",
                dict(
                    r=rows,
                    left=config.markov_rank,
                    right=config.markov_rank,
                ),
                state,
                latent,
                joint,
            )
            combined = scratch(
                prefix + "joint1", 2 * config.markov_rank + width, n=rows
            )
            graph(
                "concatenate",
                dict(
                    r=rows,
                    left=2 * config.markov_rank,
                    right=width,
                ),
                joint,
                hidden_i,
                combined,
            )
            joint = scratch(
                prefix + "joint", 2 * config.markov_rank + 2 * width, n=rows
            )
            graph(
                "concatenate",
                dict(
                    r=rows,
                    left=2 * config.markov_rank + width,
                    right=width,
                ),
                combined,
                f_rnn,
                joint,
            )
            projected = project(
                prefix + "joint_projection",
                joint,
                "joint_proj.weight",
                2 * config.markov_rank + 2 * width,
                3 * config.markov_rank,
                n=rows,
            )
            joint = scratch(prefix + "joint_bias", 3 * config.markov_rank, n=rows)
            graph(
                "column_bias",
                dict(r=rows, c=3 * config.markov_rank),
                projected.view((rows, 3 * config.markov_rank)),
                weights["joint_proj.bias"],
                joint.view((rows, 3 * config.markov_rank)),
            )
            gate = scratch(prefix + "gate", config.markov_rank, n=rows)
            graph(
                "slice_columns",
                dict(
                    r=rows,
                    c=3 * config.markov_rank,
                    start=0,
                    width=config.markov_rank,
                ),
                joint.view((rows, 3 * config.markov_rank)),
                gate.view((rows, config.markov_rank)),
            )
            candidate = scratch(prefix + "candidate", config.markov_rank, n=rows)
            graph(
                "slice_columns",
                dict(
                    r=rows,
                    c=3 * config.markov_rank,
                    start=config.markov_rank,
                    width=config.markov_rank,
                ),
                joint.view((rows, 3 * config.markov_rank)),
                candidate.view((rows, config.markov_rank)),
            )
            markov = scratch(prefix + "markov_out", config.markov_rank, n=rows)
            graph(
                "slice_columns",
                dict(
                    r=rows,
                    c=3 * config.markov_rank,
                    start=2 * config.markov_rank,
                    width=config.markov_rank,
                ),
                joint.view((rows, 3 * config.markov_rank)),
                markov.view((rows, config.markov_rank)),
            )
            gate_sigmoid = scratch(prefix + "gate_sigmoid", config.markov_rank, n=rows)
            graph(
                "sigmoid",
                dict(r=rows, c=config.markov_rank),
                gate.view((rows, config.markov_rank)),
                gate_sigmoid.view((rows, config.markov_rank)),
            )
            candidate_tanh = scratch(
                prefix + "candidate_tanh", config.markov_rank, n=rows
            )
            graph(
                "logit_softcap",
                dict(r=rows, c=config.markov_rank, cap=1.0),
                candidate,
                candidate_tanh,
            )
            markov_tanh = scratch(prefix + "markov_tanh", config.markov_rank, n=rows)
            graph(
                "logit_softcap",
                dict(r=rows, c=config.markov_rank, cap=1.0),
                markov,
                markov_tanh,
            )
            next_state = scratch(prefix + "state", config.markov_rank, n=rows)
            graph(
                "gated_state",
                dict(r=rows, c=config.markov_rank),
                state.view((rows, config.markov_rank)),
                gate_sigmoid.view((rows, config.markov_rank)),
                candidate_tanh.view((rows, config.markov_rank)),
                next_state.view((rows, config.markov_rank)),
            )
            state = next_state
            bias_projection = project(
                prefix + "bias",
                markov_tanh,
                "markov_w2.weight",
                config.markov_rank,
                config.vocab,
                n=rows,
            )
            base_i = scratch(prefix + "base", config.vocab, n=rows)
            graph(
                "select_token",
                dict(
                    r=rows,
                    chunk=chunk - 1,
                    c=config.vocab,
                    index=index - 1,
                ),
                base_flat,
                base_i,
            )
            # The softcap is strictly monotone, so greedy selection can consume
            # the projection plus base/bias directly without materializing logits.
            sampled = scratch(prefix + "token", 1, n=rows, dtype="int32")
            block = 1024
            parts = (config.vocab + block - 1) // block
            values = scratch(prefix + "argmax_values", parts, n=rows)
            indices = scratch(prefix + "argmax_indices", parts, n=rows, dtype="int32")
            graph(
                "argmax_biased_partial",
                dict(r=rows, c=config.vocab, block=block),
                bias_projection,
                base_i,
                weights["markov_w2.bias"],
                values.view((rows, parts)),
                indices.view((rows, parts)),
            )
            graph(
                "argmax_merge",
                dict(r=rows, c=config.vocab, block=block),
                values.view((rows, parts)),
                indices.view((rows, parts)),
                active,
                sampled,
            )
            out = scratch(
                prefix + "predictions",
                chunk,
                n=rows,
                dtype="int32",
                role="output" if index == chunk - 1 else "scratch",
            )
            graph(
                "replace_token",
                dict(r=rows, chunk=chunk, index=index),
                predicted,
                sampled,
                out,
            )
            predicted = out
            if index >= 1:
                previous = sampled
        features.update(
            tokens=predicted.name,
            confidence=predicted.name,
            logits=base_flat,
        )
        prediction = predicted.name

    graph.resize_state_rows(max_requests)
    graph.bind_requests(
        inputs=dict(tokens=source.name, mapping=mapping.name, lengths=active.name),
        prediction=prediction,
        reset=["positions"],
        features=features,
    )
    return Composition(graph)


class InklingDSparkDraft(Definition):
    checkpoint_type = InklingDSparkDraftCheckpoint
    model_defaults = dict(kv_dtype="float16", optimized=True)
