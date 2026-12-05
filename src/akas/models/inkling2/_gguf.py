"""Map mainline Inkling GGUF tensors to the shared text decoder."""

from collections import Counter
from dataclasses import dataclass
from math import prod

from akas.checkpoints.gguf import GGUF, GGUFError, TYPES
from akas.models.inkling2.config import Inkling2MiniConfig
from akas.quantization.weights import Weight


@dataclass(frozen=True)
class _Tensor:
    sources: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    transform: str = ""
    encoding: int | None = None

    def graph_binding(self, graph, name, *, layout="raw"):
        if self.encoding is None:
            shape, dtype = self.shape, self.dtype
        else:
            from akas.quantization.weights.ggml.definition import weight_storage

            size, dtype = weight_storage(self.encoding, prod(self.shape))
            shape = (size,)
        buffer = (
            graph.buffer_at(name)
            if name in graph.buffers
            else graph.buffer(name, shape, dtype, role="weight")
        )
        if self.encoding is None:
            return buffer
        options = {"encoding": self.encoding}
        if layout != "raw":
            options["layout"] = layout
        return Weight(
            self.shape,
            (buffer,),
            (
                dict(
                    rows=prod(self.shape[:-1]),
                    format="ggml",
                    options=options,
                ),
            ),
        )

    def payload(self, gguf, *, tile_major, layout="raw"):
        import numpy as np

        if self.transform == "one":
            return np.ones(self.shape, dtype=self.dtype)
        if self.transform in ("q_queries", "kv_queries"):
            indices = [0, 3] if self.transform == "q_queries" else [1, 2]
            return np.concatenate([gguf.array(name)[indices] for name in self.sources])
        source = self.sources[0]
        if self.transform == "prefill_q8":
            return gguf.array(source, dtype="float16").reshape(-1)
        if self.transform.startswith("nvfp4_"):
            from akas.quantization.weights.nvfp4.kernel import (
                repack_tile_major_scales,
                repack_tile_major_words,
                unpack_gguf,
            )

            scales = self.transform.endswith("_scale")
            experts, rows, width = self.shape
            depth = width * (16 if scales else 2)
            blocks = gguf.packed(source).reshape(experts, rows, depth // 64 * 36)
            values = np.empty(self.shape, dtype="uint8")
            for expert in range(experts):
                unpacked = unpack_gguf(blocks[expert], scales=scales)
                if self.transform.startswith("nvfp4_gate"):
                    values[expert, 0::2] = unpacked[: rows // 2]
                    values[expert, 1::2] = unpacked[rows // 2 :]
                else:
                    values[expert] = unpacked
            if tile_major and scales:
                values = repack_tile_major_scales(values, (experts, rows, depth))
            elif tile_major:
                values = repack_tile_major_words(
                    values.view("uint32"), (experts, rows, depth)
                ).view("uint8")
            return values.reshape(self.shape)

        if self.encoding is not None:
            raw = gguf.packed(source)
            if self.transform == "interleave":
                experts, rows, depth = self.shape
                _, block, size = TYPES[self.encoding]
                source_rows = raw.reshape(experts, rows, depth // block * size)
                reordered = np.empty_like(source_rows)
                reordered[:, 0::2] = source_rows[:, : rows // 2]
                reordered[:, 1::2] = source_rows[:, rows // 2 :]
                raw = reordered.reshape(-1)
            if self.encoding in (0, 1):
                return raw[: prod(self.shape) * (4 if self.encoding == 0 else 2)].view(
                    "float32" if self.encoding == 0 else "float16"
                )
            _, block, size = TYPES[self.encoding]
            raw = raw[: prod(self.shape) // block * size]
            if layout == "planar":
                from akas.quantization.weights.ggml.kernel import repack_host

                return repack_host(raw, encoding=self.encoding)
            return raw

        values = gguf.array(source)
        if self.transform == "transpose":
            values = values.T
        elif self.transform == "dynamic_conv":
            values = values[:, ::-1].T
        return np.ascontiguousarray(values.reshape(self.shape))


class Checkpoint:
    """Retain GGML projection bytes and repack NVFP4 experts during upload."""

    def __init__(self, path, *, tokenizer=True):
        self.gguf = GGUF(path)
        self.config = Inkling2MiniConfig.from_gguf(self.gguf.metadata)
        self.weight_layout = "row-major"
        self._tensors = {}
        self._experts = {}
        self._declare()
        self._q8_projections = {
            name
            for name, tensor in self._tensors.items()
            if tensor.encoding == 8
            and len(tensor.shape) == 2
            and name != "embed.weight"
        }
        self._prefill_weights = {
            name + ".prefill_fp16": _Tensor(
                tensor.sources, tensor.shape, "float16", "prefill_q8", 1
            )
            for name, tensor in self._tensors.items()
            if tensor.encoding == 8
            and name.endswith((".attn.wq_du.weight", ".attn.wo_ud.weight"))
        }
        if tokenizer:
            from akas.models.inkling2._tokenizer import InklingTokenizer

            self.tokenizer = InklingTokenizer.from_gguf(self.gguf.metadata)
        else:
            self.tokenizer = None

    def _declare(self):
        c = self.config
        tensors = self.gguf.tensors

        def check(source, shape, kinds):
            info = tensors.get(source)
            if info is None or info.shape != shape or info.type not in kinds:
                raise GGUFError(
                    f"{source}: expected shape {shape} and encoding in {kinds}"
                )
            return info.type

        def tensor(name, source, shape, *, dtype="bfloat16", transform="", stored=None):
            check(source, stored or shape, (0, 1, 30))
            self._tensors[name] = _Tensor((source,), shape, dtype, transform)

        def packed(
            name, source, shape, *, stored=None, transform="", kinds=(0, 1, 8, 30)
        ):
            kind = check(source, stored or shape, kinds)
            self._tensors[name] = _Tensor((source,), shape, "uint8", transform, kind)

        packed("embed.weight", "token_embd.weight", (c.padded_vocab, c.width))
        packed(
            "unembed.weight",
            "output.weight",
            (c.vocab, c.width),
            stored=(c.padded_vocab, c.width),
        )
        tensor("embed_norm.weight", "token_embd_norm.weight", (c.width,))
        tensor("norm.weight", "output_norm.weight", (c.width,))
        tensor(
            "attn_res.output_query",
            "output_res_query.weight",
            (c.width,),
            dtype="float32",
        )

        query, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        loop_queries = []
        for layer in range(c.layers):
            model, gg = f"layers.{layer}.", f"blk.{layer}."
            local = layer in c.local_layers
            if layer:
                tensor(
                    f"attn_res.attn_queries.{layer - 1}",
                    gg + "attn_res_query.weight",
                    (c.width,) if local else (3, c.width),
                    dtype="float32",
                )
            tensor(
                f"attn_res.mlp_queries.{layer}",
                gg + "ffn_res_query.weight",
                (c.width,),
                dtype="float32",
            )
            for name, source, shape in (
                ("attn.wq_du.weight", "attn_q", (query, c.width)),
                ("attn.wk_dv.weight", "attn_k", (kv, c.width)),
                ("attn.wv_dv.weight", "attn_v", (kv, c.width)),
                ("attn.wo_ud.weight", "attn_output", (c.width, query)),
                ("attn.gate_attn.weight", "attn_gate", (query, c.width)),
                ("attn.attn_sink_proj.weight", "attn_sink_proj", (c.heads, c.width)),
                ("attn.wr_du.weight", "attn_rel", (c.heads * c.relative_dim, c.width)),
                ("mlp.gate.weight", "ffn_gate_inp", (c.experts, c.width)),
            ):
                packed(model + name, gg + source + ".weight", shape)
            for name, source, shape in (
                ("attn.q_l2_clip.scale", "attn_q_clip", (c.heads, c.head_dim)),
                ("attn.rel_l2_clip.scale", "attn_rel_clip", (c.heads, c.relative_dim)),
                ("attn_sconv.weight", "attn_post_conv", (c.width, c.taps)),
                ("mlp_sconv.weight", "ffn_post_conv", (c.width, c.taps)),
                ("mlp_norm.weight", "ffn_norm", (c.width,)),
            ):
                tensor(model + name, gg + source + ".weight", shape)
            tensor(
                model + "mlp.gate.bias",
                gg + "exp_probs_b.bias",
                (c.experts,),
                dtype="float32",
            )
            extent = c.window if local else c.relative_extent
            tensor(
                model + "attn.rel_logits_proj.proj",
                gg + "attn_rel_bias.weight",
                (c.relative_dim, extent),
                transform="transpose",
                stored=(extent, c.relative_dim),
            )
            for stream in ("k", "v"):
                dst, src = model + f"attn.{stream}_sconv.", gg + f"attn_{stream}_conv"
                if local:
                    tensor(dst + "weight", src + ".weight", (kv, c.taps))
                else:
                    tensor(
                        dst + "static_w",
                        src + ".weight",
                        (c.taps, kv),
                        transform="dynamic_conv",
                        stored=(kv, c.taps),
                    )
                    packed(
                        dst + "weight_proj",
                        src + "_proj.weight",
                        (c.kv_heads * c.taps, c.width),
                    )
            if local:
                tensor(model + "attn_norm.weight", gg + "attn_norm.weight", (c.width,))
            else:
                for stream in ("q", "k", "v"):
                    tensor(
                        model + f"{stream}_input_norm.weight",
                        gg + f"attn_{stream}_inp_norm.weight",
                        (c.width,),
                    )

            if layer in c.loop:
                source = gg + "loop_msg_query.weight"
                check(source, (4, c.width), (0,))
                loop_queries.append(source)
                for stream, alias in (
                    ("attn", "q"),
                    ("k", "k"),
                    ("v", "v"),
                    ("mlp", "ffn"),
                ):
                    for part, shape in (
                        ("down", (c.gate_rank, 2 * c.width)),
                        ("gain", (c.width, c.gate_rank)),
                        ("forget", (c.width, c.gate_rank)),
                    ):
                        tensor(
                            model + f"controllers.{stream}.{part}_weight",
                            gg + f"loop_{alias}_ctrl_{part}.weight",
                            shape,
                        )

            for part, source, rows, depth in (
                ("w13", "ffn_gate_up_exps", 2 * c.expert_width, c.width),
                ("w2", "ffn_down_exps", c.width, c.expert_width),
            ):
                name = model + f"mlp.experts.{part}_weight"
                source = gg + source
                shape = (c.experts, rows, depth)
                kind = check(source + ".weight", shape, (8, 12, 13, 14, 40))
                if kind == 40:
                    self._experts[name] = "nvfp4"
                    layout = "nvfp4_gate" if part == "w13" else "nvfp4_down"
                    self._tensors[name] = _Tensor(
                        (source + ".weight",),
                        (c.experts, rows, depth // 2),
                        "uint8",
                        layout,
                    )
                    self._tensors[name + "_scale"] = _Tensor(
                        (source + ".weight",),
                        (c.experts, rows, depth // 16),
                        "uint8",
                        layout + "_scale",
                    )
                    tensor(
                        name + "_amax", source + ".scale", (c.experts,), dtype="float32"
                    )
                    self._tensors[name + "_outer_scale_denominator"] = _Tensor(
                        (), (1,), "float32", "one"
                    )
                else:
                    if source + ".scale" in tensors:
                        raise GGUFError(
                            f"{source}: unexpected scale for {TYPES[kind][0]}"
                        )
                    self._experts[name] = "ggml"
                    packed(
                        name,
                        source + ".weight",
                        shape,
                        kinds=(kind,),
                        transform="interleave" if part == "w13" else "",
                    )

        for suffix, transform in (("", "q_queries"), ("_kv", "kv_queries")):
            self._tensors[f"middle_cycle_cross_pass{suffix}_queries"] = _Tensor(
                tuple(loop_queries),
                (2 * len(loop_queries), c.width),
                "float32",
                transform,
            )

    def expert_format(self, name):
        return self._experts[name]

    def graph_weight(self, graph, name):
        return self._tensors[name].graph_binding(graph, name)

    def projection_weight(self, graph, name, *, expanded, layout):
        prefill = name + ".prefill_fp16"
        if expanded and prefill in self._prefill_weights:
            return self._prefill_weights[prefill].graph_binding(graph, prefill)
        return self._tensors[name].graph_binding(
            graph, name, layout=layout if name in self._q8_projections else "raw"
        )

    def inventory(self):
        names = {name for entry in self._tensors.values() for name in entry.sources}
        infos = [self.gguf.tensors[name] for name in names]
        return dict(
            format="gguf",
            tensors=len(infos),
            encodings=dict(Counter(info.encoding for info in infos)),
            weight_bytes=sum(info.nbytes for info in infos),
        )

    def program_upload_options(self, weights, *, model_options):
        expanded = weights.keys() - self._tensors.keys()
        if expanded - self._prefill_weights.keys():
            raise GGUFError("compiled Inkling GGUF weights differ from the checkpoint")
        options = dict(weight_layout=model_options.get("weight_layout", "row-major"))
        q8_layout = model_options.get("q8_weight_layout", "raw")
        if q8_layout != "raw":
            options["q8_weight_layout"] = q8_layout
        if expanded:
            options["weights"] = list(weights)
        return options

    def upload(
        self, device, *, weights=None, weight_layout="row-major", q8_weight_layout="raw"
    ):
        if device.info["provider"] != "cuda" or weight_layout not in (
            "row-major",
            "tile-major",
        ):
            raise ValueError(
                "Inkling 2 Mini GGUF requires CUDA and a supported weight layout"
            )
        if q8_weight_layout not in ("raw", "planar"):
            raise ValueError("Q8_0 projection layout must be raw or planar")
        self.weight_layout = weight_layout
        self.q8_weight_layout = q8_weight_layout

        entries = {**self._tensors, **self._prefill_weights}
        wanted = self._tensors if weights is None else weights
        result = {}
        try:
            for name in wanted:
                entry = entries[name]
                layout = q8_weight_layout if name in self._q8_projections else "raw"
                values = entry.payload(
                    self.gguf, tile_major=weight_layout == "tile-major", layout=layout
                )
                kwargs = {"dtype": "bfloat16"} if entry.dtype == "bfloat16" else {}
                result[name] = device.from_numpy(values, **kwargs)
                del values
                for source in entry.sources:
                    self.gguf.discard(source)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise
