"""Read the original Inkling 2 Mini text weights and packed expert metadata."""

from dataclasses import replace
from pathlib import Path

from akas.checkpoints.metadata import json_document
from akas.checkpoints.safetensors import inspect_tensors, tensor_index
from akas.models.inkling2.config import Inkling2MiniConfig
from akas.text.tokenizer import Tokenizer

_PREFIX = "model.llm."
_DTYPES = {"BF16": "bfloat16", "F32": "float32", "U8": "uint8", "F8_E4M3": "uint8"}


class _InklingTokenizer(Tokenizer):
    """Format a single user message with the checkpoint's default effort."""

    def chat(self, text):
        prefix = (
            "<|message_system|><|content_text|>Thinking effort level: 0.9"
            "<|end_message|><|message_user|><|content_text|>"
        )
        return (
            self.encode(prefix, add_bos=False, parse_special=True)
            + self.encode(text, add_bos=False)
            + self.encode("<|end_message|>", add_bos=False, parse_special=True)
        )


def _expert_formats(directory):
    data = json_document((directory / "hf_quant_config.json").read_text())
    result = {}
    for group in data["model"]["parameter_groups"]:
        precision = group["compute_dtype"]
        if precision not in ("nvfp4", "mxfp8"):
            continue
        expected = (
            ("nvfp4_nearest", [1, 16])
            if precision == "nvfp4"
            else ("mxfp8_nearest", [32, 32])
        )
        if (group["weight_transform"], group["weight_block_shape"]) != expected:
            raise ValueError(f"unsupported Inkling 2 Mini {precision} encoding")
        for name in group["tensors"]:
            if name in result:
                raise ValueError(f"duplicate Inkling 2 Mini expert precision: {name}")
            result[name] = precision
    return result


def _tensors(config, formats):

    tensors = {}

    def add(name, shape, dtype="BF16"):
        tensors[_PREFIX + name] = (shape, dtype)

    width, experts, intermediate = config.width, config.experts, config.expert_width
    query, kv = config.heads * config.head_dim, config.kv_heads * config.head_dim
    add("embed.weight", (config.padded_vocab, width))
    add("unembed.weight", (config.padded_vocab, width))
    add("embed_norm.weight", (width,))
    add("norm.weight", (width,))
    add("attn_res.output_query", (width,), "F32")
    for name in (
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    ):
        add(name, (2 * len(config.loop), width), "F32")

    for layer in range(config.layers):
        prefix = f"layers.{layer}."
        local = layer in config.local_layers
        extent = config.window if local else config.relative_extent
        if layer:
            query_shape = (width,) if local else (3, width)
            add(f"attn_res.attn_queries.{layer - 1}", query_shape, "F32")
        add(f"attn_res.mlp_queries.{layer}", (width,), "F32")

        for name, shape in (
            ("attn.wq_du.weight", (query, width)),
            ("attn.wk_dv.weight", (kv, width)),
            ("attn.wv_dv.weight", (kv, width)),
            ("attn.wo_ud.weight", (width, query)),
            ("attn.gate_attn.weight", (query, width)),
            ("attn.attn_sink_proj.weight", (config.heads, width)),
            ("attn.wr_du.weight", (config.heads * config.relative_dim, width)),
            ("attn.rel_logits_proj.proj", (config.relative_dim, extent)),
            ("attn.q_l2_clip.scale", (config.heads, config.head_dim)),
            ("attn.rel_l2_clip.scale", (config.heads, config.relative_dim)),
            ("attn_sconv.weight", (width, 1, config.taps)),
            ("mlp_sconv.weight", (width, 1, config.taps)),
            ("mlp_norm.weight", (width,)),
            ("mlp.gate.weight", (experts, width)),
        ):
            add(prefix + name, shape)
        add(prefix + "mlp.gate.bias", (experts,), "F32")
        for stream in ("k", "v"):
            conv = prefix + f"attn.{stream}_sconv."
            if local:
                add(conv + "weight", (kv, 1, config.taps))
            else:
                add(conv + "static_w", (config.taps, kv))
                add(conv + "weight_proj", (config.kv_heads * config.taps, width))
        for name in (
            ("attn_norm",)
            if local
            else ("q_input_norm", "k_input_norm", "v_input_norm")
        ):
            add(prefix + name + ".weight", (width,))

        if layer in config.loop:
            rank = config.gate_rank
            for stream in ("attn", "k", "v", "mlp"):
                control = prefix + f"controllers.{stream}."
                add(control + "down_weight", (rank, 2 * width))
                add(control + "gain_weight", (width, rank))
                add(control + "forget_weight", (width, rank))

        bank = prefix + "mlp.experts."
        for part, columns, depth in (
            ("w13", 2 * intermediate, width),
            ("w2", width, intermediate),
        ):
            name = bank + part + "_weight"
            precision = formats.get(_PREFIX + name)
            if precision == "nvfp4" and depth % 16 == 0:
                add(name, (experts, columns, depth // 2), "U8")
                add(name + "_scale", (experts, columns, depth // 16), "F8_E4M3")
                add(name + "_amax", (experts,), "F32")
                add(name + "_outer_scale_denominator", (1,), "F32")
            elif precision == "mxfp8" and depth % 32 == 0 and columns % 32 == 0:
                add(name, (experts, columns, depth), "F8_E4M3")
                add(name + "_scale", (experts, columns, depth // 32), "U8")
            else:
                raise ValueError(f"unsupported or missing expert encoding: {name}")
    if formats.keys() - tensors.keys():
        raise ValueError("Inkling 2 Mini quantization metadata names unknown experts")
    return tensors


class Inkling2MiniCheckpoint:
    """Validate the text tensor contract and retain its native storage bytes."""

    weight_format = "nvfp4-mxfp8"

    def __init__(self, path, *, tokenizer=True):
        directory = Path(path)
        self.config = Inkling2MiniConfig.from_huggingface(
            json_document((directory / "config.json").read_text())
        )
        self._formats = _expert_formats(directory)
        contract = _tensors(self.config, self._formats)
        tensors = inspect_tensors(
            directory,
            tensor_index(directory),
            {name: item[0] for name, item in contract.items()},
            {name: item[1] for name, item in contract.items()},
        )
        # Output tensors use only the real vocabulary, excluding padded logits.
        head = _PREFIX + "unembed.weight"
        self._tensors = dict(tensors)
        self._tensors[head] = replace(
            tensors[head],
            shape=(self.config.vocab, self.config.width),
            nbytes=2 * self.config.vocab * self.config.width,
        )
        self.tokenizer = (
            _InklingTokenizer.from_pretrained(directory) if tokenizer else None
        )
        # Weight layout uploaded to the device. "row-major" is the checkpoint's
        # native GGUF layout; "tile-major" repacks nvfp4 expert banks into
        # grain-tile-contiguous order for the coalesced decoders. Compose reads
        # this to request the matching weight decoder.
        self.weight_layout = "row-major"

    def inventory(self):
        from collections import Counter

        return dict(
            tensors=len(self._tensors),
            encodings=dict(Counter(item.dtype for item in self._tensors.values())),
        )

    def expert_format(self, name):
        return self._formats[_PREFIX + name]

    def graph_weight(self, graph, name):
        name = _PREFIX + name
        if name in graph.buffers:
            return graph.buffer_at(name)
        tensor = self._tensors[name]
        return graph.buffer(name, tensor.shape, _DTYPES[tensor.dtype], role="weight")

    def _tile_major_transforms(self, wanted):
        """Per-tensor bit-exact repack into grain-tile-major for nvfp4 expert banks.

        Only the nvfp4 expert weight payloads and their block scales are repacked;
        the per-expert amax and denominator keep their (experts,)/(1,) shapes.
        """
        from akas.quantization.weights.nvfp4.kernel import (
            repack_tile_major_scales,
            repack_tile_major_words,
        )

        experts = self.config.experts
        transforms = {}
        for name in wanted:
            if not name.startswith(_PREFIX) or ".mlp.experts." not in name:
                continue
            part = name.rsplit(".mlp.experts.", 1)[1]
            base, _, suffix = part.partition("_weight")
            # Only nvfp4 expert payloads/scales are repacked (mxfp8 layers use a
            # different codec and are left row-major); amax/denominator keep their
            # (experts,)/(1,) shapes. Geometry is derived from each tensor's own
            # shape, not a hardcoded per-part mapping.
            base_weight_name = name[: len(name) - len(suffix)] if suffix else name
            if self._formats.get(base_weight_name) != "nvfp4":
                continue
            declared = self._tensors[name].shape
            if suffix == "" and name.endswith("_weight") and len(declared) == 3:
                e, columns, packed = declared
                depth = packed * 2  # payload stores depth//2 packed nibbles
                shape = (e, columns, depth)

                def weight_transform(raw, shape=shape, depth=depth):
                    words = raw.view("uint32").reshape(-1, depth // 8)
                    words_tm = repack_tile_major_words(words, shape)
                    return words_tm.view("uint8").reshape(raw.shape)

                transforms[name] = weight_transform
            elif suffix == "_scale" and len(declared) == 3:
                e, columns, spacked = declared
                depth = spacked * 16  # scales store depth//16 block bytes
                shape = (e, columns, depth)

                def scale_transform(raw, shape=shape, depth=depth):
                    scales = raw.reshape(-1, depth // 16)
                    scales_tm = repack_tile_major_scales(scales, shape)
                    return scales_tm.reshape(raw.shape)

                transforms[name] = scale_transform
        return transforms

    def program_upload_options(self, weights, *, model_options):
        layout = model_options.get("weight_layout", "row-major")
        if layout not in ("row-major", "tile-major"):
            raise ValueError("weight layout must be row-major or tile-major")
        return dict(weight_layout=layout) if layout != "row-major" else {}

    def upload(self, device, *, weights=None, weight_layout="row-major"):
        from akas.checkpoints.upload import upload_shards

        if device.info["provider"] != "cuda":
            raise ValueError("Inkling 2 Mini requires CUDA")
        wanted = tuple(self._tensors) if weights is None else tuple(weights)
        layouts = {name: (name, 0, self._tensors[name].shape) for name in wanted}
        if weight_layout not in ("row-major", "tile-major"):
            raise ValueError("invalid Inkling 2 Mini weight layout")
        transforms = (
            self._tile_major_transforms(wanted)
            if weight_layout == "tile-major"
            else None
        )
        self.weight_layout = weight_layout
        return upload_shards(
            device, self._tensors, wanted, layouts, transforms=transforms
        )
