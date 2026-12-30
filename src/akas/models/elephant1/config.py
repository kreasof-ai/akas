"""Elephant-1 geometry: Qwen3.5-9B dense backbone and its vision tower."""

from __future__ import annotations

import math
from dataclasses import dataclass

from akas.models.qwen35.config import Qwen35DenseConfig


@dataclass(frozen=True)
class Elephant1VisionConfig:
    depth: int = 27
    width: int = 1152
    intermediate: int = 4304
    heads: int = 16
    patch: int = 16
    temporal_patch: int = 2
    spatial_merge: int = 2
    position_grid: int = 48
    out_width: int = 4096
    rope_theta: float = 10000.0
    epsilon: float = 1e-6

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def patch_dim(self):
        return 3 * self.temporal_patch * self.patch * self.patch

    @property
    def merged_width(self):
        return self.width * self.spatial_merge**2


@dataclass(frozen=True)
class Elephant1Config(Qwen35DenseConfig):
    """Dense language model plus the block-bidirectional decision contract."""

    tied_embeddings: bool = False
    attention_mask: str = "block_bidirectional"
    vision: Elephant1VisionConfig = Elephant1VisionConfig()

    def expected_tensors(self):
        return expected_tensors(self)


def parse_config(value):
    return parse_decision_backbone(
        value, Elephant1Config, Elephant1VisionConfig(), 12288
    )


def parse_decision_backbone(value, config_type, tower, intermediate):
    text = value["text_config"]
    rope = text["rope_parameters"]
    if (
        text["model_type"] != "qwen3_5_text"
        or text["hidden_act"] != "silu"
        or not text["attn_output_gate"]
        or text["attention_bias"]
        or text["linear_conv_kernel_dim"] != 4
        or rope["rope_type"] != "default"
        or not rope["mrope_interleaved"]
        or rope["mrope_section"] != [11, 11, 10]
    ):
        raise ValueError("unsupported Elephant-1 text configuration")
    layers = tuple(text["layer_types"])
    expected_layers = (("linear_attention",) * 3 + ("full_attention",)) * 8
    if layers != expected_layers:
        raise ValueError("Elephant-1 requires eight hybrid attention units")
    if config_type is Elephant1Config and value.get("tie_word_embeddings") is not False:
        raise ValueError("Elephant-1 requires its untied language-model head")
    vision = value.get("vision_config") or {}
    if (
        vision.get("depth") != tower.depth
        or vision.get("hidden_size") != tower.width
        or vision.get("intermediate_size") != tower.intermediate
        or vision.get("num_heads") != 16
        or vision.get("patch_size") != 16
        or vision.get("temporal_patch_size") != 2
        or vision.get("spatial_merge_size") != 2
        or vision.get("num_position_embeddings") != 2304
        or vision.get("out_hidden_size") != tower.out_width
        or vision.get("hidden_act") != "gelu_pytorch_tanh"
    ):
        raise ValueError("unsupported Elephant-1 vision configuration")
    config = config_type(
        width=text["hidden_size"],
        intermediate=text["intermediate_size"],
        vocab=text["vocab_size"],
        layers=layers,
        heads=text["num_attention_heads"],
        kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        key_heads=text["linear_num_key_heads"],
        value_heads=text["linear_num_value_heads"],
        key_dim=text["linear_key_head_dim"],
        value_dim=text["linear_value_head_dim"],
        epsilon=float(text["rms_norm_eps"]),
        theta=float(rope["rope_theta"]),
        rotary_dim=int(text["head_dim"] * rope["partial_rotary_factor"]),
        context_limit=text["max_position_embeddings"],
        tied_embeddings=False,
        attention_mask="block_bidirectional",
        vision=tower,
    )
    if (
        config.width != tower.out_width
        or config.intermediate != intermediate
        or config.vocab != 248320
        or config.heads != 16
        or config.kv_heads != 4
        or config.head_dim != 256
        or config.rotary_dim != 64
        or config.key_heads != 16
        or config.value_heads != 32
        or config.key_dim != 128
        or config.value_dim != 128
        or len(config.layers) != 32
        or not math.isfinite(config.epsilon)
        or config.epsilon <= 0
        or not math.isfinite(config.theta)
        or config.theta <= 0
    ):
        raise ValueError("unsupported Elephant-1 geometry")
    return config


def expected_language_tensors(config):
    shapes = {
        "model.language_model.embed_tokens.weight": (config.vocab, config.width),
        "model.language_model.norm.weight": (config.width,),
        "lm_head.weight": (config.vocab, config.width),
    }
    for layer, kind in enumerate(config.layers):
        root = f"model.language_model.layers.{layer}."
        shapes[root + "input_layernorm.weight"] = (config.width,)
        shapes[root + "post_attention_layernorm.weight"] = (config.width,)
        for name, shape in (
            ("gate", (config.intermediate, config.width)),
            ("up", (config.intermediate, config.width)),
            ("down", (config.width, config.intermediate)),
        ):
            shapes[root + "mlp." + name + "_proj.weight"] = shape
        if kind == "linear_attention":
            prefix = root + "linear_attn."
            shapes.update(
                {
                    prefix + "A_log": (config.value_heads,),
                    prefix + "dt_bias": (config.value_heads,),
                    prefix + "conv1d.weight": (config.qkv_width, 1, 4),
                    prefix + "norm.weight": (config.value_dim,),
                }
            )
            for name, shape in (
                ("qkv", (config.qkv_width, config.width)),
                ("z", (config.value_width, config.width)),
                ("a", (config.value_heads, config.width)),
                ("b", (config.value_heads, config.width)),
            ):
                shapes[prefix + "in_proj_" + name + ".weight"] = shape
            shapes[prefix + "out_proj.weight"] = (config.width, config.value_width)
        else:
            prefix = root + "self_attn."
            for name, shape in (
                ("q", (2 * config.heads * config.head_dim, config.width)),
                ("k", (config.kv_heads * config.head_dim, config.width)),
                ("v", (config.kv_heads * config.head_dim, config.width)),
                ("o", (config.width, config.heads * config.head_dim)),
            ):
                shapes[prefix + name + "_proj.weight"] = shape
            for name in ("q_norm", "k_norm"):
                shapes[prefix + name + ".weight"] = (config.head_dim,)
    return shapes


def expected_vision_tensors(config):
    v = config.vision
    shapes = {
        "model.visual.patch_embed.proj.weight": (
            v.width,
            3,
            v.temporal_patch,
            v.patch,
            v.patch,
        ),
        "model.visual.patch_embed.proj.bias": (v.width,),
        "model.visual.pos_embed.weight": (
            v.position_grid * v.position_grid,
            v.width,
        ),
    }
    for layer in range(v.depth):
        root = f"model.visual.blocks.{layer}."
        shapes[root + "norm1.weight"] = (v.width,)
        shapes[root + "norm1.bias"] = (v.width,)
        shapes[root + "norm2.weight"] = (v.width,)
        shapes[root + "norm2.bias"] = (v.width,)
        for name, shape in (
            ("attn.qkv.weight", (3 * v.width, v.width)),
            ("attn.qkv.bias", (3 * v.width,)),
            ("attn.proj.weight", (v.width, v.width)),
            ("attn.proj.bias", (v.width,)),
            ("mlp.linear_fc1.weight", (v.intermediate, v.width)),
            ("mlp.linear_fc1.bias", (v.intermediate,)),
            ("mlp.linear_fc2.weight", (v.width, v.intermediate)),
            ("mlp.linear_fc2.bias", (v.width,)),
        ):
            shapes[root + name] = shape
    shapes.update(
        {
            "model.visual.merger.norm.weight": (v.width,),
            "model.visual.merger.norm.bias": (v.width,),
            "model.visual.merger.linear_fc1.weight": (
                v.merged_width,
                v.merged_width,
            ),
            "model.visual.merger.linear_fc1.bias": (v.merged_width,),
            "model.visual.merger.linear_fc2.weight": (
                v.out_width,
                v.merged_width,
            ),
            "model.visual.merger.linear_fc2.bias": (v.out_width,),
        }
    )
    return shapes


def expected_tensors(config):
    return {
        **expected_language_tensors(config),
        **expected_vision_tensors(config),
    }
