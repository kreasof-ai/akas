"""Architecture dimensions and checkpoint constraints for Qwen4 MoE text."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Qwen4Config:
    layers: tuple[str, ...]
    context_limit: int
    epsilon: float
    rope_theta: float
    width: int = 2048
    vocab: int = 248320
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    key_heads: int = 16
    value_heads: int = 32
    key_dim: int = 128
    value_dim: int = 128
    conv_width: int = 4
    experts: int = 256
    top_k: int = 8
    expert_width: int = 512
    shared_width: int = 512
    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_base: int = 10_000_000
    ngram_divisor: int = 512
    split_ngram_parts: int = 128
    indexer_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_dim: int = 128
    indexer_budget: int = 2048
    indexer_ratio: int = 4
    output_gate_type: str = "sigmoid"
    eos_token_id: int = 248044

    @property
    def qkv_width(self):
        return 2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim

    @property
    def value_width(self):
        return self.value_heads * self.value_dim

    @property
    def hc_width(self):
        return self.hc_count * self.width

    @property
    def ngram_heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ngram_rows(self):
        total = sum(self.head_vocab_sizes)
        return math.ceil(total / self.ngram_divisor) * self.ngram_divisor

    @property
    def head_vocab_sizes(self):
        def prime_after(start, count):
            def is_prime(value):
                if value < 2:
                    return False
                if value % 2 == 0:
                    return value == 2
                for divisor in range(3, math.isqrt(value) + 1, 2):
                    if value % divisor == 0:
                        return False
                return True

            prime = start
            for _ in range(count):
                prime += 1
                while not is_prime(prime):
                    prime += 1
            return prime

        return tuple(
            prime_after(self.ngram_vocab_base - 1, index + 1)
            for index in range(self.ngram_heads)
        )

    @property
    def head_offsets(self):
        result, total = [], 0
        for size in self.head_vocab_sizes:
            result.append(total)
            total += size
        return tuple(result)

    @classmethod
    def from_json(cls, value):
        return parse_config(value)

    def state_bytes(self, *, slots, context, block=128):
        from akas.memory.estimates import state_bytes

        return state_bytes(self, slots=slots, context=context, block=block)

    def expected_tensors(self):
        return expected_tensors(self)


def parse_config(value):
    text = value["text_config"]
    required = dict(
        model_type="qwen4_moe_text",
        hidden_size=2048,
        vocab_size=248320,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hidden_act="silu",
        attention_bias=False,
        hc_count=4,
        hc_lowrank=256,
        ple_embed_dim=2048,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=10_000_000,
        make_ngram_vocab_size_divisible_by=512,
        split_ngram_parts=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
    )
    for name, expected in required.items():
        if text.get(name) != expected:
            raise ValueError(f"unsupported Qwen4 configuration: {name}")
    layers = tuple(text["layer_types"])
    if layers != (("linear_attention",) * 3 + ("full_attention",)) * 10:
        raise ValueError("unsupported Qwen4 layer order")
    quant = value["quantization_config"]
    if (
        quant.get("quant_method") != "fp8"
        or quant.get("activation_scheme") != "dynamic"
        or quant.get("weight_block_size") != [128, 128]
    ):
        raise ValueError("Qwen4 requires dynamic block-128 native FP8 experts")
    rope = text["rope_parameters"]
    if (
        rope.get("rope_type") != "default"
        or rope.get("partial_rotary_factor") != 0.25
        or rope.get("mrope_section") != [11, 11, 10]
        or not rope.get("mrope_interleaved")
    ):
        raise ValueError("unsupported Qwen4 rotary contract")
    epsilon, theta = float(text["rms_norm_eps"]), float(rope["rope_theta"])
    limit = text["max_position_embeddings"]
    if (
        not math.isfinite(epsilon)
        or epsilon <= 0
        or not math.isfinite(theta)
        or theta <= 0
        or type(limit) is not int
        or limit < 48000
    ):
        raise ValueError("invalid Qwen4 numeric configuration")
    ple_layers = tuple(text.get("ple_layer_ids", ()))
    if ple_layers != (2,):
        raise ValueError("unsupported Qwen4 PLE layer placement")
    return Qwen4Config(
        layers,
        limit,
        epsilon,
        theta,
        ple_layer_ids=ple_layers,
        eos_token_id=text.get("eos_token_id", 248044),
    )


def expected_tensors(config):
    shapes = {
        "model.language_model.embed_tokens.weight": (config.vocab, config.width),
        "lm_head.weight": (config.vocab, config.width),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": (
            config.hc_width,
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (
            config.hc_lowrank,
            config.hc_width,
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": (
            config.hc_width,
            config.hc_lowrank,
        ),
    }

    def vector(name, shape):
        shapes[name] = shape

    def fp8(name, rows, columns):
        shapes[name + ".weight"] = (rows, columns)
        shapes[name + ".weight_scale_inv"] = (
            (rows + 127) // 128,
            (columns + 127) // 128,
        )

    for layer, kind in enumerate(config.layers):
        root = f"model.language_model.layers.{layer}."
        for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
            prefix = root + branch + "."
            vector(prefix + "hc_norm.weight", (config.hc_width,))
            vector(
                prefix + "input_mix_weight_down.weight",
                (config.hc_lowrank, config.hc_width),
            )
            vector(
                prefix + "input_mix_weight_up.weight",
                (config.hc_width, config.hc_lowrank),
            )
            vector(
                prefix + "block_inject_weight.weight",
                (config.hc_count, config.hc_width),
            )
        if kind == "linear_attention":
            prefix = root + "linear_attn."
            vector(prefix + "A_log", (config.value_heads,))
            vector(prefix + "dt_bias", (config.value_heads,))
            vector(
                prefix + "conv1d.weight",
                (config.qkv_width, 1, config.conv_width),
            )
            vector(prefix + "norm.weight", (config.value_dim,))
            for name in ("a", "b"):
                vector(
                    prefix + "in_proj_" + name + ".weight",
                    (config.value_heads, config.width),
                )
            for name, rows, columns in (
                ("in_proj_qkv", config.qkv_width, config.width),
                ("in_proj_z", config.value_width, config.width),
                ("out_proj", config.width, config.value_width),
            ):
                vector(prefix + name + ".weight", (rows, columns))
        else:
            prefix = root + "self_attn."
            for name, rows, columns in (
                ("q_proj", 2 * config.heads * config.head_dim, config.width),
                ("k_proj", config.kv_heads * config.head_dim, config.width),
                ("v_proj", config.kv_heads * config.head_dim, config.width),
                ("o_proj", config.width, config.heads * config.head_dim),
                (
                    "indexer.index_qk_proj",
                    (config.indexer_heads + config.indexer_kv_heads)
                    * config.indexer_dim,
                    config.width,
                ),
            ):
                vector(prefix + name + ".weight", (rows, columns))
            for name in ("q_norm", "k_norm"):
                vector(prefix + name + ".weight", (config.head_dim,))
            for name in ("q_layernorm", "k_layernorm"):
                vector(prefix + "indexer." + name + ".weight", (config.indexer_dim,))
        prefix = root + "mlp."
        vector(prefix + "gate.weight", (config.experts, config.width))
        vector(prefix + "shared_expert_gate.weight", (1, config.width))
        for name, rows, columns in (
            ("gate_proj", config.shared_width, config.width),
            ("up_proj", config.shared_width, config.width),
            ("down_proj", config.width, config.shared_width),
        ):
            vector(prefix + "shared_expert." + name + ".weight", (rows, columns))
        for expert in range(config.experts):
            for name, rows, columns in (
                ("gate_proj", config.expert_width, config.width),
                ("up_proj", config.expert_width, config.width),
                ("down_proj", config.width, config.expert_width),
            ):
                fp8(prefix + f"experts.{expert}." + name, rows, columns)
        if layer + 1 in config.ple_layer_ids:
            prefix = root + "ple."
            vector(
                prefix + "conv1d.weight", (config.hc_width, 1, config.ple_conv_kernel)
            )
            vector(prefix + "key_proj.weight", (config.hc_width, config.ple_embed_dim))
            vector(prefix + "value_proj.weight", (config.width, config.ple_embed_dim))
            for name in ("norm_conv", "norm_key", "norm_query"):
                vector(prefix + name + ".weight", (config.hc_width,))
            shard_rows = config.ngram_rows // config.split_ngram_parts
            for shard in range(config.split_ngram_parts):
                vector(
                    prefix + f"ple_embedding.ngram_embedding.shard_{shard}.weight",
                    (shard_rows, config.indexer_dim),
                )
            vector(prefix + "ple_embedding.ngram_embedding.weight_scale", (1,))
            vector(prefix + "ple_embedding.layer_multipliers", (config.ngram_size,))
            vector(
                prefix + "ple_embedding.ngram_heads_vocab_sizes",
                (config.ngram_heads,),
            )
            vector(
                prefix + "ple_embedding.ngram_heads_offsets",
                (config.ngram_heads,),
            )
    return shapes


# Compatibility for registry and callers that use the family name.
Qwen4MoEConfig = Qwen4Config
