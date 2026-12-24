"""Geometry and target-feature contract for a GGUF DFlash2 draft head."""

from dataclasses import dataclass
import math

from akas.checkpoints.gguf import GGUFError


@dataclass(frozen=True)
class DFlash2Config:
    width: int
    ff: int
    heads: int
    kv_heads: int
    depth: int
    vocab: int
    epsilon: float
    theta: float
    max_context: int
    block_size: int
    conv_kernel: int
    conv_group: int
    selector_rank: int
    selector_top_k: int
    mask_token: int
    target_layers: tuple[int, ...]

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def feature_width(self):
        return self.width * len(self.target_layers)

    @property
    def draft_tokens(self):
        return self.block_size - 1

    @property
    def variant(self):
        return "dflash2"

    @classmethod
    def from_gguf(cls, checkpoint, target):
        m, tensors = checkpoint.metadata, checkpoint.tensors
        if (
            m.get("general.architecture") != "dflash"
            or "selector_hidden.weight" not in tensors
            or "selector_predecessor.weight" not in tensors
            or "selector_successor.weight" not in tensors
        ):
            raise GGUFError("DFlash2 requires a selector-based DFlash GGUF sidecar")
        layers = m.get("dflash.target_layers")
        if (
            not isinstance(layers, list)
            or not layers
            or any(
                type(i) is not int or not 1 <= i <= len(target.layers) for i in layers
            )
            or len(set(layers)) != len(layers)
        ):
            raise GGUFError(
                "DFlash2 target layers must be distinct hidden-state indices"
            )
        try:
            config = cls(
                m["dflash.embedding_length"],
                m["dflash.feed_forward_length"],
                m["dflash.attention.head_count"],
                m["dflash.attention.head_count_kv"],
                m["dflash.block_count"],
                target.vocab,
                m["dflash.attention.layer_norm_rms_epsilon"],
                m["dflash.rope.freq_base"],
                min(m["dflash.context_length"], target.max_context),
                m["dflash.block_size"],
                m["dflash.conv_kernel_size"],
                m["dflash.conv_group_size"],
                m["dflash.selector_rank"],
                m["dflash.selector_top_k"],
                m["tokenizer.ggml.mask_token_id"],
                tuple(i - 1 for i in layers),
            )
        except KeyError as error:
            raise GGUFError(
                "DFlash2 sidecar is missing required configuration"
            ) from error
        if (
            any(
                type(v) is not int or v <= 0
                for v in (
                    config.width,
                    config.ff,
                    config.heads,
                    config.kv_heads,
                    config.depth,
                    config.vocab,
                    config.max_context,
                    config.block_size,
                    config.conv_kernel,
                    config.conv_group,
                    config.selector_rank,
                    config.selector_top_k,
                )
            )
            or config.width != target.width
            or config.width % config.heads
            or config.heads % config.kv_heads
            or config.head_dim != 128
            or config.ff % 32
            or config.block_size < 2
            or config.block_size > 16
            or config.conv_kernel < 1
            or config.width % config.conv_group
            or config.selector_top_k > config.width
            or type(config.mask_token) is not int
            or not 0 <= config.mask_token < config.vocab
            or not all(
                math.isfinite(v) and v > 0 for v in (config.epsilon, config.theta)
            )
        ):
            raise GGUFError("Unsupported DFlash2 draft or incompatible target geometry")
        tokens = m.get("tokenizer.ggml.tokens")
        if tokens is not None and len(tokens) != config.vocab:
            raise GGUFError("DFlash2 and target vocabularies differ")
        return config
