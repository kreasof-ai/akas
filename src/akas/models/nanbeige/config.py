"""Nanbeige 4.3 looped dense text architecture."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NanbeigeConfig:
    width: int
    ff: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: tuple[str, ...]
    vocab: int
    epsilon: float
    max_context: int
    theta: float
    rotary: int
    loops: int = 1
    skip_loop_final_norm: bool = False
    tied: bool = False

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x <= 0
                for x in (
                    self.width,
                    self.ff,
                    self.heads,
                    self.kv_heads,
                    self.head_dim,
                    self.vocab,
                    self.max_context,
                    self.rotary,
                    self.loops,
                )
            )
            or self.heads % self.kv_heads
            or self.head_dim not in (64, 128, 256)
            or not self.layers
            or set(self.layers) - {"full_attention"}
            or len(self.layers) % self.loops
            or self.rotary > self.head_dim
            or self.rotary % 2
            or any(not math.isfinite(x) or x <= 0 for x in (self.theta, self.epsilon))
            or type(self.skip_loop_final_norm) is not bool
            or type(self.tied) is not bool
        ):
            raise ValueError("unsupported Nanbeige geometry")

    @property
    def physical_layers(self):
        return len(self.layers) // self.loops

    @classmethod
    def from_gguf(cls, gguf):
        m = gguf.metadata
        if m.get("general.architecture") != "nanbeige":
            raise ValueError("requires nanbeige GGUF architecture")
        get = lambda key: m["nanbeige." + key]
        count = get("block_count")
        loops = m.get("nanbeige.num_loops", 1)
        if (
            type(count) is not int
            or count < 1
            or type(loops) is not int
            or loops < 1
            or count * loops > 256
        ):
            raise ValueError("invalid Nanbeige layer or loop count")
        d = get("attention.key_length")
        if get("attention.value_length") != d or get("rope.dimension_count") != d:
            raise ValueError("Nanbeige requires full equal key/value/rotary heads")
        if m.get("nanbeige.rope.scaling.type", "default") not in (None, "default"):
            raise ValueError("Nanbeige requires default RoPE")
        return cls(
            get("embedding_length"),
            get("feed_forward_length"),
            get("attention.head_count"),
            get("attention.head_count_kv"),
            d,
            ("full_attention",) * (count * loops),
            gguf.tensors["token_embd.weight"].shape[0],
            get("attention.layer_norm_rms_epsilon"),
            get("context_length"),
            get("rope.freq_base"),
            get("rope.dimension_count"),
            loops,
            bool(m.get("nanbeige.skip_loop_final_norm", False)),
            "output.weight" not in gguf.tensors,
        )
