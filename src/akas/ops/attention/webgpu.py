"""WebGPU registrations. Shared SIMT kernels live in kernel.py."""

from . import kernel as _kernel
from .definition import IMPLEMENTATIONS as _CHOICES

_SHARED = {
    "qk_norm_rotary_cache": "qk_norm_rotary_cache",
    "full_attention": "full_attention",
    "full_attention_small_heads": "full_attention_small_heads",
    "full_attention_tiled": "full_attention_tiled",
    "full_attention_matrix": "full_attention_matrix",
    "full_attention_softmax": "full_attention_softmax",
    "full_attention_flash_partial": "full_attention_flash_partial",
    "full_attention_flash_merge": "full_attention_flash_merge",
    "window_prefill": "window_prefill",
    "relative_controls": "relative_controls",
    "relative_prefill_attention": "relative_prefill_attention",
    "relative_attention_partials": "simt_relative_attention_partials",
    "commit_relative_cache": "simt_commit_relative_cache",
    "window_merge": "simt_window_merge",
    "window_merge_subgroup": "window_merge_subgroup",
    "window_decode": "window_decode",
    "tiled_prefill": "tiled_prefill",
    "_attention": "_attention",
    "attention": "simt_attention",
    "qkv": "qkv",
    "_score_shuffle": "_score_shuffle",
    "scores": "scores",
    "attention_scores": "attention_scores",
    "qkv_mapped_webgpu": "qkv_mapped_webgpu",
    "blocked_partial": "blocked_partial",
    "channel_partial": "channel_partial",
    "packed_channel_partial": "packed_channel_partial",
    "two_pass_partial": "two_pass_partial",
    "buffered_partial": "buffered_partial",
    "stream_merge": "stream_merge",
    "cooperative_scores": "cooperative_scores",
    "cooperative_scores_wide": "cooperative_scores_wide",
    "group_reduce": "group_reduce",
    "cooperative_values": "cooperative_values",
    "cooperative_merge": "cooperative_merge",
    "projected_gate_merge": "projected_gate_merge",
    "window_prefill_g6": "window_prefill_g6",
    "tiled_prefill_fp8": "tiled_prefill_fp8",
}
_PROVIDER = {"mapped_webgpu": "mapped_webgpu"}


def __getattr__(name):
    target = _PROVIDER.get(name)
    if target is not None:

        def factory(spec, schedule):
            return getattr(_kernel, target)(spec, schedule, provider="webgpu")

        return factory
    target = _SHARED.get(name)
    if target is not None:
        return getattr(_kernel, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "webgpu")
