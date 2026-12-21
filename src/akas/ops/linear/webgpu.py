"""WebGPU registrations. Shared SIMT kernels live in kernel.py."""

from . import kernel as _kernel
from .definition import IMPLEMENTATIONS as _CHOICES

_SHARED = {
    "linear": "simt_linear",
    "_packed": "_packed",
    "_integer": "_integer",
    "_signed_q8_abi": "_signed_q8_abi",
    "gemv_packed": "gemv_packed",
    "vector_decode": "vector_decode",
    "archived_decode": "archived_decode",
    "vector_q8": "vector_q8",
    "signed_q8_vector": "signed_q8_vector",
    "signed_q8_matrix": "signed_q8_matrix",
    "q8": "q8",
    "outer_prefill": "outer_prefill",
    "blocked_prefill": "blocked_prefill",
    "branched_prefill": "branched_prefill",
    "padded_prefill": "padded_prefill",
    "half_prefill": "half_prefill",
    "half_input": "half_input",
    "native_half_pairs": "native_half_pairs",
    "native_half_matmul": "native_half_matmul",
    "integer_prefill": "integer_prefill",
    "ffn": "ffn",
    "ffn_q16": "ffn_q16",
    "kernel_linear": "kernel_linear",
    "linear_add": "linear_add",
    "linear_q16": "linear_q16",
    "linear_q8": "linear_q8",
    "floating_ffn": "floating_ffn",
    "floating_linear": "floating_linear",
    "_tiled_f32_algorithm": "_tiled_f32_algorithm",
    "tiled_f32": "tiled_f32",
    "tiled_f32_bias": "tiled_f32_bias",
    "_tiled_w16a16_algorithm": "_tiled_w16a16_algorithm",
    "tiled_w16a16": "tiled_w16a16",
    "tiled_w16a16_bias": "tiled_w16a16_bias",
    "_tiled_bias": "_tiled_bias",
    "tiled_bias_post_activation": "tiled_bias_post_activation",
}
_PROVIDER = {"quantized": "quantized", "projection": "simt_projection"}

HALF_TILE_LAYOUTS = _kernel.HALF_TILE_LAYOUTS
MINIMUM_MMA_GROUPS = _kernel.MINIMUM_MMA_GROUPS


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
