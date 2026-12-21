"""WebGPU registrations. Shared SIMT kernels live in kernel.py."""

from . import kernel as _kernel
from .definition import IMPLEMENTATIONS as _CHOICES

_SHARED = {"routed_expert_sum": "simt_routed_expert_sum"}
_PROVIDER = {
    "expert_swiglu": "simt_expert_swiglu",
    "register_experts": "register_experts",
    "tiled_experts": "tiled_experts",
    "warp_experts": "warp_experts",
    "packed_float_experts": "packed_float_experts",
    "majorana_decode_experts": "majorana_decode_experts",
}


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
