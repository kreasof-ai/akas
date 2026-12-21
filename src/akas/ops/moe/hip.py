"""HIP specializations and shared bindings.

The HIP provider registers portable implementations from kernel.py. Provider-
specific specializations remain in this module.
"""

from . import kernel as _kernel
from .definition import (
    IMPLEMENTATIONS as _CHOICES,
    SHARED_KERNELS as _SHARED_KERNELS,
)


_HIP_BINDINGS = {
    "expert_swiglu": "simt_expert_swiglu",
    "register_experts": "register_experts",
    "tiled_experts": "tiled_experts",
    "warp_experts": "warp_experts",
    "packed_float_experts": "packed_float_experts",
    "majorana_decode_experts": "majorana_decode_experts",
}


def __getattr__(name):
    target = _HIP_BINDINGS.get(name)
    if target is not None:

        def factory(spec, schedule):
            return getattr(_kernel, target)(spec, schedule, provider="hip")

        return factory
    if name.startswith("_kernel_"):
        return getattr(_kernel, name.removeprefix("_kernel_"))
    if name in _SHARED_KERNELS:
        return getattr(_kernel, _SHARED_KERNELS[name])
    try:
        return getattr(_kernel, name)
    except AttributeError:
        pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
