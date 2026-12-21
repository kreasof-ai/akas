"""WebGPU registrations. Shared SIMT kernels live in kernel.py."""

from . import kernel as _kernel
from .definition import IMPLEMENTATIONS as _CHOICES

_SHARED = {
    "capped_expert_activation_f32": "capped_expert_activation_f32",
    "capped_expert_activation_split": "capped_expert_activation_split",
}
_PROVIDER = {}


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
