"""WebGPU registrations. Shared SIMT kernels live in kernel.py."""

from . import kernel as _kernel
from .definition import IMPLEMENTATIONS as _CHOICES

_SHARED = {
    "implicit_half_conv2d": "implicit_half_conv2d",
    "image_patches_half": "image_patches_half",
    "single_channel_conv2d": "single_channel_conv2d",
    "residual_short_conv": "simt_residual_short_conv",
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
