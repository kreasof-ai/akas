"""Contracts for fixed-size spectral and band-layout operations."""

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.spectral.validation import VALIDATIONS as VALIDATIONS


_OUTPUTS = {
    "stft": ("out",),
    "istft_matrix": ("out",),
    "istft_overlap": ("out",),
    "complex_correction": ("out",),
    "exclusive_attention": ("out",),
    "token_transpose": ("out",),
    "band_gather": ("out",),
    "band_scatter": ("out",),
    "spectrum_band": ("out",),
    "token_scatter": ("features",),
    "channel_slice": ("out",),
    "channel_affine": ("out",),
    "elementwise_binary": ("out",),
}
OUTPUT_ARGUMENTS = {
    "reference": {kind: OutputABI((-1,), names) for kind, names in _OUTPUTS.items()}
}
OUTPUT_ARGUMENTS["reference"]["band_scatter"] = OutputABI((-1,), ("spectrum",))
IMPLEMENTATIONS = tuple(
    Implementation(
        kind,
        "akas.ops.spectral.kernel",
        "reference",
        provider="webgpu",
        factory=kind,
        name=f"spectral.webgpu.{kind}",
        space=(("algorithm", ("direct",)),) if kind == "stft" else (),
        semantic_keys=("samples", "fft", "hop", "frames", "bins", "reflect")
        if kind == "stft"
        else None,
    )
    for kind in _OUTPUTS
) + (
    Implementation(
        "elementwise_binary",
        "akas.ops.spectral.kernel",
        "reference",
        provider="cuda",
        factory="elementwise_binary",
        name="spectral.cuda.elementwise_binary",
    ),
)


# HIP reuses the portable WebGPU implementation contracts. Registration keeps
# provider-specific routing and schedule identities while Tensor's shared SIMT
# lowering owns code generation.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {}


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        shared = SHARED_KERNELS.get(item.factory, item.factory)
        direct = HIP_DIRECT_KERNELS.get(item.factory)
        factory = f"_kernel_{shared}" if direct is None else direct
        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += _hip_implementations()
