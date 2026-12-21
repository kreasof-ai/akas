"""Provider-specific target and graph-contract defaults.

HIP currently reuses AKAS's portable WebGPU graph contracts and tuned operation
families. Kernel selection remains bound to the HIP provider and an exact AMDGPU
architecture; only model composition sees the shared WebGPU contract.
"""


def graph_provider(provider):
    """Return the graph contract used to compose a provider's programs."""
    return "webgpu" if provider == "hip" else provider


def resolve_target(provider, target=None):
    """Resolve an explicit target or the provider's standard local target."""
    if target is not None:
        return target
    if provider == "cuda":
        return "sm_89"
    if provider == "webgpu":
        return "webgpu-portable-v1"
    if provider == "hip":
        try:
            from tensor.providers.hip.device import Device

            with Device() as device:
                return device.info["arch"]
        except Exception:
            # Offline GPU-free builds still need a concrete architecture.
            return "gfx1031"
    raise ValueError(f"unsupported provider {provider!r}")
