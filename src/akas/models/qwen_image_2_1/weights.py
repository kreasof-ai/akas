"""Checkpoint sources for Qwen-Image-2.1."""

from akas.models.diffusion import runtime_api, weights_api

_runtime = runtime_api()
_weights = weights_api()
GGUFWeights = _weights.GGUFWeights
SafetensorsWeights = _weights.SafetensorsWeights


def denoiser_weights(spec):
    return GGUFWeights(spec.denoiser, prefix="model.diffusion_model.")


def text_weights(spec):
    return GGUFWeights(spec.text)


def vae_weights(spec):
    return SafetensorsWeights(spec.vae)


def text_sources(spec, directory):
    return text_weights(spec), _runtime.derived(directory)


def denoiser_sources(spec, directory):
    return denoiser_weights(spec), _runtime.derived(directory)


def vae_sources(spec, directory):
    return vae_weights(spec), _runtime.derived(directory)
