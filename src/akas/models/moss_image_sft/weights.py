"""Checkpoint sources for MOSS-Image-SFT."""

from ._runtime import api as runtime_api
from ._weights_common import api as weights_api
from akas.models.qwen35 import Qwen35DenseCheckpoint

_runtime = runtime_api()
_weights = weights_api()
GGUFWeights = _weights.GGUFWeights
SafetensorsWeights = _weights.SafetensorsWeights


class Qwen35TextSource:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.tensors = {name: True for name in checkpoint.used}

    def upload(self, device, names):
        return self.checkpoint.upload(device, branch="text", names=names)


def text_checkpoint(spec):
    return Qwen35DenseCheckpoint(spec.text)


def denoiser_weights(spec):
    return GGUFWeights(spec.denoiser)


def vae_weights(spec):
    return SafetensorsWeights(spec.vae)


def text_sources(spec, directory):
    return Qwen35TextSource(text_checkpoint(spec)), _runtime.derived(directory)


def denoiser_sources(spec, directory):
    return denoiser_weights(spec), _runtime.derived(directory)


def vae_sources(spec, directory):
    return vae_weights(spec), _runtime.derived(directory)
