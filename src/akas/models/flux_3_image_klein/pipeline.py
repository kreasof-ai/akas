"""FLUX.3 Image Klein lazy text/denoiser/VAE request pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from akas.compilation.compile import produce
from akas.models._diffusion.runtime import (
    derived,
    euler_step,
    latent_noise,
    outputs,
    read_metadata,
    release_weights,
    run_once,
    save_derived,
    save_image,
    upload_weights,
    write_inputs,
    write_metadata,
)
from akas.models._diffusion.weights import GGUFWeights, SafetensorsWeights
from akas.models.flux_3_image_klein.denoiser import denoiser_graph
from akas.models.flux_3_image_klein.sampler import sigmas
from akas.models.flux_3_image_klein.text import TAPS, context_length, text_graph, token_ids
from akas.models.flux_3_image_klein.vae import vae_graph


@dataclass(frozen=True)
class ModelSpec:
    denoiser: Path
    text: Path
    vae: Path
    id: str = "flux-3-image-klein"


@dataclass(frozen=True)
class Request:
    prompt: str = "a lovely cat holding a sign that says 'hello'"
    seed: int = 42
    steps: int = 16


def _text_sources(spec, directory):
    return (GGUFWeights(spec.text), derived(directory))


def compile_model(spec, resolution, request, out, *, search=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text_weights = GGUFWeights(spec.text)
    ids = token_ids(text_weights, request.prompt)
    context_tokens = context_length(len(ids))
    graph, _ = text_graph(text_weights, ids)
    produce(
        graph,
        out / "text",
        provider="cuda",
        target="sm_89",
        search=search,
    )
    save_derived(out / "text", graph)
    denoiser_weights = GGUFWeights(spec.denoiser)
    denoiser, output = denoiser_graph(
        denoiser_weights, resolution, context_tokens, len(ids)
    )
    denoiser.replace_buffer(output.name, role="output")
    produce(
        denoiser,
        out / "denoiser",
        provider="cuda",
        target="sm_89",
        search=search,
    )
    save_derived(out / "denoiser", denoiser)
    vae = vae_graph(SafetensorsWeights(spec.vae), resolution)
    produce(
        vae,
        out / "vae",
        provider="cuda",
        target="sm_89",
        search=search,
    )
    save_derived(out / "vae", vae)
    write_metadata(
        out,
        id=spec.id,
        resolution=resolution,
        context=context_tokens,
        output=output.name,
        steps=request.steps,
        seed=request.seed,
    )


def _run_text(spec, directory, ids, device):
    sources = _text_sources(spec, directory)
    weights = upload_weights(device, sources, directory)
    try:
        return run_once(
            directory,
            device,
            weights,
            {
                "tokens": np.asarray(ids, dtype=np.int32),
                "flat_positions": np.arange(len(ids), dtype=np.int32),
                "lengths": np.asarray([len(ids)], dtype=np.int32),
            },
        )
    finally:
        release_weights(weights)


def _index(resolution, tokens):
    image = (resolution // 16) ** 2
    return np.concatenate(
        (np.zeros(image, dtype=np.int32), np.ones(tokens, dtype=np.int32))
    )


def generate(spec, bundle, request, *, device):
    from akas.execution.forward import Forward

    bundle = Path(bundle)
    metadata = read_metadata(bundle)
    resolution = metadata["resolution"]
    text_weights = GGUFWeights(spec.text)
    ids = token_ids(text_weights, request.prompt)
    encoded = _run_text(spec, bundle / "text", ids, device)
    context = np.concatenate(
        [
            _pad_tap(encoded[f"hidden.{tap}"], metadata["context"])
            for tap in TAPS
        ],
        axis=1,
    )
    weights = upload_weights(
        device, (GGUFWeights(spec.denoiser), derived(bundle / "denoiser")), bundle / "denoiser"
    )
    latent = latent_noise(
        (resolution // 16, resolution // 16, 128), request.seed
    )
    schedule = sigmas(request.steps)
    latent = latent * schedule[0]
    try:
        with Forward(
            bundle / "denoiser", device, weights, allocate_io=True
        ) as forward:
            for i in range(len(schedule) - 1):
                sigma, sigma_next = float(schedule[i]), float(schedule[i + 1])
                if sigma == sigma_next:
                    continue
                write_inputs(
                    forward,
                    {
                        "latent": latent,
                        "context": context,
                        "timestep": np.asarray([sigma], dtype=np.float32),
                        "zero_timestep": np.zeros(1, dtype=np.float32),
                        "mod_index": _index(resolution, metadata["context"]),
                    },
                )
                forward.run()
                velocity = outputs(forward)[metadata["output"]]
                denoised = latent - sigma * velocity
                latent = euler_step(latent, denoised, sigma, sigma_next)
    finally:
        release_weights(weights)
    vae_weights = upload_weights(
        device, (SafetensorsWeights(spec.vae), derived(bundle / "vae")), bundle / "vae"
    )
    try:
        return run_once(
            bundle / "vae", device, vae_weights, {"latent": latent}
        )["image"]
    finally:
        release_weights(vae_weights)


def _pad_tap(value, length):
    if value.shape[0] == length:
        return value
    out = np.zeros((length, value.shape[1]), dtype=value.dtype)
    out[: value.shape[0]] = value
    return out