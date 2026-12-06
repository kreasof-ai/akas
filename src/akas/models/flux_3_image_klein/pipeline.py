"""FLUX.3 Image Klein lazy text/denoiser/VAE request pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from akas.models.diffusion import partition_api, runtime_api, weights_api

_partition = partition_api()
_runtime = runtime_api()
_weights = weights_api()
compile_vae = _partition.compile_vae
derived = _runtime.derived
euler_step = _runtime.euler_step
latent_noise = _runtime.latent_noise
outputs = _runtime.outputs
read_metadata = _runtime.read_metadata
release_weights = _runtime.release_weights
run_once = _runtime.run_once
run_vae_parts = _runtime.run_vae_parts
run_vae_tiled = _runtime.run_vae_tiled
save_derived = _runtime.save_derived
upload_weights = _runtime.upload_weights
write_inputs = _runtime.write_inputs
write_metadata = _runtime.write_metadata
GGUFWeights = _weights.GGUFWeights
SafetensorsWeights = _weights.SafetensorsWeights
from akas.models.flux_3_image_klein.denoiser import denoiser_graph
from akas.models.flux_3_image_klein.sampler import sigmas
from akas.models.flux_3_image_klein.text import (
    TAPS,
    context_length,
    pad_ids,
    text_graph,
    token_ids,
)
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
    from akas.compilation.compile import produce

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text_weights = GGUFWeights(spec.text)
    real_ids = token_ids(text_weights, request.prompt)
    real_tokens = len(real_ids)
    ids = pad_ids(real_ids)
    context_tokens = context_length(real_tokens)
    graph, _ = text_graph(text_weights, ids, real_tokens=real_tokens)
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
        denoiser_weights, resolution, context_tokens, real_tokens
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
    tiled_vae = resolution >= 2048
    vae = vae_graph(
        SafetensorsWeights(spec.vae),
        1024 if tiled_vae else resolution,
        raw=tiled_vae,
    )
    vae_parts = compile_vae(vae, out, search=search, split=False)
    vae_tile = (
        {
            "path": "vae",
            "tile_latent": 1024 // 16,
            "scale": 16,
            "overlap": 0.5,
        }
        if tiled_vae
        else None
    )
    write_metadata(
        out,
        id=spec.id,
        resolution=resolution,
        context=context_tokens,
        vae_parts=vae_parts,
        vae_tile=vae_tile,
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
    ids = pad_ids(token_ids(text_weights, request.prompt))
    encoded = _run_text(spec, bundle / "text", ids, device)
    context = np.concatenate(
        [_pad_tap(encoded[f"hidden.{tap}"], metadata["context"]) for tap in TAPS],
        axis=1,
    )
    weights = upload_weights(
        device,
        (GGUFWeights(spec.denoiser), derived(bundle / "denoiser")),
        bundle / "denoiser",
    )
    latent = latent_noise(
        (resolution // 16, resolution // 16, 128), request.seed
    ).reshape((-1, 128))
    schedule = sigmas(request.steps)
    latent = latent * schedule[0]
    try:
        with Forward(bundle / "denoiser", device, weights, allocate_io=True) as forward:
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
                        "target_timestep": np.asarray([sigma_next], dtype=np.float32),
                        "mod_index": _index(resolution, metadata["context"]),
                    },
                )
                forward.run()
                velocity = outputs(forward)[metadata["output"]]
                denoised = latent - sigma * velocity
                latent = euler_step(latent, denoised, sigma, sigma_next)
    finally:
        release_weights(weights)
    if metadata.get("vae_tile"):
        return run_vae_tiled(
            bundle,
            device,
            SafetensorsWeights(spec.vae),
            metadata["vae_tile"],
            {"latent": latent.reshape((resolution // 16, resolution // 16, 128))},
        )
    if metadata.get("vae_parts"):
        return run_vae_parts(
            bundle,
            device,
            SafetensorsWeights(spec.vae),
            metadata["vae_parts"],
            {"latent": latent.reshape((resolution // 16, resolution // 16, 128))},
        )
    vae_weights = upload_weights(
        device, (SafetensorsWeights(spec.vae), derived(bundle / "vae")), bundle / "vae"
    )
    try:
        return run_once(
            bundle / "vae",
            device,
            vae_weights,
            {"latent": latent.reshape((resolution // 16, resolution // 16, 128))},
        )["image"]
    finally:
        release_weights(vae_weights)


def _pad_tap(value, length):
    if value.shape[0] == length:
        return value
    out = np.zeros((length, value.shape[1]), dtype=value.dtype)
    out[: value.shape[0]] = value
    return out
