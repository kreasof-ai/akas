"""Qwen-Image-2.1 lazy text/denoiser/VAE request pipeline."""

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
    pad_context,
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
from akas.models.qwen_image_2_1.denoiser import denoiser_graph
from akas.models.qwen_image_2_1.sampler import sigmas
from akas.models.qwen_image_2_1.text import context_length, text_graph, tokenize
from akas.models.qwen_image_2_1.vae import vae_graph


@dataclass(frozen=True)
class ModelSpec:
    denoiser: Path
    text: Path
    vae: Path
    id: str = "qwen-image-2.1"


@dataclass(frozen=True)
class Request:
    prompt: str = "a lovely cat holding a sign that says 'hello'"
    negative: str = ""
    seed: int = 42
    steps: int = 20
    cfg: float = 6.0


def _denoiser_weights(spec):
    return GGUFWeights(spec.denoiser, prefix="model.diffusion_model.")


def _text_sources(spec, directory):
    return (GGUFWeights(spec.text), derived(directory))


def _compile_branch(weights, resolution, context, out, search):
    graph, output = denoiser_graph(weights, resolution, context)
    graph.replace_buffer(output.name, role="output")
    produce(
        graph,
        out,
        provider="cuda",
        target="sm_89",
        search=search,
    )
    save_derived(out, graph)
    return output.name


def compile_model(spec, resolution, request, out, *, search=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text_weights = GGUFWeights(spec.text)
    positive_ids, positive_prefix = tokenize(text_weights, request.prompt)
    negative_ids, negative_prefix = tokenize(text_weights, request.negative)
    positive_context = context_length(len(positive_ids), positive_prefix)
    negative_context = context_length(len(negative_ids), negative_prefix)
    for name, ids in (("text", positive_ids), ("text_negative", negative_ids)):
        graph, _ = text_graph(text_weights, ids)
        produce(
            graph,
            out / name,
            provider="cuda",
            target="sm_89",
            search=search,
        )
        save_derived(out / name, graph)
    denoiser_weights = _denoiser_weights(spec)
    positive_output = _compile_branch(
        denoiser_weights, resolution, positive_context, out / "denoiser", search
    )
    negative_output = _compile_branch(
        denoiser_weights,
        resolution,
        negative_context,
        out / "denoiser_negative",
        search,
    )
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
        positive_context=positive_context,
        negative_context=negative_context,
        positive_prefix=positive_prefix,
        negative_prefix=negative_prefix,
        positive_output=positive_output,
        negative_output=negative_output,
        steps=request.steps,
        cfg=request.cfg,
        seed=request.seed,
    )


def _run_text(spec, directory, ids, prefix, device):
    sources = _text_sources(spec, directory)
    weights = upload_weights(device, sources, directory)
    try:
        encoded = run_once(
            directory,
            device,
            weights,
            {
                "tokens": np.asarray(ids, dtype=np.int32),
                "flat_positions": np.arange(len(ids), dtype=np.int32),
                "lengths": np.asarray([len(ids)], dtype=np.int32),
            },
        )
        return {name: value[prefix:] for name, value in encoded.items()}
    finally:
        release_weights(weights)


def _index(resolution, tokens):
    image = (resolution // 16) ** 2
    return np.concatenate(
        (np.ones(tokens, dtype=np.int32), np.zeros(image, dtype=np.int32))
    )


def generate(spec, bundle, request, *, device):
    from akas.execution.forward import Forward

    bundle = Path(bundle)
    metadata = read_metadata(bundle)
    resolution = metadata["resolution"]
    text_weights = GGUFWeights(spec.text)
    positive_ids, positive_prefix = tokenize(text_weights, request.prompt)
    negative_ids, negative_prefix = tokenize(text_weights, request.negative)
    positive = _run_text(
        spec, bundle / "text", positive_ids, positive_prefix, device
    )
    negative = _run_text(
        spec, bundle / "text_negative", negative_ids, negative_prefix, device
    )
    context = pad_context(
        positive["hidden.36"], metadata["positive_context"]
    )
    negative_context = pad_context(
        negative["hidden.36"], metadata["negative_context"]
    )
    weights = upload_weights(
        device, (_denoiser_weights(spec), derived(bundle / "denoiser")), bundle / "denoiser"
    )
    latent = latent_noise(
        (resolution // 16, resolution // 16, 64), request.seed
    )
    schedule = sigmas(request.steps, (resolution // 16) ** 2)
    latent = latent * schedule[0]
    try:
        with Forward(
            bundle / "denoiser", device, weights, allocate_io=True
        ) as positive_forward, Forward(
            bundle / "denoiser_negative",
            device,
            weights,
            allocate_io=True,
        ) as negative_forward:
            for i in range(len(schedule) - 1):
                sigma, sigma_next = float(schedule[i]), float(schedule[i + 1])
                if sigma == sigma_next:
                    continue
                timestep = sigma * 1000.0
                write_inputs(
                    positive_forward,
                    {
                        "latent": latent,
                        "context": context,
                        "timestep": np.asarray([timestep], dtype=np.float32),
                        "zero_timestep": np.zeros(1, dtype=np.float32),
                        "mod_index": _index(
                            resolution, metadata["positive_context"]
                        ),
                    },
                )
                positive_forward.run()
                velocity = outputs(positive_forward)[
                    metadata["positive_output"]
                ]
                write_inputs(
                    negative_forward,
                    {
                        "latent": latent,
                        "context": negative_context,
                        "timestep": np.asarray([timestep], dtype=np.float32),
                        "zero_timestep": np.zeros(1, dtype=np.float32),
                        "mod_index": _index(
                            resolution, metadata["negative_context"]
                        ),
                    },
                )
                negative_forward.run()
                negative_velocity = outputs(negative_forward)[
                    metadata["negative_output"]
                ]
                velocity = negative_velocity + request.cfg * (
                    velocity - negative_velocity
                )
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