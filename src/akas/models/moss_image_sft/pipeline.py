"""MOSS-Image-SFT lazy text/denoiser/VAE request pipeline."""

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
from akas.models.moss_image_sft.denoiser import denoiser_graph
from akas.models.moss_image_sft.sampler import sigmas
from akas.models.moss_image_sft.text import (
    context_length,
    moss_text_graph,
    text_catalog,
    token_ids,
)
from akas.models.moss_image_sft.vae import vae_graph

pad_context = _runtime.pad_context


@dataclass(frozen=True)
class ModelSpec:
    denoiser: Path
    text: Path
    vae: Path
    tokenizer: Path
    id: str = "moss-image-sft"


@dataclass(frozen=True)
class Request:
    prompt: str = "a lovely cat holding a sign that says 'hello'"
    negative: str = ""
    seed: int = 42
    steps: int = 50
    cfg: float = 3.0


class _Qwen35Source:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.tensors = {name: True for name in checkpoint.used}

    def upload(self, device, names):
        return self.checkpoint.upload(device, branch="text", names=names)


def _text_checkpoint(spec):
    from akas.models.qwen35.weights import Qwen35DenseCheckpoint

    return Qwen35DenseCheckpoint(spec.text)


def _text_sources(spec, directory):
    return (_Qwen35Source(_text_checkpoint(spec)), derived(directory))


def _compile_denoiser(weights, resolution, context, out, search, negative):
    from akas.compilation.compile import produce

    graph, output = denoiser_graph(weights, resolution, context, negative=negative)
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
    from akas.compilation.compile import produce

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = _text_checkpoint(spec)
    positive_ids = token_ids(spec.tokenizer, request.prompt)
    negative_ids = token_ids(spec.tokenizer, request.negative)
    positive_context = context_length(len(positive_ids))
    negative_context = context_length(len(negative_ids))
    for name, ids in (("text", positive_ids), ("text_negative", negative_ids)):
        graph = moss_text_graph(checkpoint, ids, len(checkpoint.config.layers))
        produce(
            graph,
            out / name,
            provider="cuda",
            target="sm_89",
            search=search,
            catalog=text_catalog(),
        )
        save_derived(out / name, graph)
    denoiser_weights = GGUFWeights(spec.denoiser)
    positive_output = _compile_denoiser(
        denoiser_weights,
        resolution,
        positive_context,
        out / "denoiser",
        search,
        False,
    )
    negative_output = _compile_denoiser(
        denoiser_weights,
        resolution,
        negative_context,
        out / "denoiser_negative",
        search,
        True,
    )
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
        positive_context=positive_context,
        negative_context=negative_context,
        vae_parts=vae_parts,
        vae_tile=vae_tile,
        positive_output=positive_output,
        negative_output=negative_output,
        steps=request.steps,
        cfg=request.cfg,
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
                "mapping": np.zeros(1, dtype=np.int32),
                "positions": np.zeros(1, dtype=np.int32),
                "lengths": np.asarray([len(ids)], dtype=np.int32),
                "flat_positions": np.arange(len(ids), dtype=np.int32),
                "active": np.ones(len(ids), dtype=np.int32),
            },
        )
    finally:
        release_weights(weights)


def _index(resolution, tokens):
    image = (resolution // 16) ** 2
    return np.zeros(image + tokens, dtype=np.int32)


def generate(spec, bundle, request, *, device):
    from akas.execution.forward import Forward

    bundle = Path(bundle)
    metadata = read_metadata(bundle)
    resolution = metadata["resolution"]
    positive_ids = token_ids(spec.tokenizer, request.prompt)
    negative_ids = token_ids(spec.tokenizer, request.negative)
    positive = _run_text(spec, bundle / "text", positive_ids, device)
    negative = _run_text(spec, bundle / "text_negative", negative_ids, device)
    text_layers = len(_text_checkpoint(spec).config.layers)
    context = pad_context(
        positive[f"hidden.{text_layers}"], metadata["positive_context"]
    )
    negative_context = pad_context(
        negative[f"hidden.{text_layers}"], metadata["negative_context"]
    )
    weights = upload_weights(
        device,
        (GGUFWeights(spec.denoiser), derived(bundle / "denoiser")),
        bundle / "denoiser",
    )
    negative_weights = upload_weights(
        device,
        (GGUFWeights(spec.denoiser), derived(bundle / "denoiser_negative")),
        bundle / "denoiser_negative",
    )
    latent = latent_noise(
        (resolution // 16, resolution // 16, 128), request.seed
    ).reshape((-1, 128))
    schedule = sigmas(request.steps)
    latent = latent * schedule[0]
    try:
        with (
            Forward(
                bundle / "denoiser", device, weights, allocate_io=True
            ) as positive_forward,
            Forward(
                bundle / "denoiser_negative",
                device,
                negative_weights,
                allocate_io=True,
            ) as negative_forward,
        ):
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
                        "mod_index": _index(resolution, metadata["positive_context"]),
                    },
                )
                positive_forward.run()
                velocity = outputs(positive_forward)[metadata["positive_output"]]
                write_inputs(
                    negative_forward,
                    {
                        "latent": latent,
                        "context": negative_context,
                        "timestep": np.asarray([timestep], dtype=np.float32),
                        "mod_index": _index(resolution, metadata["negative_context"]),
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
        release_weights(negative_weights)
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
