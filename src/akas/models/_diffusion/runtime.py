"""Generic bundle execution helpers shared by image model families."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from akas.models._diffusion.weights import (
    ArrayWeights,
    upload_graph_weights,
    weight_names,
)


def save_derived(directory, graph):
    derived = {}
    for source in getattr(graph, "diffusion_sources", ()):
        if isinstance(source, ArrayWeights):
            derived.update(source._constants)
    if derived:
        np.savez(Path(directory) / "derived.npz", **derived)


def derived(directory):
    path = Path(directory) / "derived.npz"
    return ArrayWeights(dict(np.load(path))) if path.exists() else ArrayWeights()


def forward_graph(directory):
    from akas.artifacts.read import read_forward
    from akas.graph import Graph

    manifest = read_forward(Path(directory) / "forward.json")
    return Graph.from_metadata(manifest["forward"])


def upload_weights(device, sources, directory):
    return upload_graph_weights(
        device, sources, weight_names(forward_graph(directory))
    )


def release_weights(weights):
    for buffer in weights.values():
        buffer.release()


def write_inputs(forward, values, *, reset_state=False):
    from akas.memory.transfer import write_many

    updates = [
        (forward.buffers[name], np.asarray(value))
        for name, value in values.items()
        if name in forward.buffers
    ]
    if reset_state:
        for name, spec in forward.definition.buffers.items():
            if spec.role == "state":
                updates.append(
                    (
                        forward.buffers[name],
                        np.zeros(spec.shape, dtype=spec.dtype),
                    )
                )
    write_many(forward.device, updates)


def outputs(forward):
    return {
        name: forward.buffers[name].to_numpy()
        for name, spec in forward.definition.buffers.items()
        if spec.role == "output"
    }


def run_once(directory, device, weights, values):
    from akas.execution.forward import Forward

    with Forward(directory, device, weights, allocate_io=True) as forward:
        write_inputs(forward, values, reset_state=True)
        forward.run()
        return outputs(forward)


def pad_context(value, length):
    if value.shape[0] == length:
        return value
    padded = np.zeros((length, value.shape[1]), dtype=value.dtype)
    padded[: value.shape[0]] = value
    return padded


def latent_noise(shape, seed):
    from akas.models._diffusion.sampler import latent_noise as generate

    return generate(shape, seed)


def euler_step(x, denoised, sigma, sigma_next):
    from akas.models._diffusion.sampler import euler_step as step

    return step(x, denoised, sigma, sigma_next)


def write_metadata(directory, **values):
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / "model.json").write_text(json.dumps(values, indent=2))


def read_metadata(directory):
    return json.loads((Path(directory) / "model.json").read_text())


def save_image(path, image):
    from PIL import Image

    array = np.clip(image, 0.0, 1.0)
    array = (array * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(array).save(path)