"""Generic bundle execution helpers shared by image model families."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from akas.models.diffusion.weights import (
    ArrayWeights,
    GGUFWeights,
    upload_graph_weights,
    weight_names,
)


def save_derived(directory, graph):
    derived = {}
    for source in getattr(graph, "diffusion_sources", ()):
        if isinstance(source, (ArrayWeights, GGUFWeights)):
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
    return upload_graph_weights(device, sources, weight_names(forward_graph(directory)))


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
    from akas.models.diffusion.sampler import latent_noise as generate

    return generate(shape, seed)


def euler_step(x, denoised, sigma, sigma_next):
    from akas.models.diffusion.sampler import euler_step as step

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


def run_vae_parts(bundle, device, source, parts, values, *, output="image"):
    """Execute a partitioned VAE, releasing boundary tensors after last use."""
    arrays = dict(values)
    for part in parts:
        directory = Path(bundle) / part["path"]
        missing = [name for name in part["inputs"] if name not in arrays]
        if missing:
            raise KeyError(f"missing VAE boundary inputs: {missing}")
        weights = upload_weights(device, (source, derived(directory)), directory)
        try:
            result = run_once(
                directory,
                device,
                weights,
                {name: arrays[name] for name in part["inputs"]},
            )
        finally:
            release_weights(weights)
        arrays.update({name: result[name] for name in part["outputs"]})
        for name in part.get("release", ()):
            arrays.pop(name, None)
    return arrays[output]


def _tiling_plan_axis(dimension, tile_size, target_overlap=0.5):
    """Match stable-diffusion.cpp's non-circular VAE tile placement."""
    import math

    if tile_size >= dimension:
        return [(0, 0, 0)]
    extent = dimension - tile_size
    intervals = extent
    if tile_size > 1:
        target = extent / ((1.0 - target_overlap) * tile_size)
        min_intervals = 1 + (extent - 1) // (tile_size - 1)
        max_intervals = max(1, (2 * extent) // tile_size)
        lower = min(max(int(math.floor(target)), min_intervals), max_intervals)
        upper = min(max(int(math.ceil(target)), min_intervals), max_intervals)
        intervals = (
            upper
            if abs(1.0 / upper - 1.0 / target) < abs(1.0 / lower - 1.0 / target)
            else lower
        )
    count = intervals + 1
    positions = [(index * extent) // intervals for index in range(count)]
    plan = []
    for index, offset in enumerate(positions):
        previous = positions[index - 1] if index else -dimension
        next_offset = positions[index + 1] if index + 1 < count else dimension
        before = previous + tile_size - offset if index else 0
        after = offset + tile_size - next_offset if index + 1 < count else 0
        plan.append((offset, before, after))
    return plan


def _tile_axis_weights(size, before, after):
    positions = np.arange(size, dtype=np.float32)
    t = np.ones(size, dtype=np.float32)
    if before:
        mask = positions < before
        t[mask] = positions[mask] / before
    if after:
        mask = positions >= size - after
        t[mask] = (size - positions[mask]) / after
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def run_vae_tiled(bundle, device, source, parts, values, *, output="image"):
    """Decode a large VAE with stable-diffusion.cpp-compatible tiling."""
    from akas.execution.forward import Forward

    latent = np.asarray(values["latent"])
    height, width, _ = latent.shape
    tile_height = min(parts["tile_latent"], height)
    tile_width = min(parts["tile_latent"], width)
    scale = int(parts["scale"])
    directory = Path(bundle) / parts["path"]
    tiles_y = _tiling_plan_axis(height, tile_height, parts.get("overlap", 0.5))
    tiles_x = _tiling_plan_axis(width, tile_width, parts.get("overlap", 0.5))
    result = None
    weights = upload_weights(device, (source, derived(directory)), directory)
    try:
        with Forward(directory, device, weights, allocate_io=True) as forward:
            for y, before_y, after_y in tiles_y:
                for x, before_x, after_x in tiles_x:
                    tile = latent[
                        y : y + tile_height,
                        x : x + tile_width,
                    ]
                    write_inputs(forward, {"latent": tile})
                    forward.run()
                    raw = outputs(forward)["raw"]
                    if result is None:
                        result = np.zeros(
                            (
                                height * scale,
                                width * scale,
                                raw.shape[-1],
                            ),
                            dtype=np.float32,
                        )
                    wy = _tile_axis_weights(
                        tile_height * scale,
                        before_y * scale,
                        after_y * scale,
                    )
                    wx = _tile_axis_weights(
                        tile_width * scale,
                        before_x * scale,
                        after_x * scale,
                    )
                    result[
                        y * scale : (y + tile_height) * scale,
                        x * scale : (x + tile_width) * scale,
                    ] += raw * wy[:, None, None] * wx[None, :, None]
    finally:
        release_weights(weights)
    image = np.clip(result * 0.5 + 0.5, 0.0, 1.0)
    if output != "raw":
        return image
    return result


def api():
    from types import SimpleNamespace

    return SimpleNamespace(
        save_derived=save_derived,
        derived=derived,
        forward_graph=forward_graph,
        upload_weights=upload_weights,
        release_weights=release_weights,
        write_inputs=write_inputs,
        outputs=outputs,
        run_once=run_once,
        pad_context=pad_context,
        latent_noise=latent_noise,
        euler_step=euler_step,
        write_metadata=write_metadata,
        read_metadata=read_metadata,
        save_image=save_image,
        run_vae_parts=run_vae_parts,
        run_vae_tiled=run_vae_tiled,
    )
