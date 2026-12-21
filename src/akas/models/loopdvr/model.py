"""Compile and execute a complete fixed-resolution LoopDVR forward graph."""

from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from akas.artifacts.read import read_forward_set
from akas.execution.forward import Forward
from akas.memory.transfer import write
from akas.models.loopdvr._graph import Builder
from akas.models.loopdvr._encoder import backbone, encoder
from akas.models.loopdvr._detection import detection
from akas.models.loopdvr._pose import pose
from akas.models.loopdvr.weights import LoopDVRCheckpoint


def compose(
    checkpoint,
    *,
    provider="webgpu",
    decoder_arithmetic="native",
    attention_algorithm="native",
    projection_mode="f32",
):
    provider = "webgpu" if provider == "hip" else provider
    if provider != "webgpu":
        raise ValueError(
            "LoopDVR currently uses the WebGPU FP32 projection and attention implementations"
        )
    if decoder_arithmetic not in (
        "native",
        "reference",
        "deformable_reference",
        "expectation_reference",
        "bins_reference",
        "deformable_bins_reference",
        "deformable_first_bins_reference",
        "deformable_second_bins_reference",
        "deformable_first_occurrence_bins_reference",
        "deformable_layer0_second_occurrence_bins_reference",
        "deformable_second_occurrence_bins_expectation_reference",
        "deformable_second_occurrence_expectation_reference",
        "deformable_first_occurrence_bins_expectation_reference",
        "deformable_first_occurrence_expectation_reference",
        "deformable_expectation_reference",
        "bins_expectation_reference",
        "group1_deformable_reference",
        "expectation_group1_deformable_reference",
    ):
        raise ValueError("unsupported LoopDVR decoder arithmetic")
    if attention_algorithm not in (
        "native",
        "matrix",
        "matrix_exact",
        "flash",
        "flash_exact",
    ):
        raise ValueError("unsupported LoopDVR attention algorithm")
    if projection_mode not in ("f32", "f32-fused", "w16a16"):
        raise ValueError("unsupported LoopDVR projection mode")
    builder = Builder(
        checkpoint,
        decoder_arithmetic=decoder_arithmetic,
        attention_algorithm=attention_algorithm,
        projection_mode=projection_mode,
    )
    side = checkpoint.config.image_size
    images = builder.allocate((side, side, 3), "images", role="input")
    features = encoder(builder, backbone(builder, images))
    outputs = (
        pose(builder, features)
        if checkpoint.config.task == "pose"
        else detection(builder, features)
    )
    for name, value in outputs.items():
        if value.shape != checkpoint.config.output_shapes()[name]:
            raise ValueError(f"invalid LoopDVR output geometry: {name}")
        builder.output(value, name)
    return builder.graph


class LoopDVR:
    checkpoint_type = LoopDVRCheckpoint
    forward_index = ("vision.json", "akas.loopdvr-forward.v1")

    @classmethod
    def forward_phases(
        cls,
        checkpoint,
        *,
        provider="webgpu",
        decoder_arithmetic="native",
        attention_algorithm="native",
        projection_mode="f32",
    ):
        graph = compose(
            checkpoint,
            provider=provider,
            decoder_arithmetic=decoder_arithmetic,
            attention_algorithm=attention_algorithm,
            projection_mode=projection_mode,
        )
        metadata = {
            "model_id": checkpoint.config.model_id,
            "checkpoint_sha256": checkpoint.identity,
            "image_size": checkpoint.config.image_size,
            "precision": "mixed-w16a16-f32"
            if projection_mode == "w16a16"
            else "float32",
            "decoder_arithmetic": decoder_arithmetic,
            "attention_algorithm": attention_algorithm,
            "projection_mode": projection_mode,
        }
        return metadata, (("predict", 1, graph),)

    def __init__(self, checkpoint, directory, device):
        self.config = checkpoint.config
        self.device = device
        self._resources = ExitStack()
        name, schema = self.forward_index
        index = json.loads((Path(directory) / name).read_text(encoding="utf-8"))
        if (
            index.get("model_id") != self.config.model_id
            or index.get("checkpoint_sha256") != checkpoint.identity
        ):
            raise ValueError("LoopDVR bundle belongs to a different checkpoint")
        provider = device.info["provider"]
        phases = read_forward_set(directory, index, schema=schema, provider=provider)
        manifest = phases["predict"][1]
        # Regenerate the host-side folded constants, without bringing a compiler into runtime.
        graph = compose(
            checkpoint,
            provider=provider,
            decoder_arithmetic=index.get("decoder_arithmetic", "native"),
            attention_algorithm=index.get("attention_algorithm", "native"),
            projection_mode=index.get("projection_mode", "f32"),
        )
        names = [
            row["name"]
            for row in manifest["forward"]["buffers"]
            if row["role"] == "weight" and not row.get("alias_of")
        ]
        if any(
            graph.buffer_at(n).shape != tuple(row["shape"])
            for row in manifest["forward"]["buffers"]
            if row["role"] == "weight" and not row.get("alias_of")
            for n in (row["name"],)
        ):
            raise ValueError("LoopDVR compiled weight shape mismatch")
        try:
            weights = checkpoint.upload(device, names)
            for buffer in weights.values():
                self._resources.callback(buffer.release)
            self._forward = self._resources.enter_context(
                Forward(
                    directory,
                    device,
                    weights,
                    manifest=manifest,
                    graphs=True,
                    allocate_io=True,
                )
            )
        except BaseException:
            self.close()
            raise

    def predict(self, images):
        values = np.ascontiguousarray(images, dtype="float32")
        side = self.config.image_size
        if values.shape != (side, side, 3) or not np.isfinite(values).all():
            raise ValueError(f"requires finite normalized {side}x{side} RGB input")
        write(self.device, self._forward.buffers["images"], values)
        self._forward.run()
        return {
            name: self._forward.buffers[name].to_numpy()
            for name in self.config.output_shapes()
        }

    def close(self):
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
