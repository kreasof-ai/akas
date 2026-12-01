"""Read the official release and fold inference-only convolution parameters."""

from pathlib import Path
from hashlib import file_digest

import numpy as np

from akas.models.loopdvr.config import LoopDVRConfig


class LoopDVRCheckpoint:
    def __init__(self, path):
        # PTH is only a source format; the runtime stores plain FP32 tensors.
        import torch

        self.path = Path(path).resolve()
        archive = torch.load(self.path, map_location="cpu", weights_only=True)
        self.config = LoopDVRConfig.from_id(archive["model_id"])
        if archive["model_id"] != self.config.model_id:
            raise ValueError("LoopDVR release model_id is not canonical")
        self._state = {
            k: v.detach().cpu().float().numpy()
            for k, v in archive["state_dict"].items()
        }
        self._weights = {}
        with self.path.open("rb") as source:
            self.identity = file_digest(source, "sha256").hexdigest()

    def array(self, name, shape):
        if name not in self._state:
            raise ValueError(f"missing LoopDVR parameter {name}")
        value = self._state[name]
        if value.shape != tuple(shape):
            raise ValueError(f"{name}: expected {shape}, got {value.shape}")
        return value

    def parameter(self, graph, name, shape):
        return self.constant(graph, name, self.array(name, shape))

    def constant(self, graph, name, value, *, dtype="float32"):
        value = np.ascontiguousarray(value, dtype=dtype)
        if name in self._weights:
            if self._weights[name] is not value and not np.array_equal(
                self._weights[name], value, equal_nan=True
            ):
                raise ValueError(f"conflicting LoopDVR parameter {name}")
        else:
            self._weights[name] = value
        if name in graph.buffers:
            return graph.buffer_at(name)
        return graph.buffer(name, value.shape, dtype, role="weight")

    def half_weight(self, graph, name):
        """Retain a distinct checkpoint-bound FP16 weight representation."""
        return self.constant(graph, name + ".w16", self._weights[name], dtype="float16")

    def _conv(self, prefix, shape, normalized):
        raw = self.array(
            prefix + ".conv.weight" if normalized else prefix + ".weight", shape
        )
        if not normalized:
            return raw, self.array(prefix + ".bias", (shape[0],))
        width = shape[0]
        g = self.array(prefix + ".norm.weight", (width,))
        b = self.array(prefix + ".norm.bias", (width,))
        mean = self.array(prefix + ".norm.running_mean", (width,))
        variance = self.array(prefix + ".norm.running_var", (width,))
        scale = g / np.sqrt(variance + 1e-5)
        return raw * scale[:, None, None, None], b - mean * scale

    def convolution(
        self,
        graph,
        prefix,
        shape,
        *,
        normalized=False,
        depthwise=False,
        reparameterize=False,
    ):
        if reparameterize:
            w, b = self._conv(prefix + ".conv1", shape, True)
            w1, b1 = self._conv(prefix + ".conv2", (shape[0], shape[1], 1, 1), True)
            w = w.copy()
            w[:, :, 1:2, 1:2] += w1
            b = b + b1
        else:
            w, b = self._conv(prefix, shape, normalized)
        # Dense image_patches orders taps (channel, axis 1, axis 0). PyTorch
        # OIHW filters use (channel, axis 0, axis 1). The direct depthwise op
        # uses conventional height/width order and must not transpose taps.
        w = (
            w.reshape(shape[0], 3, 3)
            if depthwise
            else w.transpose(0, 1, 3, 2).reshape(shape[0], -1)
        )
        return self.constant(graph, prefix + ".inference.weight", w), self.constant(
            graph, prefix + ".inference.bias", b
        )

    def mha(self, graph, prefix, width, part):
        weight = self.array(prefix + ".in_proj_weight", (3 * width, width))
        bias = self.array(prefix + ".in_proj_bias", (3 * width,))
        start, end = (0, 2 * width) if part == "qk" else (2 * width, 3 * width)
        return self.constant(
            graph, prefix + "." + part + ".weight", weight[start:end]
        ), self.constant(graph, prefix + "." + part + ".bias", bias[start:end])

    def rope(self, graph, side):
        """Prepare the fixed spatial rotation table, including the register row."""
        periods = self.array("looped_vit.rope_embed.periods", (16,))
        axis = 2 * (np.arange(side, dtype="float32") + 0.5) / side - 1
        y, x = np.meshgrid(axis, axis, indexing="ij")
        angles = 2 * np.pi * np.stack((y, x), axis=-1).reshape(-1, 2, 1) / periods
        angles = np.tile(angles.reshape(-1, 32), (1, 2))
        angles = np.concatenate((np.zeros((1, 64), dtype="float32"), angles), axis=0)
        return self.constant(graph, "derived.rope.sin", np.sin(angles)), self.constant(
            graph, "derived.rope.cos", np.cos(angles)
        )

    def encoder_position(self, graph, side, width):
        grid_w, grid_h = np.meshgrid(
            np.arange(side, dtype="float32"),
            np.arange(side, dtype="float32"),
            indexing="ij",
        )
        omega = 1 / (10000 ** (np.arange(width // 4, dtype="float32") / (width // 4)))
        w, h = grid_w.reshape(-1, 1) * omega, grid_h.reshape(-1, 1) * omega
        return self.constant(
            graph,
            "derived.encoder.position",
            np.concatenate((np.sin(w), np.cos(w), np.sin(h), np.cos(h)), axis=1),
        )

    def regression_bins(self, graph, *, reference_order=False):
        c = self.config
        up = self.array("decoder.up", (1,))[0]
        scale = abs(float(self.array("decoder.reg_scale", (1,))[0]))
        if scale != c.reg_scale:
            raise ValueError("unexpected LoopDVR regression scale")
        if reference_order:
            # PTH loading already uses PyTorch. These 33 immutable constants
            # retain the source's FP32 power sequence once at preparation.
            import torch

            half = torch.tensor([abs(float(up)) * scale], dtype=torch.float32)
            step = (half + 1) ** (2 / (c.reg_max - 2))
            left = [-(step**i) + 1 for i in range(c.reg_max // 2 - 1, 0, -1)]
            right = [step**i - 1 for i in range(1, c.reg_max // 2)]
            values = torch.cat(
                [-2 * half, *left, torch.zeros_like(half), *right, 2 * half]
            ).numpy()
            return self.constant(graph, "derived.decoder.bins", values)
        half = abs(float(up)) * scale
        step = (half + 1) ** (2 / (c.reg_max - 2))
        left = [1 - step**i for i in range(c.reg_max // 2 - 1, 0, -1)]
        right = [step**i - 1 for i in range(1, c.reg_max // 2)]
        return self.constant(
            graph,
            "derived.decoder.bins",
            np.asarray([-2 * half, *left, 0, *right, 2 * half], dtype="float32"),
        )

    def upload(self, device, names):
        from akas.checkpoints.upload import UploadBatch

        weights = {}
        try:
            with UploadBatch(device) as batch:
                for name in names:
                    value = self._weights[name]
                    weights[name] = device.from_numpy(value)
                    batch.add(value.nbytes)
        except BaseException:
            for buffer in weights.values():
                buffer.release()
            raise
        return weights
