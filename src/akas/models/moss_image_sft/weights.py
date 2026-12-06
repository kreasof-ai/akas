"""Checkpoint sources for the image model."""

from __future__ import annotations

from akas.models.qwen35 import Qwen35DenseCheckpoint

from akas.checkpoints.gguf import GGUF
from akas.quantization.weights import Weight
from pathlib import Path
import numpy as np


def _gguf_raw(gguf, name):
    info = gguf.tensors[name]
    raw = gguf.packed(name)
    if info.type == 0:
        return raw.view("float32")
    if info.type == 1:
        return raw.view("float16")
    return raw


class GGUFWeights:
    """Validated GGUF tensor inventory with graph binding and lazy upload."""

    def __init__(self, path, *, prefix=""):
        self.path = Path(path).resolve()
        self.prefix = prefix
        self.gguf = GGUF(self.path)
        self.tensors = self.gguf.tensors
        self._constants = {}
        self._arrays = {}

    def source_name(self, name):
        return self.prefix + name

    def info(self, name):
        source = self.source_name(name)
        if source not in self.tensors:
            raise KeyError(f"missing diffusion tensor: {source}")
        return self.tensors[source]

    def array(self, name):
        return self.gguf.array(self.source_name(name), dtype=np.float32)

    def constant(self, graph, name, *, dtype="float32"):
        source = self.source_name(name)
        if name not in self._arrays:
            self._arrays[name] = self.gguf.array(source, dtype=np.float32)
        value = self._arrays[name]
        self._constants[name] = value
        if name in graph.buffers:
            return graph.buffer_at(name)
        return graph.buffer(name, value.shape, dtype, role="weight")

    def linear(self, graph, name):
        info = self.info(name)
        source = self.source_name(name)
        if len(info.shape) != 2:
            raise ValueError(f"linear tensor must be a matrix: {name}")
        if name in graph.buffers:
            buf = graph.buffer_at(name)
        else:
            if info.type in (0, 1):
                dtype = "float32" if info.type == 0 else "float16"
                shape = (info.shape[0] * info.shape[1],)
            elif info.type == 30:
                dtype, shape = "uint8", (info.nbytes,)
            else:
                dtype, shape = "uint8", (info.nbytes,)
            buf = graph.buffer(name, shape, dtype, role="weight")
        part = dict(
            rows=info.shape[0],
            format="ggml",
            options={"encoding": info.type},
            row_order=None,
            column_order=None,
        )
        return Weight(tuple(info.shape), (buf,), (part,))

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                if name in self._constants:
                    value = self._constants[name]
                    result[name] = device.from_numpy(np.ascontiguousarray(value))
                    continue
                info = self.tensors[self.source_name(name)]
                raw = np.ascontiguousarray(_gguf_raw(self.gguf, self.source_name(name)))
                result[name] = device.from_numpy(raw)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


class SafetensorsWeights:
    """FP32 view of an autoencoder's safetensors inventory."""

    def __init__(self, path):
        from akas.checkpoints.safetensors import (
            inspect_float_tensors,
            read_float_tensor,
            tensor_index,
        )

        self.path = Path(path).resolve()
        directory = self.path.parent
        index = tensor_index(directory)
        import json
        import struct

        with self.path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        self.shapes = {
            name: tuple(info["shape"])
            for name, info in header.items()
            if name != "__metadata__" and info.get("dtype") in ("F32", "F16", "BF16")
        }
        selected = {name: self.shapes[name] for name in index if name in self.shapes}
        self.tensors = inspect_float_tensors(directory, index, selected)
        self._read = read_float_tensor
        self._arrays = {}
        self._constants = {}

    def info(self, name):
        return type("Info", (), {"shape": self.shapes[name]})()

    def array(self, name):
        if name not in self._arrays:
            self._arrays[name] = self._read(self.tensors[name])
        return self._arrays[name]

    def constant(self, graph, name, *, dtype="float32"):
        if name not in graph.buffers:
            value = self.array(name)
            self._constants[name] = value
            return graph.buffer(name, value.shape, dtype, role="weight")
        return graph.buffer_at(name)

    def linear(self, graph, name):
        value = self.array(name)
        if value.ndim == 4 and value.shape[2:] == (1, 1):
            value = value[:, :, 0, 0]
        if value.ndim != 2:
            raise ValueError(f"linear tensor must be a matrix: {name}")
        shape = tuple(value.shape)
        if name not in graph.buffers:
            self._constants[name] = np.ascontiguousarray(value.reshape(-1))
            graph.buffer(name, (value.size,), "float32", role="weight")
        part = dict(
            rows=shape[0],
            format="ggml",
            options={"encoding": 0},
            row_order=None,
            column_order=None,
        )
        return Weight(shape, (graph.buffer_at(name),), (part,))

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                value = self._constants.get(name)
                if value is None:
                    value = self.array(name)
                    if value.ndim == 2:
                        value = value.reshape(-1)
                result[name] = device.from_numpy(np.ascontiguousarray(value))
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


def upload_graph_weights(device, sources, names):
    """Upload each graph weight from its owning source, releasing on failure."""
    owners = {}
    for source in sources:
        for name in getattr(source, "tensors", {}):
            owners[name] = source
        if getattr(source, "prefix", ""):
            for name in getattr(source, "tensors", {}):
                if name.startswith(source.prefix):
                    owners[name[len(source.prefix) :]] = source
        for name in getattr(source, "_constants", {}):
            owners[name] = source
    result = {}
    try:
        for source in sources:
            wanted = [name for name in names if owners.get(name) is source]
            if wanted:
                result.update(source.upload(device, wanted))
        missing = set(names) - result.keys()
        if missing:
            raise KeyError(f"no checkpoint source for weights: {sorted(missing)[:4]}")
        return result
    except BaseException:
        for buffer in result.values():
            buffer.release()
        raise


def weight_names(graph):
    return [
        row["name"]
        for row in graph.metadata()["buffers"]
        if row["role"] == "weight" and not row.get("alias_of")
    ]


class ArrayWeights:
    """Small derived FP32 constants owned by the model, not a checkpoint."""

    def __init__(self, arrays=None):
        self._constants = dict(arrays or {})
        self.tensors = {}

    def constant(self, graph, name, *, dtype="float32"):
        if name not in graph.buffers:
            value = self._constants[name]
            return graph.buffer(name, value.shape, dtype, role="weight")
        return graph.buffer_at(name)

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                result[name] = device.from_numpy(
                    np.ascontiguousarray(self._constants[name])
                )
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


def derived(directory):
    path = Path(directory) / "derived.npz"
    return ArrayWeights(dict(np.load(path))) if path.exists() else ArrayWeights()


def _gguf_raw(gguf, name):
    info = gguf.tensors[name]
    raw = gguf.packed(name)
    if info.type == 0:
        return raw.view("float32")
    if info.type == 1:
        return raw.view("float16")
    return raw


class GGUFWeights:
    """Validated GGUF tensor inventory with graph binding and lazy upload."""

    def __init__(self, path, *, prefix=""):
        self.path = Path(path).resolve()
        self.prefix = prefix
        self.gguf = GGUF(self.path)
        self.tensors = self.gguf.tensors
        self._constants = {}
        self._arrays = {}

    def source_name(self, name):
        return self.prefix + name

    def info(self, name):
        source = self.source_name(name)
        if source not in self.tensors:
            raise KeyError(f"missing diffusion tensor: {source}")
        return self.tensors[source]

    def array(self, name):
        return self.gguf.array(self.source_name(name), dtype=np.float32)

    def constant(self, graph, name, *, dtype="float32"):
        source = self.source_name(name)
        if name not in self._arrays:
            self._arrays[name] = self.gguf.array(source, dtype=np.float32)
        value = self._arrays[name]
        self._constants[name] = value
        if name in graph.buffers:
            return graph.buffer_at(name)
        return graph.buffer(name, value.shape, dtype, role="weight")

    def linear(self, graph, name):
        info = self.info(name)
        source = self.source_name(name)
        if len(info.shape) != 2:
            raise ValueError(f"linear tensor must be a matrix: {name}")
        if name in graph.buffers:
            buf = graph.buffer_at(name)
        else:
            if info.type in (0, 1):
                dtype = "float32" if info.type == 0 else "float16"
                shape = (info.shape[0] * info.shape[1],)
            elif info.type == 30:
                dtype, shape = "uint8", (info.nbytes,)
            else:
                dtype, shape = "uint8", (info.nbytes,)
            buf = graph.buffer(name, shape, dtype, role="weight")
        part = dict(
            rows=info.shape[0],
            format="ggml",
            options={"encoding": info.type},
            row_order=None,
            column_order=None,
        )
        return Weight(tuple(info.shape), (buf,), (part,))

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                if name in self._constants:
                    value = self._constants[name]
                    result[name] = device.from_numpy(np.ascontiguousarray(value))
                    continue
                info = self.tensors[self.source_name(name)]
                raw = np.ascontiguousarray(_gguf_raw(self.gguf, self.source_name(name)))
                result[name] = device.from_numpy(raw)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


class SafetensorsWeights:
    """FP32 view of an autoencoder's safetensors inventory."""

    def __init__(self, path):
        from akas.checkpoints.safetensors import (
            inspect_float_tensors,
            read_float_tensor,
            tensor_index,
        )

        self.path = Path(path).resolve()
        directory = self.path.parent
        index = tensor_index(directory)
        import json
        import struct

        with self.path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        self.shapes = {
            name: tuple(info["shape"])
            for name, info in header.items()
            if name != "__metadata__" and info.get("dtype") in ("F32", "F16", "BF16")
        }
        selected = {name: self.shapes[name] for name in index if name in self.shapes}
        self.tensors = inspect_float_tensors(directory, index, selected)
        self._read = read_float_tensor
        self._arrays = {}
        self._constants = {}

    def info(self, name):
        return type("Info", (), {"shape": self.shapes[name]})()

    def array(self, name):
        if name not in self._arrays:
            self._arrays[name] = self._read(self.tensors[name])
        return self._arrays[name]

    def constant(self, graph, name, *, dtype="float32"):
        if name not in graph.buffers:
            value = self.array(name)
            self._constants[name] = value
            return graph.buffer(name, value.shape, dtype, role="weight")
        return graph.buffer_at(name)

    def linear(self, graph, name):
        value = self.array(name)
        if value.ndim == 4 and value.shape[2:] == (1, 1):
            value = value[:, :, 0, 0]
        if value.ndim != 2:
            raise ValueError(f"linear tensor must be a matrix: {name}")
        shape = tuple(value.shape)
        if name not in graph.buffers:
            self._constants[name] = np.ascontiguousarray(value.reshape(-1))
            graph.buffer(name, (value.size,), "float32", role="weight")
        part = dict(
            rows=shape[0],
            format="ggml",
            options={"encoding": 0},
            row_order=None,
            column_order=None,
        )
        return Weight(shape, (graph.buffer_at(name),), (part,))

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                value = self._constants.get(name)
                if value is None:
                    value = self.array(name)
                    if value.ndim == 2:
                        value = value.reshape(-1)
                result[name] = device.from_numpy(np.ascontiguousarray(value))
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


def upload_graph_weights(device, sources, names):
    """Upload each graph weight from its owning source, releasing on failure."""
    owners = {}
    for source in sources:
        for name in getattr(source, "tensors", {}):
            owners[name] = source
        if getattr(source, "prefix", ""):
            for name in getattr(source, "tensors", {}):
                if name.startswith(source.prefix):
                    owners[name[len(source.prefix) :]] = source
        for name in getattr(source, "_constants", {}):
            owners[name] = source
    result = {}
    try:
        for source in sources:
            wanted = [name for name in names if owners.get(name) is source]
            if wanted:
                result.update(source.upload(device, wanted))
        missing = set(names) - result.keys()
        if missing:
            raise KeyError(f"no checkpoint source for weights: {sorted(missing)[:4]}")
        return result
    except BaseException:
        for buffer in result.values():
            buffer.release()
        raise


def weight_names(graph):
    return [
        row["name"]
        for row in graph.metadata()["buffers"]
        if row["role"] == "weight" and not row.get("alias_of")
    ]


class ArrayWeights:
    """Small derived FP32 constants owned by the model, not a checkpoint."""

    def __init__(self, arrays=None):
        self._constants = dict(arrays or {})
        self.tensors = {}

    def constant(self, graph, name, *, dtype="float32"):
        if name not in graph.buffers:
            value = self._constants[name]
            return graph.buffer(name, value.shape, dtype, role="weight")
        return graph.buffer_at(name)

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                result[name] = device.from_numpy(
                    np.ascontiguousarray(self._constants[name])
                )
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


def derived(directory):
    path = Path(directory) / "derived.npz"
    return ArrayWeights(dict(np.load(path))) if path.exists() else ArrayWeights()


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
    return Qwen35TextSource(text_checkpoint(spec)), derived(directory)


def denoiser_sources(spec, directory):
    return denoiser_weights(spec), derived(directory)


def vae_sources(spec, directory):
    return vae_weights(spec), derived(directory)
