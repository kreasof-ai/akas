"""Validated Nanbeige GGUF checkpoint and compact rotary tables."""

from collections import Counter
from functools import cached_property
from pathlib import Path

from akas.checkpoints.gguf import GGUF
from akas.models.nanbeige.config import NanbeigeConfig
from akas.text.tokenizer import Tokenizer

MAX_WEIGHT_BYTES = 80 * 1024 * 1024


def tensor_shapes(c):
    shapes = {
        "token_embd.weight": (c.vocab, c.width),
        "output_norm.weight": (c.width,),
    }
    if not c.tied:
        shapes["output.weight"] = (c.vocab, c.width)
    for i in range(c.physical_layers):
        p = f"blk.{i}."
        shapes.update(
            {
                p + n + ".weight": s
                for n, s in {
                    "attn_norm": (c.width,),
                    "attn_q": (c.heads * c.head_dim, c.width),
                    "attn_k": (c.kv_heads * c.head_dim, c.width),
                    "attn_v": (c.kv_heads * c.head_dim, c.width),
                    "attn_output": (c.width, c.heads * c.head_dim),
                    "ffn_norm": (c.width,),
                    "ffn_gate": (c.ff, c.width),
                    "ffn_up": (c.ff, c.width),
                    "ffn_down": (c.width, c.ff),
                }.items()
            }
        )
    return shapes


def packed_partitions(name, info, max_bytes):
    """Row partitions that keep every WebGPU binding below its size limit."""
    rows = info.shape[0]
    row_bytes = info.nbytes // rows
    if row_bytes * rows != info.nbytes or row_bytes > max_bytes:
        raise ValueError(f"Nanbeige tensor cannot be partitioned by rows: {name}")
    per = max(1, max_bytes // row_bytes)
    return tuple(
        (
            name if per >= rows else f"{name}.part{i}",
            start,
            min(per, rows - start),
        )
        for i, start in enumerate(range(0, rows, per))
    )


def fused_qkv_specs(gguf, config):
    """Combined Q/K/V rows for one projection per physical layer."""
    from types import SimpleNamespace

    for index in range(config.physical_layers):
        sources = tuple(
            f"blk.{index}.attn_{projection}.weight" for projection in ("q", "k", "v")
        )
        infos = tuple(gguf.tensors[name] for name in sources)
        if len({info.type for info in infos}) != 1:
            raise ValueError("Nanbeige Q/K/V fusion requires a shared encoding")
        rows = sum(info.shape[0] for info in infos)
        name = f"blk.{index}.attn_qkv.weight"
        yield (
            name,
            SimpleNamespace(
                shape=(rows, config.width),
                nbytes=sum(info.nbytes for info in infos),
                type=infos[0].type,
            ),
            sources,
        )


class PartitionedPackedWeights:
    """GGML weight buffers split into bounded row partitions."""

    def __init__(self, graph, gguf, *, provider, max_bytes=MAX_WEIGHT_BYTES):
        from math import prod

        from akas.quantization.weights.ggml.definition import weight_storage

        self.gguf = gguf
        self.parts = {}
        self.buffers = {}
        self.types = {name: info.type for name, info in gguf.tensors.items()}
        for name, info in gguf.tensors.items():
            parts = self.parts[name] = packed_partitions(name, info, max_bytes)
            for part_name, _start, rows in parts:
                count, dtype = weight_storage(
                    info.type,
                    rows * prod(info.shape[1:]),
                    packed_words=provider in ("webgpu", "hip"),
                )
                self.buffers[part_name] = graph.buffer(
                    part_name, (count,), dtype, role="weight"
                )
        for name, info, _sources in fused_qkv_specs(
            gguf, NanbeigeConfig.from_gguf(gguf)
        ):
            self.types[name] = info.type
            parts = self.parts[name] = packed_partitions(name, info, max_bytes)
            for part_name, _start, rows in parts:
                count, dtype = weight_storage(
                    info.type,
                    rows * prod(info.shape[1:]),
                    packed_words=provider in ("webgpu", "hip"),
                )
                self.buffers[part_name] = graph.buffer(
                    part_name, (count,), dtype, role="weight"
                )

    def __getitem__(self, name):
        parts = self.parts[name]
        if len(parts) != 1:
            raise ValueError(f"{name} needs a partition-aware binding")
        return self.buffers[parts[0][0]]

    def matrix(self, name):
        return [
            (self.buffers[part_name], start, rows)
            for part_name, start, rows in self.parts[name]
        ]

    def parameters(self, name):
        return {
            "ggml": True,
            "type": self.types[name],
        }


class NanbeigeCheckpoint:
    def __init__(self, path, *, tokenizer=True):
        self.path = Path(path)
        self.load_tokenizer = tokenizer
        self.gguf = GGUF(self.path)
        self.config = NanbeigeConfig.from_gguf(self.gguf)
        shapes = tensor_shapes(self.config)
        if shapes.keys() != self.gguf.tensors.keys():
            raise ValueError(
                "Nanbeige GGUF tensor inventory differs from architecture: "
                f"{sorted(shapes.keys() ^ self.gguf.tensors.keys())[:6]}"
            )
        for name, shape in shapes.items():
            info = self.gguf.tensors[name]
            if info.shape != shape:
                raise ValueError(f"invalid Nanbeige tensor shape: {name}")
            if len(shape) == 1 and info.type != 0:
                raise ValueError(f"Nanbeige norm tensors must be F32: {name}")

    @cached_property
    def tokenizer(self):
        if not self.load_tokenizer:
            return None
        if self.path.with_name("tokenizer.json").is_file():
            return Tokenizer.from_pretrained(self.path.parent)
        return Tokenizer.from_gguf(self.gguf.metadata)

    def graph_weights(self, graph, *, provider):
        provider = "webgpu" if provider == "hip" else provider
        if provider not in ("cuda", "webgpu"):
            raise ValueError("Nanbeige requires CUDA or WebGPU")
        return PartitionedPackedWeights(graph, self.gguf, provider=provider)

    def program_upload_options(self, weights, *, model_options):
        fine = {
            b.shape[0]
            for n, b in weights.items()
            if n == "rope.fine" and len(b.shape) == 2
        }
        coarse = {
            b.shape[0]
            for n, b in weights.items()
            if n == "rope.coarse" and len(b.shape) == 2
        }
        if len(fine) != 1 or len(coarse) != 1:
            raise ValueError("Nanbeige compact rotary tables disagree on geometry")
        return dict(rope_layout=dict(stride=fine.pop(), blocks=coarse.pop()))

    def upload(self, device, *, rope_layout=None):
        import numpy as np

        from akas.checkpoints.upload import UploadBatch
        from akas.quantization.host import pack_words

        result = {}
        try:
            with UploadBatch(device) as transfers:
                for name, info in self.gguf.tensors.items():
                    packed = self.gguf.packed(name)
                    row_bytes = info.nbytes // info.shape[0]
                    for part_name, start, rows in packed_partitions(
                        name, info, MAX_WEIGHT_BYTES
                    ):
                        raw = packed[start * row_bytes : (start + rows) * row_bytes]
                        if name.endswith(("attn_q.weight", "attn_k.weight")):
                            if start % 128 or rows % 128:
                                raise ValueError("Q/K permutation needs whole heads")
                            order = np.concatenate(
                                (np.arange(0, 128, 2), np.arange(1, 128, 2))
                            )
                            raw = raw.reshape(rows // 128, 128, row_bytes)[
                                :, order, :
                            ].reshape(-1)
                        if info.type in (0, 1):
                            raw = raw.view(np.float32 if info.type == 0 else np.float16)
                        elif device.info["provider"] in ("webgpu", "hip"):
                            raw = pack_words(raw)
                        result[part_name] = device.from_numpy(np.ascontiguousarray(raw))
                        transfers.add(raw.nbytes)
                    self.gguf.discard(name)
                for fused_name, fused_info, sources in fused_qkv_specs(
                    self.gguf, self.config
                ):
                    row_bytes = fused_info.nbytes // fused_info.shape[0]
                    chunks = []
                    for source in sources:
                        info = self.gguf.tensors[source]
                        packed = self.gguf.packed(source)
                        source_row_bytes = info.nbytes // info.shape[0]
                        for _part_name, start, rows in packed_partitions(
                            source, info, MAX_WEIGHT_BYTES
                        ):
                            raw = packed[
                                start * source_row_bytes : (start + rows)
                                * source_row_bytes
                            ]
                            if source.endswith(("attn_q.weight", "attn_k.weight")):
                                if start % 128 or rows % 128:
                                    raise ValueError(
                                        "Q/K permutation needs whole heads"
                                    )
                                order = np.concatenate(
                                    (np.arange(0, 128, 2), np.arange(1, 128, 2))
                                )
                                raw = raw.reshape(rows // 128, 128, source_row_bytes)[
                                    :, order, :
                                ].reshape(-1)
                            chunks.append(raw)
                    fused = np.concatenate(chunks)
                    for part_name, start, rows in packed_partitions(
                        fused_name, fused_info, MAX_WEIGHT_BYTES
                    ):
                        raw = fused[start * row_bytes : (start + rows) * row_bytes]
                        if fused_info.type in (0, 1):
                            raw = raw.view(
                                np.float32 if fused_info.type == 0 else np.float16
                            )
                        elif device.info["provider"] in ("webgpu", "hip"):
                            raw = pack_words(raw)
                        result[part_name] = device.from_numpy(np.ascontiguousarray(raw))
                        transfers.add(raw.nbytes)
            if rope_layout:
                stride, blocks = rope_layout["stride"], rope_layout["blocks"]
                if (
                    type(stride) is not int
                    or type(blocks) is not int
                    or stride < 1
                    or blocks < 1
                    or stride > self.config.max_context
                    or (blocks - 1) * stride >= self.config.max_context
                ):
                    raise ValueError("invalid Nanbeige rotary geometry")
                freq = self.config.theta ** (
                    -2
                    * np.arange(self.config.rotary // 2, dtype="float64")
                    / self.config.head_dim
                )
                tables = []
                for label, positions in (
                    ("fine", np.arange(stride, dtype="float64")),
                    ("coarse", np.arange(blocks, dtype="float64") * stride),
                ):
                    angle = positions[:, None] * freq[None, :]
                    table = np.concatenate((np.cos(angle), np.sin(angle)), axis=1)
                    table = table.astype("float32")
                    tables.append(table)
                    result[f"rope.{label}"] = device.from_numpy(table)
                combined = np.ascontiguousarray(np.concatenate(tables))
                result["rope.tables"] = device.from_numpy(combined)
                transfers.add(combined.nbytes)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise

    def inventory(self):
        return dict(
            format="gguf",
            tensors=len(self.gguf.tensors),
            encodings=dict(Counter(t.type for t in self.gguf.tensors.values())),
            execution_weights="packed",
        )
