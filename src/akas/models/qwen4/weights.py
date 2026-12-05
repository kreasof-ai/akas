"""Qwen4 checkpoint inventory, native FP8 storage and PLE packing."""

from __future__ import annotations

from collections import Counter
from functools import cached_property
from pathlib import Path

from akas.checkpoints.safetensors import inspect_tensors, read_tensor
from akas.checkpoints.metadata import json_document as _json
from akas.checkpoints.upload import DTYPES, upload_shards
from akas.models.qwen4.config import Qwen4Config


class Qwen4Checkpoint:
    """Validate the text checkpoint before allocating GPU weights."""

    storage = {
        "F8_E4M3": ("uint8", 1),
        "BF16": ("uint16", 2),
        "F32": ("float32", 4),
        "I64": ("int64", 8),
    }

    def __init__(self, directory, *, branch="text", tokenizer=True):
        if branch != "text":
            raise ValueError("Qwen4 currently supports the text branch only")
        self.directory = Path(directory).resolve()
        value = _json((self.directory / "config.json").read_bytes())
        self.config = Qwen4Config.from_json(value)
        self.branch = branch
        index = _json((self.directory / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]
        selected = self.config.expected_tensors()
        actual = {
            name
            for name in index
            if name.startswith("model.language_model.") or name == "lm_head.weight"
        }
        if actual != selected.keys():
            raise ValueError(
                "Qwen4 text tensor set mismatch: "
                f"missing={len(selected.keys() - actual)}, "
                f"unexpected={len(actual - selected.keys())}"
            )
        dtypes = {}
        for name in selected:
            if name.endswith(".weight_scale_inv"):
                dtypes[name] = "F32"
            elif name.endswith(".ngram_embedding.weight_scale"):
                dtypes[name] = "BF16"
            elif ".ngram_embedding.shard_" in name:
                dtypes[name] = "F8_E4M3"
            elif name.endswith(
                (
                    "layer_multipliers",
                    "ngram_heads_vocab_sizes",
                    "ngram_heads_offsets",
                )
            ):
                dtypes[name] = "I64"
            elif name.endswith(".weight") and name + "_scale_inv" in selected:
                dtypes[name] = "F8_E4M3"
            else:
                dtypes[name] = "BF16"
        self.tensors = inspect_tensors(self.directory, index, selected, dtypes)

    @cached_property
    def tokenizer(self):
        from akas.text.tokenizer import Tokenizer

        return Tokenizer.from_pretrained(self.directory)

    @property
    def weight_bytes(self):
        return sum(info.nbytes for info in self.tensors.values())

    def inventory(self):
        counts, sizes = Counter(), Counter()
        for info in self.tensors.values():
            counts[info.dtype] += 1
            sizes[info.dtype] += info.nbytes
        return dict(
            weight_bytes=self.weight_bytes,
            tensors=dict(counts),
            bytes_by_dtype=dict(sizes),
        )

    def read(self, name):
        return read_tensor(self.tensors[name])

    def storage_layouts(self, *, names=None, pack_experts=False):
        wanted = list(self.tensors) if names is None else list(names)
        if len(set(wanted)) != len(wanted) or any(
            name not in self.tensors for name in wanted
        ):
            raise ValueError("unknown or duplicate requested checkpoint tensor")
        layouts = {}
        for name in wanted:
            info = self.tensors[name]
            if pack_experts and ".mlp.experts." in name:
                prefix, suffix = name.split(".mlp.experts.", 1)
                expert, tail = suffix.split(".", 1)
                group = prefix + ".mlp.experts." + tail
                layouts[name] = (
                    group,
                    int(expert) * info.nbytes,
                    (self.config.experts, *info.shape),
                )
            elif name.startswith("model.language_model.layers.") and name.endswith(
                "_hyper_connection.input_mix_weight_down.weight"
            ):
                prefix = name[: -len("input_mix_weight_down.weight")]
                rows = (self.config.hc_lowrank + self.config.hc_count + 31) // 32 * 32
                layouts[name] = (
                    prefix + "input_mix_weight_down_block_inject.weight",
                    0,
                    (rows, info.shape[1]),
                )
            elif name.startswith("model.language_model.layers.") and name.endswith(
                "_hyper_connection.block_inject_weight.weight"
            ):
                prefix = name[: -len("block_inject_weight.weight")]
                rows = (self.config.hc_lowrank + self.config.hc_count + 31) // 32 * 32
                layouts[name] = (
                    prefix + "input_mix_weight_down_block_inject.weight",
                    self.config.hc_lowrank * info.shape[1] * 2,
                    (rows, info.shape[1]),
                )
            elif ".ngram_embedding.shard_" in name:
                prefix = name.split(".ngram_embedding.shard_", 1)[0]
                shard = int(name.rsplit("shard_", 1)[1].split(".", 1)[0])
                rows = self.config.ngram_rows // self.config.split_ngram_parts
                layouts[name] = (
                    prefix + ".ngram_embedding.weight",
                    shard * rows * info.shape[1],
                    (self.config.ngram_rows, info.shape[1]),
                )
            else:
                layouts[name] = (name, 0, info.shape)
        if pack_experts:
            counts = Counter(value[0] for value in layouts.values())
            for group, count in counts.items():
                if ".mlp.experts." in group and count != self.config.experts:
                    raise ValueError(
                        "packed loading requires every expert in each selected projection"
                    )
        return layouts

    def storage_specs(self, *, names=None, pack_experts=False, branch=None):
        if branch not in (None, "text"):
            raise ValueError("Qwen4 supports the text branch only")
        specs = {}
        for name, (group, _, shape) in self.storage_layouts(
            names=names, pack_experts=pack_experts
        ).items():
            dtype = (
                "bfloat16"
                if name.endswith(".weight_scale_inv")
                else "float32"
                if name.endswith(("linear_attn.A_log", "linear_attn.norm.weight"))
                else DTYPES[self.tensors[name].dtype]
            )
            specs[group] = (tuple(shape), dtype)
        return specs

    def program_upload_options(self, weights, *, model_options):
        return {"pack_experts": True}

    def upload(self, device, *, names=None, pack_experts=False, conversions=None):
        wanted = list(self.tensors) if names is None else list(names)
        layouts = self.storage_layouts(names=wanted, pack_experts=pack_experts)
        conversions = dict(conversions or {})
        for name in wanted:
            group = layouts[name][0]
            if name.endswith(".weight_scale_inv"):
                conversions[group] = "bfloat16"
            elif name.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
                conversions[group] = "float32"
        return upload_shards(
            device,
            self.tensors,
            wanted,
            layouts,
            conversions=conversions,
        )


Qwen4MoECheckpoint = Qwen4Checkpoint
