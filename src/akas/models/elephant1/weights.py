"""Elephant-1 checkpoint inventory, native BF16 upload and vision constants."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np

from akas.checkpoints.metadata import json_document
from akas.checkpoints.safetensors import (
    inspect_tensors,
    read_float_tensor,
    read_tensor,
    tensor_index,
    upload_bits,
)
from akas.checkpoints.upload import DTYPES
from akas.models.elephant1.config import (
    expected_language_tensors,
    expected_vision_tensors,
    parse_config,
)
from akas.models.elephant1.interface import SLOT_LABELS, slot_token_ids
from akas.models.qwen35.weights import dense_groups


def _vision_float32(name):
    """Norm gains/biases and linear biases are consumed as FP32 constants."""
    return name.endswith(".bias") or name.endswith(
        (".norm1.weight", ".norm2.weight", ".merger.norm.weight")
    )


def quantized_language_tensors(config):
    """Qwen-style block-FP8 matrices; norms, gates, convolutions and head stay out."""
    names = set()
    for layer, kind in enumerate(config.layers):
        root = f"model.language_model.layers.{layer}."
        for name in ("gate_proj", "up_proj", "down_proj"):
            names.add(root + "mlp." + name + ".weight")
        if kind == "linear_attention":
            prefix = root + "linear_attn."
            for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
                names.add(prefix + name + ".weight")
        else:
            prefix = root + "self_attn."
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names.add(prefix + name + ".weight")
    return frozenset(names)


def fp8_language_groups(config):
    """Keep fused QKV GEMMs while preserving block-aligned scales."""
    groups = []
    for layer, kind in enumerate(config.layers):
        if kind != "full_attention":
            continue
        prefix = f"model.language_model.layers.{layer}.self_attn."
        groups.append(
            (
                prefix + "input.weight",
                tuple(prefix + name + "_proj.weight" for name in ("q", "k", "v")),
            )
        )
    return tuple(groups)


def _quantize_fp8(values):
    """Quantize one matrix to E4M3 with BF16-rounded 128x128 block scales."""
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.quantization.host import encode_storage

    values = np.ascontiguousarray(values, dtype=np.float32)
    rows, columns = values.shape
    if rows % 128 or columns % 128:
        raise ValueError("Elephant-1 FP8 matrices require complete 128x128 blocks")
    row_blocks, column_blocks = rows // 128, columns // 128
    blocks = values.reshape(row_blocks, 128, column_blocks, 128).transpose(0, 2, 1, 3)
    peak = np.abs(blocks).max(axis=(2, 3))
    scales = decode_bfloat16(
        encode_bfloat16(np.maximum(peak / np.float32(448.0), np.float32(0.0)))
    )
    scales = np.where(scales > 0, scales, np.float32(1.0)).astype(np.float32)
    bits = encode_storage(blocks / scales[:, :, None, None])
    bits = bits.transpose(0, 2, 1, 3).reshape(rows, columns)
    return np.ascontiguousarray(bits), np.ascontiguousarray(scales)


class Elephant1Checkpoint:
    """Read the single-file Elephant-1 checkpoint, including its vision tower."""

    storage = {"BF16": ("uint16", 2), "F32": ("float32", 4)}
    config_reader = staticmethod(parse_config)
    tensor_prefix = ""
    direct_head = False

    def __init__(self, directory, *, tokenizer=True):
        self.directory = Path(directory).resolve()
        value = json_document((self.directory / "config.json").read_bytes())
        self.config = self.config_reader(value)
        index = tensor_index(self.directory)
        language = expected_language_tensors(self.config)
        if self.direct_head:
            language["lm_head.weight"] = (self.config.classes, self.config.width)
        vision = expected_vision_tensors(self.config)
        expected = {**language, **vision}
        selected = {
            name.removeprefix(self.tensor_prefix)
            for name in index
            if name.startswith(self.tensor_prefix + "model.language_model.")
            or name.startswith(self.tensor_prefix + "model.visual.")
            or name == self.tensor_prefix + "lm_head.weight"
        }
        if selected != expected.keys():
            missing = sorted(expected.keys() - selected)
            extra = sorted(selected - expected.keys())
            raise ValueError(
                f"Elephant-1 tensor set mismatch: missing={missing[:3]}, unexpected={extra[:3]}"
            )
        physical = {self.tensor_prefix + k: v for k, v in expected.items()}
        tensors = inspect_tensors(
            self.directory, index, physical, dict.fromkeys(physical, "BF16")
        )
        self.tensors = {
            k.removeprefix(self.tensor_prefix): v for k, v in tensors.items()
        }
        self.language_names = frozenset(language)
        self.language_float32 = frozenset(
            name
            for name in language
            if name.endswith((".linear_attn.A_log", ".linear_attn.norm.weight"))
        )
        self.vision_names = frozenset(vision)
        self.vision_float32 = frozenset(
            name for name in vision if _vision_float32(name)
        )

    @cached_property
    def tokenizer(self):
        from akas.text.tokenizer import Tokenizer

        return Tokenizer.from_pretrained(self.directory)

    @cached_property
    def slot_ids(self):
        """Token rows implementing Elephant-1's slot_lm readout."""
        return slot_token_ids(self.tokenizer)

    @property
    def head_name(self):
        return "lm_head.weight"

    def read(self, name):
        return read_tensor(self.tensors[name])

    def storage_specs(
        self, *, branch="text", multimodal=False, image_size=1024, fp8=False
    ):
        if branch not in ("text", "all"):
            raise ValueError("Elephant-1 checkpoint branch must be text or all")
        if type(fp8) is not bool:
            raise TypeError("Elephant-1 fp8 option must be boolean")
        include_vision = multimodal or branch == "all"
        specs = {}
        quantized = quantized_language_tensors(self.config) if fp8 else frozenset()
        for name in self.language_names:
            info = self.tensors[name]
            if name in quantized:
                rows, columns = info.shape
                if rows % 128 or columns % 128:
                    raise ValueError("Elephant-1 FP8 matrix is not block aligned")
                specs[name] = (tuple(info.shape), "uint8")
                specs[name + "_scale_inv"] = (
                    (rows // 128, columns // 128),
                    "bfloat16",
                )
                continue
            dtype = "float32" if name in self.language_float32 else DTYPES[info.dtype]
            specs[name] = (tuple(info.shape), dtype)
        if include_vision:
            for name in self.vision_names:
                info = self.tensors[name]
                dtype = "float32" if name in self.vision_float32 else DTYPES[info.dtype]
                specs[name] = (tuple(info.shape), dtype)
        if not fp8:
            for destination, names, dtype in dense_groups(self.config, "text"):
                shapes = [specs[name][0] for name in names]
                specs[destination] = (
                    (sum(shape[0] for shape in shapes), *shapes[0][1:]),
                    dtype,
                )
                for name in names:
                    del specs[name]
        else:
            for destination, names in fp8_language_groups(self.config):
                shapes = [self.tensors[name].shape for name in names]
                if any(name not in quantized for name in names) or any(
                    shape[1] != shapes[0][1] for shape in shapes
                ):
                    raise ValueError("invalid Elephant-1 FP8 projection group")
                specs[destination] = (
                    (sum(shape[0] for shape in shapes), shapes[0][1]),
                    "uint8",
                )
                specs[destination + "_scale_inv"] = (
                    (sum(shape[0] // 128 for shape in shapes), shapes[0][1] // 128),
                    "bfloat16",
                )
                for name in names:
                    del specs[name]
                    del specs[name + "_scale_inv"]
        if not self.direct_head:
            specs["derived.decision.slot_ids"] = ((len(SLOT_LABELS),), "int32")
        return specs

    def program_upload_options(self, weights, *, model_options):
        multimodal = bool(model_options.get("multimodal", False))
        result = {
            "branch": "all" if multimodal else "text",
            "multimodal": multimodal,
            "image_size": int(model_options.get("image_size", 1024)),
            "fp8": bool(model_options.get("fp8", False)),
        }
        if multimodal:
            result["derived"] = {
                name: tuple(spec.shape)
                for name, spec in weights.items()
                if name.startswith("derived.vision.")
            }
        return result

    def _fp8_cache_directory(self):
        return self.directory.parent / "fp8-block-v1"

    def _fp8_payload(self, name):
        """Read or build deterministic host FP8 payloads for one matrix."""
        import os

        rows, columns = self.tensors[name].shape
        directory = self._fp8_cache_directory()
        bits_path = directory / f"{name}.bits.npy"
        scales_path = directory / f"{name}.scales.npy"
        try:
            bits = np.load(bits_path, allow_pickle=False, mmap_mode="r")
            scales = np.load(scales_path, allow_pickle=False, mmap_mode="r")
            if (
                bits.shape == (rows, columns)
                and bits.dtype == np.uint8
                and scales.shape == (rows // 128, columns // 128)
                and scales.dtype == np.float32
            ):
                return bits, scales
        except (OSError, ValueError):
            pass
        bits, scales = _quantize_fp8(read_float_tensor(self.tensors[name]))
        try:
            directory.mkdir(parents=True, exist_ok=True)
            for path, values in ((bits_path, bits), (scales_path, scales)):
                temporary = path.with_suffix(f".{os.getpid()}.tmp.npy")
                np.save(temporary, values, allow_pickle=False)
                os.replace(temporary, path)
        except OSError:
            pass
        return bits, scales

    def _derived(self, name, shape, image_size):
        if name == "derived.vision.pos_embed":
            base = self._interpolated_position(image_size)
        elif name in ("derived.vision.cos", "derived.vision.sin"):
            base = self._rotary_table(image_size, name.endswith("sin"))
        elif name == "derived.vision.pad":
            return np.zeros(shape, dtype=np.float32)
        else:
            raise ValueError(f"unknown Elephant-1 derived tensor {name}")
        repeats = shape[0] // base.shape[0]
        if (
            repeats < 1
            or repeats * base.shape[0] != shape[0]
            or tuple(base.shape[1:]) != tuple(shape[1:])
        ):
            raise ValueError(f"invalid Elephant-1 derived shape for {name}: {shape}")
        return np.ascontiguousarray(np.tile(base, (repeats, 1)).reshape(shape))

    def _interpolated_position(self, image_size):
        v = self.config.vision
        grid = image_size // v.patch
        merge = v.spatial_merge
        if image_size % v.patch or grid % merge:
            raise ValueError(
                "image size must cover whole vision patches and merge blocks"
            )
        side = v.position_grid
        table = read_float_tensor(self.tensors["model.visual.pos_embed.weight"])
        within = np.arange(grid * grid, dtype=np.int64)
        blocks_w = grid // merge
        in_col = within % merge
        in_row = (within // merge) % merge
        block_col = (within // (merge * merge)) % blocks_w
        block_row = within // (merge * merge * blocks_w)
        row = block_row * merge + in_row
        col = block_col * merge + in_col

        def taps(index):
            src = index.astype(np.float32) * (side - 1) / max(grid - 1, 1)
            floor = np.floor(src)
            offsets = np.arange(2, dtype=np.float32)
            raw = floor.astype(np.int64)[:, None] + offsets.astype(np.int64)
            clamped = np.clip(raw, 0, side - 1)
            weights = np.clip(
                1 - np.abs(src[:, None] - floor[:, None] - offsets), 0, None
            )
            return clamped, weights

        h_taps, h_weights = taps(row)
        w_taps, w_weights = taps(col)
        indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
        weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
        values = table[indices.reshape(-1)].reshape(-1, 4, v.width)
        return np.ascontiguousarray(
            (values * weights[:, :, None]).sum(axis=1), dtype=np.float32
        )

    def _rotary_table(self, image_size, sine):
        v = self.config.vision
        grid = image_size // v.patch
        merge = v.spatial_merge
        if image_size % v.patch or grid % merge:
            raise ValueError(
                "image size must cover whole vision patches and merge blocks"
            )
        hpos, wpos = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
        block = (grid // merge, merge, grid // merge, merge)
        hpos = hpos.reshape(block).transpose(0, 2, 1, 3).flatten()
        wpos = wpos.reshape(block).transpose(0, 2, 1, 3).flatten()
        spatial_dim = v.head_dim // 2
        inv_freq = 1.0 / (
            v.rope_theta
            ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / spatial_dim)
        )
        freqs = np.concatenate(
            [hpos[:, None] * inv_freq[None, :], wpos[:, None] * inv_freq[None, :]],
            axis=1,
        )
        values = np.sin(freqs) if sine else np.cos(freqs)
        return np.ascontiguousarray(values, dtype=np.float32)

    def upload(
        self,
        device,
        *,
        branch="text",
        multimodal=False,
        image_size=1024,
        derived=None,
        fp8=False,
        **options,
    ):
        if branch not in ("text", "all") or options:
            raise ValueError("invalid Elephant-1 upload options")
        if type(fp8) is not bool:
            raise TypeError("Elephant-1 fp8 option must be boolean")
        include_vision = multimodal or branch == "all"
        weights = {}
        try:
            if fp8:
                quantized = quantized_language_tensors(self.config)
                groups = fp8_language_groups(self.config)
                grouped = {name for _, names in groups for name in names}
                from tensor.runtime.dtypes import encode_bfloat16

                def put_fp8(name):
                    bits, scales = self._fp8_payload(name)
                    weights[name] = upload_bits(device, bits, "uint8")
                    weights[name + "_scale_inv"] = upload_bits(
                        device, encode_bfloat16(scales), "bfloat16"
                    )

                for name in self.language_names:
                    if name in grouped:
                        continue
                    if name in quantized:
                        put_fp8(name)
                    elif name in self.language_float32:
                        values = np.ascontiguousarray(
                            read_float_tensor(self.tensors[name]), dtype=np.float32
                        )
                        weights[name] = upload_bits(device, values, "float32")
                    else:
                        info = self.tensors[name]
                        weights[name] = upload_bits(
                            device, self.read(name), DTYPES[info.dtype]
                        )
                for destination, names in groups:
                    bits, scales = [], []
                    for name in names:
                        part_bits, part_scales = self._fp8_payload(name)
                        bits.append(part_bits)
                        scales.append(part_scales)
                    weights[destination] = upload_bits(
                        device,
                        np.ascontiguousarray(np.concatenate(bits, axis=0)),
                        "uint8",
                    )
                    weights[destination + "_scale_inv"] = upload_bits(
                        device,
                        encode_bfloat16(
                            np.ascontiguousarray(np.concatenate(scales, axis=0))
                        ),
                        "bfloat16",
                    )
            else:
                selected = {
                    name: self.tensors[name]
                    for name in self.language_names
                    if name not in self.language_float32
                }
                from akas.checkpoints.upload import upload_concatenated

                weights.update(
                    upload_concatenated(
                        device, selected, self.read, dense_groups(self.config, "text")
                    )
                )
                for name in self.language_float32:
                    values = np.ascontiguousarray(
                        read_float_tensor(self.tensors[name]), dtype=np.float32
                    )
                    weights[name] = upload_bits(device, values, "float32")
            if include_vision:
                for name in self.vision_names:
                    info = self.tensors[name]
                    if name in self.vision_float32:
                        values = np.ascontiguousarray(
                            read_float_tensor(info), dtype=np.float32
                        )
                        weights[name] = upload_bits(device, values, "float32")
                    else:
                        weights[name] = upload_bits(
                            device, self.read(name), DTYPES[info.dtype]
                        )
            for name, shape in (derived or {}).items():
                values = self._derived(name, tuple(shape), image_size)
                weights[name] = upload_bits(device, values, "float32")
            if not self.direct_head:
                weights["derived.decision.slot_ids"] = device.from_numpy(self.slot_ids)
            return weights
        except BaseException:
            for value in weights.values():
                value.release()
            raise
