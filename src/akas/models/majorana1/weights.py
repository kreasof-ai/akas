"""Packed Majorana 1 checkpoint readers and native weight storage."""

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import struct

import numpy as np

from akas.models.majorana1.config import Majorana1Config


def _inventory(config):
    """Logical tensor shapes owned by the released Majorana 1 text model."""
    width = config.width
    query = config.heads * config.head_dim
    kv = config.kv_heads * config.head_dim
    shapes = {
        "embed.weight": (config.padded_vocab, width),
        "unembed.weight": (config.vocab, width),
        "embed_norm.weight": (width,),
        "norm.weight": (width,),
        "attn_res.output_query": (width,),
        "middle_cycle_cross_pass_queries": (2 * len(config.loop), width),
        "middle_cycle_cross_pass_kv_queries": (2 * len(config.loop), width),
    }
    quantized = {"embed.weight", "unembed.weight"}
    for layer in range(config.layers):
        prefix = f"layers.{layer}."
        local = layer in config.local_layers
        extent = config.window if local else config.relative_extent
        if layer:
            shapes[f"attn_res.attn_queries.{layer - 1}"] = (
                (width,) if local else (3, width)
            )
        shapes[f"attn_res.mlp_queries.{layer}"] = (width,)
        shapes.update(
            {
                prefix + "attn.wq_du.weight": (query, width),
                prefix + "attn.wk_dv.weight": (kv, width),
                prefix + "attn.wv_dv.weight": (kv, width),
                prefix + "attn.wo_ud.weight": (width, query),
                prefix + "attn.gate_attn.weight": (query, width),
                prefix + "attn.attn_sink_proj.weight": (config.heads, width),
                prefix + "attn.wr_du.weight": (
                    config.heads * config.relative_dim,
                    width,
                ),
                prefix + "attn.rel_logits_proj.proj": (
                    config.relative_dim,
                    extent,
                ),
                prefix + "attn.q_l2_clip.scale": (config.heads, config.head_dim),
                prefix + "attn.rel_l2_clip.scale": (
                    config.heads,
                    config.relative_dim,
                ),
                prefix + "attn_sconv.weight": (width, config.taps),
                prefix + "mlp_sconv.weight": (width, config.taps),
                prefix + "mlp_norm.weight": (width,),
                prefix + "mlp.gate.weight": (config.experts, width),
                prefix + "mlp.gate.bias": (config.experts,),
            }
        )
        quantized.update(
            prefix + name
            for name in (
                "attn.wq_du.weight",
                "attn.wk_dv.weight",
                "attn.wv_dv.weight",
                "attn.wo_ud.weight",
                "attn.gate_attn.weight",
                "attn.attn_sink_proj.weight",
                "attn.wr_du.weight",
                "mlp.gate.weight",
            )
        )
        for stream in ("k", "v"):
            conv = prefix + f"attn.{stream}_sconv."
            if local:
                shapes[conv + "weight"] = (kv, config.taps)
            else:
                shapes[conv + "static_w"] = (config.taps, kv)
                shapes[conv + "weight_proj"] = (
                    config.kv_heads * config.taps,
                    width,
                )
                quantized.add(conv + "weight_proj")
        if local:
            shapes[prefix + "attn_norm.weight"] = (width,)
        else:
            for stream in ("q", "k", "v"):
                shapes[prefix + f"{stream}_input_norm.weight"] = (width,)
        if layer in config.loop:
            for stream in ("attn", "k", "v", "mlp"):
                control = prefix + f"controllers.{stream}."
                shapes[control + "down_weight"] = (config.gate_rank, 2 * width)
                shapes[control + "gain_weight"] = (width, config.gate_rank)
                shapes[control + "forget_weight"] = (width, config.gate_rank)
                quantized.update(
                    control + part
                    for part in ("down_weight", "gain_weight", "forget_weight")
                )
        bank = prefix + "mlp.experts."
        shapes[bank + "w13_weight"] = (
            config.experts,
            2 * config.expert_width,
            width,
        )
        shapes[bank + "w2_weight"] = (
            config.experts,
            width,
            config.expert_width,
        )
        quantized.update((bank + "w13_weight", bank + "w2_weight"))
    return shapes, frozenset(quantized)


V1_RATES = {"v1_100": 1, "v1_200": 2, "v1_300": 3, "v1_400": 4}
V4_RATES = {
    "v4_050": 0.50,
    "v4_075": 0.75,
    "v4_100": 1.00,
    "v4_125": 1.25,
    "v4_150": 1.50,
    "v4_175": 1.75,
    "v4_200": 2.00,
    "v4_225": 2.25,
    "v4_250": 2.50,
}
S1_COEFFS = {
    1: (0x9097, 0x97AE),
    2: (0x7AE6, 0xC8B3),
    3: (0x7474, 0xAB1D),
    4: (0x6A78, 0x85CF),
}
TILE = 16


@dataclass(frozen=True)
class Tensor:
    shard: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class Group:
    projection: str
    code: str
    experts: tuple[int, ...]
    tensors: dict
    offsets: dict


@dataclass
class BankLayout:
    projection: str
    rows: int
    depth: int
    block_in: int
    block_out: int
    segments: list
    descriptions: np.ndarray
    fp4: tuple = ()
    nbytes: int = 0

    @property
    def words(self):
        return (self.nbytes + 3) // 4


def _header(path):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors header: {path}")
        length = struct.unpack("<Q", raw)[0]
        if not 2 <= length <= path.stat().st_size - 8:
            raise ValueError(f"invalid safetensors header: {path}")
        header = json.loads(stream.read(length))
    base = 8 + length
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, stop = info["data_offsets"]
        tensors[name] = Tensor(
            path,
            info["dtype"],
            tuple(info["shape"]),
            base + start,
            stop - start,
        )
    return header.get("__metadata__", {}), tensors


def _tensor(info):
    with info.shard.open("rb") as stream:
        stream.seek(info.offset)
        raw = stream.read(info.nbytes)
    if len(raw) != info.nbytes:
        raise ValueError("checkpoint changed while it was being read")
    dtype = {
        "U8": "uint8",
        "I64": "int64",
        "I16": "int16",
        "F16": "float16",
        "F32": "float32",
        "BF16": "uint16",
        "F8_E4M3": "uint8",
    }[info.dtype]
    return np.frombuffer(raw, dtype=dtype).reshape(info.shape)


def _align(value):
    return (value + 3) & ~3


def _append(segments, info, destination):
    destination = _align(destination)
    segments.append((info, destination))
    return destination + info.nbytes


def _wave_map(rows, columns):
    rb, cb = rows // TILE, columns // TILE
    starts = [
        *((r, cb - 1) for r in range(rb - 1, -1, -1)),
        *((0, c) for c in range(cb - 2, -1, -1)),
    ]
    waves = []
    for sr, sc in starts:
        wave = []
        r, c = sr, sc
        while r < rb and c >= 0:
            wave.append((r, c))
            r += 1
            c -= 1
        waves.append(wave)
    waves.insert(rb, waves[rb - 1])
    result = np.zeros((rb, cb), dtype=np.int32)
    for wave, positions in enumerate(waves):
        for r, c in positions:
            result[r, c] = wave
    return result.reshape(-1)


def _e2m5(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    negative = (codes & 0x80) != 0
    magnitude = codes & 0x7F
    exponent = magnitude >> 5
    fraction = magnitude & 31
    values = np.where(
        exponent == 0,
        fraction.astype(np.float64) / 32.0,
        (1.0 + fraction.astype(np.float64) / 32.0)
        * np.power(2.0, exponent.astype(np.float64) - 1.0),
    )
    return (np.where(negative, -values, values) / 2.0).astype(np.float32)


def _v1_lut(codes, k):
    a0, a1 = S1_COEFFS[k]
    q = np.arange(1 << 16, dtype=np.int64)
    index = (((q * a0) & 0xFFFF) >> 10) + (((q * a1) & 0xFFFF) >> 10)
    low = _e2m5(codes)
    full = np.concatenate((low, -low[-2::-1]))
    return full[index].astype(np.float16)


V4CC_K1, V4CC_K2 = 0x9E3779B1, 0x85EBCA6B


def _mul32(values, multiplier):
    """Low 32 bits of values * multiplier for non-negative 16-bit values."""
    low = values * (multiplier & 0xFFFF)
    high = (values * (multiplier >> 16) & 0xFFFF) << 16
    return (low + high) & 0xFFFFFFFF


def _v4cc_lut(codes):
    states = np.arange(1 << 16, dtype=np.int64)
    x1, x2 = _mul32(states, V4CC_K1), _mul32(states, V4CC_K2)
    indices = np.stack(
        ((x1 >> 16) & 255, (x1 >> 24) & 255, (x2 >> 16) & 255, (x2 >> 24) & 255),
        axis=1,
    )
    return np.asarray(codes, dtype=np.float16)[indices]


def _e4m3(values):
    bits = np.asarray(values, dtype=np.uint8)
    exponent = (bits >> 3) & 15
    fraction = bits & 7
    magnitude = np.where(
        exponent == 0,
        fraction.astype(np.float32) / 512.0,
        (1.0 + fraction.astype(np.float32) / 8.0)
        * np.exp2(exponent.astype(np.float32) - 7.0),
    )
    return np.where((bits & 128) != 0, -magnitude, magnitude).astype(np.float32)


def _decode_fp4(tensors, prefix):
    codes = _tensor(tensors[prefix + ".codes"])
    scales = _tensor(tensors[prefix + ".scales"])
    amax = _tensor(tensors[prefix + ".amax"])
    c = np.asarray(codes, dtype=np.uint8)
    nibbles = np.stack((c & 15, c >> 4), axis=-1).reshape(c.shape[0], -1)
    magnitudes = np.asarray((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), np.float32)
    values = magnitudes[nibbles & 7]
    values = np.where((nibbles & 8) != 0, -values, values)
    scale = np.repeat(_e4m3(scales), 16, axis=1)
    result = values * scale * (float(amax.reshape(-1)[0]) / 2688.0)
    return result.astype(np.float16)


class Majorana1NativeCheckpoint:
    """Read the released packed Majorana 1 directory without expanding it."""

    weight_format = "majorana-native"

    def __init__(self, path, *, tokenizer=True, nonexpert=None):
        self.path = Path(path)
        _, config = _read_config(self.path)
        self.config = config
        self.shapes, quantized = _inventory(config)
        self._dense_quantized = quantized
        self._quantized = frozenset(
            name
            for name in quantized
            if ".mlp.experts." in name and name.endswith(("w13_weight", "w2_weight"))
        )
        self.tokenizer = None
        if tokenizer:
            from akas.models.inkling2 import InklingTokenizer

            self.tokenizer = InklingTokenizer.from_pretrained(self.path)
        experts = self.path / "packed" / "experts"
        self.codebook_path = experts / "codebook.safetensors"
        self.lut_codes = self._lut_codes()
        self.layers = {}
        for layer in range(config.layers):
            meta, tensors = _header(experts / f"L{layer:02d}.safetensors")
            if meta.get("format") != "inkling_packed_v1":
                raise ValueError("unsupported Majorana expert container")
            groups = json.loads(meta["groups"])
            rotations = json.loads(meta["rot_blocks"])
            self.layers[layer] = {
                "w13": self._bank(
                    tensors,
                    groups,
                    rotations,
                    ("gate", "up"),
                    rows=2 * config.expert_width,
                    depth=config.width,
                    fp4=(),
                ),
                "w2": self._bank(
                    tensors,
                    groups,
                    rotations,
                    ("down",),
                    rows=config.width,
                    depth=config.expert_width,
                    fp4=json.loads(meta.get("fp4", "[]")),
                ),
            }
            self.layers[layer]["tensors"] = tensors
        self._dense = _NativeNonexpert(
            Path(nonexpert)
            if nonexpert is not None
            else self.path / "nonexpert.safetensors",
            self.shapes,
            self._dense_quantized,
        )
        self.wave_maps = {
            "gate": _wave_map(config.expert_width, config.width),
            "down": _wave_map(config.width, config.expert_width),
        }
        self.hadamard = self._hadamard()

    def _lut_codes(self):
        metadata, tensors = _header(self.codebook_path)
        codes = {}
        for code in V1_RATES:
            if f"v1.e.k{V1_RATES[code]}" in tensors:
                codes[code] = len(codes)
        v4cc = "v4cc.t256" in tensors
        for code in V4_RATES:
            if v4cc:
                codes[code] = len(set(codes.values()))
            elif f"v4.{code[3:]}" in tensors:
                codes[code] = len(codes)
        return codes

    @staticmethod
    def _hadamard():
        chi = (0, 1, -1, -1, 1)
        q = np.asarray(
            [[chi[(i - j) % 5] for j in range(5)] for i in range(5)], dtype=np.float64
        )
        c = np.zeros((6, 6), dtype=np.float64)
        c[0, 1:] = 1.0
        c[1:, 0] = 1.0
        c[1:, 1:] = q
        a = np.asarray(((1.0, 1.0), (1.0, -1.0)))
        b = np.asarray(((1.0, -1.0), (-1.0, -1.0)))
        return (np.kron(c, a) + np.kron(np.eye(6, dtype=np.float64), b)).astype(
            np.float32
        )

    def _bank(self, tensors, groups, rotations, projections, *, rows, depth, fp4):
        segments, descriptions = [], np.full((len(projections), 128, 12), -1, np.int32)
        destination = 0
        fp4_entries = []
        for part, projection in enumerate(projections):
            m = (
                self.config.expert_width
                if projection in ("gate", "up")
                else self.config.width
            )
            n = (
                self.config.width
                if projection in ("gate", "up")
                else self.config.expert_width
            )
            block_in, block_out = rotations[projection]
            for group in groups:
                if group["proj"] != projection:
                    continue
                code = group["code"]
                eids = tuple(
                    int(x) for x in _tensor(tensors[f"{projection}.{code}.e_ids"])
                )
                offsets = {}
                for field in ("trellis", "wave_gamma", "wscale", "su_bits", "sv_bits"):
                    info = tensors[f"{projection}.{code}.{field}"]
                    offsets[field] = _align(destination)
                    destination = _append(segments, info, destination)
                vector = 4 if code in V4_RATES else 1
                tbits = (
                    int(round(V4_RATES[code] * vector))
                    if vector == 4
                    else V1_RATES[code]
                )
                tiles = (m // TILE) * (n // TILE)
                words = tiles * ((TILE * TILE // vector * tbits) // 16)
                for local, expert in enumerate(eids):
                    descriptions[part, expert] = (
                        0 if code in V1_RATES else 1,
                        self.lut_codes[code],
                        tbits,
                        vector,
                        offsets["trellis"] + local * words * 2,
                        offsets["wave_gamma"] + local * (m // TILE + n // TILE) * 2,
                        offsets["wscale"] + local * 4,
                        offsets["su_bits"] + local * (n // 8),
                        offsets["sv_bits"] + local * (m // 8),
                        words // tiles,
                        -1,
                        0,
                    )
        for entry in fp4:
            if entry["proj"] not in projections:
                continue
            part = projections.index(entry["proj"])
            expert = int(entry["e"])
            prefix = f"fp4.{entry['proj']}.{expert}"
            values = _decode_fp4(tensors, prefix)
            index = len(fp4_entries)
            fp4_entries.append((part, expert, values))
            descriptions[part, expert, :11] = (
                2,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                index,
            )
        shape = (len(projections), 128, 12)
        return BankLayout(
            projections[0],
            rows,
            depth,
            rotations[projections[0]][0],
            rotations[projections[0]][1],
            segments,
            descriptions.reshape(shape),
            tuple(fp4_entries),
            _align(destination),
        )

    def expert_format(self, name):
        return "majorana" if name in self._quantized else "raw"

    def graph_weight(self, graph, name):
        return self.graph_weight_for(graph, name, provider="webgpu")

    def graph_weight_for(self, graph, name, *, provider):
        if name not in self.shapes:
            raise KeyError(name)
        if name in self._quantized:
            layer, part = _native_name(name)
            bank = self.layers[layer][part]
            return NativeExpertBank(
                graph, self, name, layer, part, bank, provider=provider
            )
        return self._dense.graph_weight_for(graph, name, provider=provider)

    def projection_weight_for(
        self, graph, name, *, provider, expanded=False, layout="raw"
    ):
        return self.graph_weight_for(graph, name, provider=provider)

    def projection_weight(self, graph, name, *, expanded=False, layout="raw"):
        return self.graph_weight_for(graph, name, provider="webgpu")

    def program_upload_options(self, weights, *, model_options):
        return {}

    def _native_upload(self, device, layer, part):
        bank = self.layers[layer][part]
        blob = np.zeros(bank.nbytes, dtype=np.uint8)
        raw = blob
        for info, offset in bank.segments:
            values = _tensor(info).reshape(-1).view(np.uint8)
            raw[offset : offset + info.nbytes] = values
        result = {
            _native_buffer_name(layer, part, "blob"): device.from_numpy(
                np.ascontiguousarray(raw).view(np.uint32)
            ),
            _native_buffer_name(layer, part, "desc"): device.from_numpy(
                bank.descriptions.reshape(-1)
            ),
        }
        if bank.fp4:
            values = np.zeros(
                (len(bank.fp4), self.shapes_for(part)[0], self.shapes_for(part)[1]),
                np.float16,
            )
            for index, (_, _, decoded) in enumerate(bank.fp4):
                values[index] = decoded
            result[_native_buffer_name(layer, part, "fp4")] = device.from_numpy(values)
        return result

    def shapes_for(self, part):
        return (
            (self.config.expert_width, self.config.width)
            if part == "w13"
            else (self.config.width, self.config.expert_width)
        )

    def upload(self, device, *, weights=None):
        provider = device.info["provider"]
        if provider != "webgpu":
            raise ValueError("experimental native Majorana 1 requires WebGPU")
        wanted = tuple(self.shapes) if weights is None else tuple(weights)
        dense_names = tuple(name for name in wanted if name not in self._quantized)
        expert_names = tuple(name for name in wanted if name in self._quantized)
        result = {}
        try:
            if dense_names:
                result.update(self._dense.upload(device, weights=dense_names))
            for name in expert_names:
                layer, part = _native_name(name)
                for key, value in self._native_upload(device, layer, part).items():
                    if key not in result:
                        result[key] = value
            if any(name.endswith("w13_weight") for name in expert_names):
                self._upload_global(device, result)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise

    def _upload_global(self, device, result):
        if "majorana1.lut" in result:
            return
        lut = np.zeros((len(self.lut_codes) + 1, 65536, 4), dtype=np.float16)
        _, tensors = _header(self.codebook_path)
        v4cc = (
            _v4cc_lut(_tensor(tensors["v4cc.t256"])) if "v4cc.t256" in tensors else None
        )
        for code, row in self.lut_codes.items():
            if code in V1_RATES:
                values = _v1_lut(
                    _tensor(tensors[f"v1.e.k{V1_RATES[code]}"]), V1_RATES[code]
                )
                lut[row, : values.size, 0] = values
            elif v4cc is not None:
                lut[row] = v4cc
            else:
                lut[row] = _tensor(tensors[f"v4.{code[3:]}"])
        lut[len(self.lut_codes), : self.hadamard.size, 0] = self.hadamard.reshape(-1)
        result["majorana1.lut"] = device.from_numpy(lut)
        result["majorana1.wave.gate"] = device.from_numpy(self.wave_maps["gate"])
        result["majorana1.wave.down"] = device.from_numpy(self.wave_maps["down"])
        result["majorana1.empty_fp4"] = device.from_numpy(
            np.zeros((1, 1, 1), dtype=np.float16)
        )


class NativeExpertBank:
    """Graph buffers and logical geometry for one native expert bank."""

    def __init__(self, graph, checkpoint, name, layer, part, bank, *, provider):
        self.name, self.layer, self.part, self.bank = name, layer, part, bank
        self.shape = checkpoint.shapes[name]
        from akas.quantization.formats import get

        fp4_shape = (
            (
                len(bank.fp4),
                checkpoint.shapes_for(part)[0],
                checkpoint.shapes_for(part)[1],
            )
            if bank.fp4
            else None
        )
        storage = get("weights", "majorana").storage(
            self.shape,
            provider=provider,
            native_bytes=bank.nbytes,
            description_count=bank.descriptions.size,
            fp4_shape=fp4_shape,
        )
        kinds = {"values": "blob", "descriptions": "desc", "fp4": "fp4"}
        self.buffers = []
        for label, spec in zip(("values", *storage.metadata_names), storage.buffers):
            kind = kinds[label]
            buffer_name = _native_buffer_name(layer, part, kind)
            self.buffers.append(
                graph.buffer_at(buffer_name)
                if buffer_name in graph.buffers
                else graph.buffer(buffer_name, spec.shape, spec.dtype, role="weight")
            )
        self.buffers = tuple(self.buffers)
        self.parts = (
            dict(
                rows=self.shape[0] * self.shape[1],
                format="majorana",
                options={"encoding": "native"},
            ),
        )


def _native_name(name):
    parts = name.split(".")
    return int(parts[1]), "w13" if parts[-1] == "w13_weight" else "w2"


def _native_buffer_name(layer, part, kind):
    return f"majorana1.layer.{layer}.{part}.{kind}"


class _NativeNonexpert:
    """Exact decoded non-expert tensors from the official packed checkpoint."""

    def __init__(self, path, shapes, quantized):
        self.path = Path(path)
        _, self.tensors = _header(self.path)
        self.shapes = shapes
        self.quantized = quantized
        expected = {name for name in shapes if ".mlp.experts." not in name}
        present = set(self.tensors).intersection(shapes)
        if present != expected:
            raise ValueError("decoded Majorana non-expert inventory differs")

    @staticmethod
    def _encoding(dtype):
        return {"F32": 0, "F16": 1, "BF16": 30}[dtype]

    def graph_weight_for(self, graph, name, *, provider):
        from math import prod

        info = self.tensors[name]
        if name in self.quantized:
            from akas.quantization.weights import Weight
            from akas.quantization.weights.ggml.definition import weight_storage

            encoding = self._encoding(info.dtype)
            count, dtype = weight_storage(
                encoding,
                prod(self.shapes[name]),
                packed_words=provider in ("webgpu", "hip"),
            )
            buffer = (
                graph.buffer_at(name)
                if name in graph.buffers
                else graph.buffer(name, (count,), dtype, role="weight")
            )
            return Weight(
                self.shapes[name],
                (buffer,),
                (
                    dict(
                        rows=prod(self.shapes[name][:-1]),
                        format="ggml",
                        options={"encoding": encoding},
                    ),
                ),
            )
        dtype = {"F32": "float32", "F16": "float16", "BF16": "float16"}[info.dtype]
        if name in graph.buffers:
            return graph.buffer_at(name)
        return graph.buffer(name, self.shapes[name], dtype, role="weight")

    def upload(self, device, *, weights=None):
        wanted = tuple(self.tensors) if weights is None else tuple(weights)
        result = {}
        try:
            for name in wanted:
                info = self.tensors[name]
                values = _tensor(info)
                shape = self.shapes[name]
                if values.size == prod(shape):
                    values = values.reshape(shape)
                elif values.shape[1:] == shape[1:] and values.shape[0] >= shape[0]:
                    values = values[: shape[0]]
                else:
                    raise ValueError(f"{name}: cannot adapt {values.shape} to {shape}")
                if name in self.quantized:
                    if info.dtype == "BF16":
                        values = values.reshape(-1).view(np.uint32)
                    else:
                        values = values.reshape(-1)
                    result[name] = device.from_numpy(values)
                    continue
                if info.dtype == "BF16":
                    values = (
                        (values.astype(np.uint32) << 16)
                        .view(np.float32)
                        .astype(np.float16)
                    )
                result[name] = device.from_numpy(values)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


class Majorana1ExactCheckpoint(Majorana1NativeCheckpoint):
    """Compatibility name for the exact native packed checkpoint."""


def _read_config(directory):
    config = json.loads((Path(directory) / "config.json").read_text())
    text = config["text_config"]
    majorana = {
        "general.architecture": "majorana1",
        "majorana1.text_config": json.dumps(text, sort_keys=True),
    }
    return majorana, Majorana1Config.from_gguf(majorana)
