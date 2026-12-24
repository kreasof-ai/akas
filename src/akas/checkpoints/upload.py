"""Bit-preserving checkpoint transfers with cleanup on partial failure."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass
import logging
import mmap
import os
from math import prod
from types import MappingProxyType
import numpy as np
from akas.checkpoints.safetensors import upload_bits

DTYPES = {
    "BF16": "bfloat16",
    "F32": "float32",
    "F16": "float16",
    "F8_E4M3": "uint8",
    "U8": "uint8",
    "I64": "int64",
}


@dataclass(frozen=True)
class WeightShard:
    """A concatenated slice of one source weight tensor."""

    axis: int
    ranges: tuple[tuple[int, int], ...]
    shape: tuple[int, ...] | None = None

    def __post_init__(self):
        if type(self.axis) is not int or self.axis < 0:
            raise ValueError("weight shard axis must be nonnegative")
        ranges = tuple((int(start), int(end)) for start, end in self.ranges)
        if not ranges or any(start < 0 or end <= start for start, end in ranges):
            raise ValueError("weight shard ranges must be nonempty and ordered")
        object.__setattr__(self, "ranges", ranges)
        if self.shape is not None:
            shape = tuple(int(value) for value in self.shape)
            if not shape or any(value < 1 for value in shape):
                raise ValueError("weight shard source shape must be positive")
            if self.axis >= len(shape):
                raise ValueError("weight shard axis is outside the source shape")
            object.__setattr__(self, "shape", shape)

    @classmethod
    def from_metadata(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("weight shard must be a mapping")
        return cls(
            axis=value["axis"],
            ranges=tuple(value["ranges"]),
            shape=tuple(value["shape"]) if value.get("shape") else None,
        )

    def metadata(self):
        result = {
            "axis": self.axis,
            "ranges": [list(bounds) for bounds in self.ranges],
        }
        if self.shape is not None:
            result["shape"] = list(self.shape)
        return result

    def apply(self, values):
        if self.shape is not None and tuple(values.shape) != self.shape:
            expected = 1
            for extent in self.shape:
                expected *= extent
            if values.size != expected:
                raise ValueError("weight shard source shape does not match tensor")
            values = values.reshape(self.shape)
        if not 0 <= self.axis < values.ndim:
            raise ValueError("weight shard axis is outside the tensor")
        parts = []
        for start, end in self.ranges:
            if end > values.shape[self.axis]:
                raise ValueError("weight shard range exceeds the tensor")
            index = [slice(None)] * values.ndim
            index[self.axis] = slice(start, end)
            parts.append(values[tuple(index)])
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=self.axis)


def apply_weight_shard(values, shard):
    if shard is None:
        return values
    return WeightShard.from_metadata(shard).apply(values)


class UploadBatch:
    """Bound asynchronous WebGPU staging; CUDA transfers already complete inline."""

    def __init__(self, device, limit=64 * 1024**2):
        self.device, self.limit, self.pending = device, limit, 0
        self.plan = None

    def __enter__(self):
        if self.device.info["provider"] == "webgpu":
            self.plan = self.device.prepare_plan(())
        return self

    def add(self, size):
        if self.plan is not None:
            self.pending += size
            if self.pending >= self.limit:
                self.flush()

    def flush(self):
        if self.plan is not None and self.pending:
            # An empty public plan submits queued writes without running a kernel.
            self.plan.launch()
            self.device.synchronize()
            self.pending = 0

    def __exit__(self, *error):
        try:
            self.flush()
        finally:
            if self.plan is not None:
                self.plan.close()


def upload_packed(device, checkpoint, *, layouts=None, placements=None, arena=False):
    layouts = dict(layouts or {})
    placements = dict(placements or {})
    if placements.keys() - checkpoint.tensors.keys() or set(placements.values()) - {
        "device",
        "host",
    }:
        raise ValueError("invalid packed weight placement")
    if layouts.keys() - checkpoint.tensors.keys():
        raise ValueError("upload layout references an unknown tensor")
    allocation = None
    if arena:
        from akas.memory.arena import UploadArena

        allocation = UploadArena(
            device,
            [
                info.nbytes
                for name, info in checkpoint.tensors.items()
                if placements.get(name) != "host"
            ],
        )
    weights = {}
    try:
        with UploadBatch(device) as transfers:
            for name, info in checkpoint.tensors.items():
                raw = checkpoint.packed(name)
                if name in layouts:
                    from akas.quantization.weights.ggml.definition import (
                        validate_layout,
                    )
                    from akas.quantization.weights.ggml.kernel import repack_host

                    shape = info.shape
                    while len(shape) > 2 and shape[0] == 1:
                        shape = shape[1:]
                    validate_layout(shape, encoding=info.type, layout=layouts[name])
                    if layouts[name] != "raw":
                        if layouts[name] in ("planar8", "planar16"):
                            width = int(layouts[name][6:])
                            raw = (
                                raw.reshape(
                                    shape[0] // width,
                                    width,
                                    shape[1] // 32,
                                    18,
                                )
                                .swapaxes(1, 2)
                                .copy()
                            )
                            raw = repack_host(raw, target="planar")
                        else:
                            raw = repack_host(raw, target=layouts[name])
                if info.type in (0, 1):
                    raw = raw.view(np.float32 if info.type == 0 else np.float16)
                elif device.info["provider"] in ("webgpu", "hip"):
                    from akas.quantization.host import pack_words

                    raw = pack_words(raw)
                if placements.get(name) == "host":
                    from akas.memory.mapped import from_numpy

                    weights[name] = from_numpy(device, raw)
                elif allocation is not None:
                    weights[name] = allocation.upload(raw)
                else:
                    weights[name] = device.from_numpy(np.ascontiguousarray(raw))
                transfers.add(raw.nbytes)
                checkpoint.discard(name)
    except BaseException:
        for buffer in weights.values():
            buffer.release()
        raise
    finally:
        if allocation is not None:
            allocation.close()
    return weights


def convert_storage(raw, source_dtype, target_dtype):
    """Convert explicitly requested numeric storage; native uploads keep bytes."""
    if target_dtype not in ("float16", "float32", "bfloat16"):
        raise ValueError(
            "numeric weight conversion requires float16, float32 or bfloat16"
        )
    if source_dtype == "F8_E4M3":
        from akas.quantization.host import decode_storage

        if np.any(raw & 127 == 127):
            raise ValueError("resident FP8 storage must be finite")
        values = decode_storage(raw)
    elif source_dtype == "BF16":
        from tensor.runtime.dtypes import decode_bfloat16

        values = decode_bfloat16(raw.view("uint16"))
    elif source_dtype in ("F16", "F32"):
        values = raw.view(DTYPES[source_dtype])
    else:
        raise ValueError(f"unsupported numeric source storage {source_dtype!r}")
    if target_dtype == "bfloat16":
        from tensor.runtime.dtypes import encode_bfloat16

        return np.ascontiguousarray(encode_bfloat16(values.astype("float32"))).view(
            "uint8"
        )
    return np.ascontiguousarray(values.astype(target_dtype)).view("uint8")


def _read_range(fd, offset, destination):
    # Large positional reads let the filesystem coalesce sparse page-cache
    # misses. Each worker owns a disjoint slice of ordinary host memory.
    while destination.size:
        size = os.preadv(fd, [destination], offset)
        if not size:
            raise ValueError("truncated checkpoint shard")
        destination = destination[size:]
        offset += size


def _read_ahead(pool, stream, tensors, sources):
    """Read in parallel but deliver in file order, bounding queued host bytes."""
    fd = stream.fileno()
    if not hasattr(os, "preadv"):
        with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as mapped:
            for name in sources:
                info = tensors[name]
                yield (
                    name,
                    np.frombuffer(
                        mapped, dtype="uint8", count=info.nbytes, offset=info.offset
                    ).copy(),
                )
        return

    def submit(info):
        data = np.empty(info.nbytes, dtype="uint8")
        block = 1024**2
        reads = [
            pool.submit(_read_range, fd, info.offset + i, data[i : i + block])
            for i in range(0, info.nbytes, block)
        ]
        return data, reads

    def ready(entry):
        data, reads = entry
        for read in reads:
            read.result()
        return data

    pending = deque()
    queued = 0
    for name in sources:
        info = tensors[name]
        # A single large embedding can exceed the window. Read it alone.
        while pending and (len(pending) >= 16 or queued + info.nbytes > 64 * 1024**2):
            key, entry = pending.popleft()
            queued -= tensors[key].nbytes
            yield key, ready(entry)
            del entry
        pending.append((name, submit(info)))
        queued += info.nbytes
    while pending:
        name, entry = pending.popleft()
        yield name, ready(entry)


def upload_shards(
    device, tensors, wanted, layouts, *, conversions=None, transforms=None
):
    """Read one shard at a time and copy bytes into declared grouped layouts.

    ``transforms`` maps a tensor name to a callable ``transform(raw_u8) -> bytes``
    applied to that tensor's host bytes before the HtoD copy (e.g. a bit-exact
    weight-layout repack). The callable must preserve the declared byte count.
    """
    conversions = dict(conversions or {})
    transforms = dict(transforms or {})
    groups = {layouts[name][0] for name in wanted}
    if conversions.keys() - groups:
        raise ValueError("weight conversion names an undeclared storage group")
    group_dtypes = {}
    for name in wanted:
        group, offset, _ = layouts[name]
        dtype = tensors[name].dtype
        if group_dtypes.setdefault(group, dtype) != dtype:
            raise ValueError("grouped weight storage has inconsistent source dtypes")
        source_width = (
            8
            if dtype == "I64"
            else 2
            if dtype in ("BF16", "F16")
            else 4
            if dtype == "F32"
            else 1
        )
        if group in conversions and (
            conversions[group] not in ("float16", "float32", "bfloat16")
            or offset % source_width
        ):
            raise ValueError("invalid numeric weight conversion or group offset")
    buffers = {}
    try:
        payload, widths = {}, {}
        for name in wanted:
            group, _, shape = layouts[name]
            dtype = tensors[name].dtype
            widths[group] = (
                8
                if dtype == "I64"
                else 2
                if dtype in ("BF16", "F16")
                else 4
                if dtype == "F32"
                else 1
            )
            payload[group] = payload.get(group, 0) + tensors[name].nbytes
        for name in wanted:
            group, _, shape = layouts[name]
            if group not in buffers:
                dtype = conversions.get(group, DTYPES[tensors[name].dtype])
                padded = (
                    group not in conversions
                    and payload[group] < prod(shape) * widths[group]
                )
                buffers[group] = (
                    device.zeros(shape, dtype) if padded else device.empty(shape, dtype)
                )
        shards = sorted({tensors[name].shard for name in wanted})
        for index, shard in enumerate(shards, 1):
            logging.getLogger(__name__).info(
                "Loading checkpoint shard %d/%d: %s", index, len(shards), shard.name
            )
            with (
                shard.open("rb") as stream,
                ThreadPoolExecutor(max_workers=16) as pool,
            ):
                # Preserve logical destinations while visiting file pages in
                # physical order, independent of expert or projection grouping.
                sources = sorted(
                    (name for name in wanted if tensors[name].shard == shard),
                    key=lambda name: tensors[name].offset,
                )
                for name, data in _read_ahead(pool, stream, tensors, sources):
                    info = tensors[name]
                    group, offset, _ = layouts[name]
                    try:
                        if name in transforms:
                            data = np.ascontiguousarray(
                                transforms[name](np.ascontiguousarray(data))
                            )
                            if data.nbytes != info.nbytes:
                                raise ValueError(
                                    f"weight transform changed byte count for {name}"
                                )
                        destination_offset = offset
                        if group in conversions:
                            data = convert_storage(data, info.dtype, conversions[group])
                            source_width = (
                                8
                                if info.dtype == "I64"
                                else 2
                                if info.dtype in ("BF16", "F16")
                                else 4
                                if info.dtype == "F32"
                                else 1
                            )
                            target_width = (
                                2
                                if conversions[group] == "bfloat16"
                                else np.dtype(conversions[group]).itemsize
                            )
                            destination_offset = offset // source_width * target_width
                        device._check()
                        device.driver.call(
                            "cuMemcpyHtoD_v2",
                            buffers[group].pointer + destination_offset,
                            ct.c_void_p(data.ctypes.data),
                            data.nbytes,
                        )
                        device.driver.call("cuStreamSynchronize", None)
                    finally:
                        del data
        return MappingProxyType(buffers)
    except BaseException:
        for buffer in buffers.values():
            buffer.release()
        raise


def upload_concatenated(device, tensors, read, groups):
    """Upload native tensors and concatenate declared adjacent projections."""
    weights = {}
    try:
        for name, info in tensors.items():
            weights[name] = upload_bits(device, read(name), DTYPES[info.dtype])
        for destination, names, dtype in groups:
            weights[destination] = upload_bits(
                device, np.concatenate([read(name) for name in names]), dtype
            )
            for name in names:
                weights.pop(name).release()
        return weights
    except BaseException:
        for buffer in weights.values():
            buffer.release()
        raise
