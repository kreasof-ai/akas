"""Bit-preserving checkpoint transfers with cleanup on partial failure."""

import ctypes as ct
import mmap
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

                    validate_layout(
                        info.shape, encoding=info.type, layout=layouts[name]
                    )
                    if layouts[name] != "raw":
                        raw = repack_host(raw, target=layouts[name])
                if info.type in (0, 1):
                    raw = raw.view(np.float32 if info.type == 0 else np.float16)
                elif device.info["provider"] == "webgpu":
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


def upload_shards(
    device, tensors, wanted, layouts, *, conversions=None, transforms=None
):
    """Map one shard at a time and copy bytes into declared grouped layouts.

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
        for shard in sorted({tensors[name].shard for name in wanted}):
            with (
                shard.open("rb") as stream,
                mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
            ):
                # Preserve logical destinations while visiting file pages in
                # physical order, independent of expert or projection grouping.
                sources = sorted(
                    (name for name in wanted if tensors[name].shard == shard),
                    key=lambda name: tensors[name].offset,
                )
                for name in sources:
                    info = tensors[name]
                    group, offset, _ = layouts[name]
                    view = np.frombuffer(
                        mapped, dtype="uint8", count=info.nbytes, offset=info.offset
                    )
                    try:
                        # Fault file-backed pages into ordinary host storage before
                        # CUDA pins them for DMA. Direct copies from cold mappings
                        # can serialize storage faults inside the driver.
                        data = view.copy() if group not in conversions else view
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
                            data = convert_storage(
                                view.copy(), info.dtype, conversions[group]
                            )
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
                        del view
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
