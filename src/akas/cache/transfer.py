"""Contiguous state-buffer region transfers used by checkpoint tiers."""

import ctypes as _ct

import numpy as np


def _buffer_nbytes(buffer):
    nbytes = getattr(buffer, "nbytes", None)
    if nbytes is not None:
        return int(nbytes)
    count = 1
    for extent in buffer.shape:
        count *= int(extent)
    dtype = str(buffer.dtype)
    return count * (2 if dtype == "bfloat16" else np.dtype(dtype).itemsize)


def _storage_bytes(buffer):
    raw = getattr(buffer, "to_bytes", None)
    if raw is not None:
        return raw()
    return buffer.to_numpy().tobytes()


def read_region(device, buffer, offset, nbytes):
    """Read a contiguous byte range from a device buffer."""
    if offset < 0 or nbytes < 0 or offset + nbytes > _buffer_nbytes(buffer):
        raise ValueError("checkpoint region exceeds its state buffer")
    if device.info.get("provider") == "cuda":
        host = np.empty(nbytes, dtype=np.uint8)
        device.synchronize()
        device.driver.call(
            "cuMemcpyDtoH_v2",
            _ct.c_void_p(host.ctypes.data),
            buffer.pointer + offset,
            nbytes,
        )
        return host.tobytes()
    return _storage_bytes(buffer)[offset : offset + nbytes]


def copy_region(device, source, source_offset, destination, destination_offset, nbytes):
    """Copy one byte range, using device-to-device DMA when available."""
    if source_offset < 0 or destination_offset < 0 or nbytes < 0:
        raise ValueError("invalid checkpoint region")
    if (
        source_offset + nbytes > _buffer_nbytes(source)
        or destination_offset + nbytes > _buffer_nbytes(destination)
    ):
        raise ValueError("checkpoint region exceeds its state buffer")
    if device.info.get("provider") == "cuda":
        device.driver.call(
            "cuMemcpyDtoDAsync_v2",
            destination.pointer + destination_offset,
            source.pointer + source_offset,
            nbytes,
            device.stream,
        )
        device.synchronize()
        return
    data = read_region(device, source, source_offset, nbytes)
    write_region(device, destination, destination_offset, data)


def copy_slot(executor, source, destination, layout):
    """Copy a complete slot while keeping both slots' lifecycle unchanged."""
    if not 0 <= source < executor.capacity or not 0 <= destination < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    for block in layout.blocks:
        source_buffer = executor.batches.states[block.name]
        destination_buffer = executor.batches.states[block.name]
        copy_region(
            executor.device,
            source_buffer,
            source * block.nbytes,
            destination_buffer,
            destination * block.nbytes,
            block.nbytes,
        )
    executor.positions[destination] = executor.positions[source]


def write_region(device, buffer, offset, data):
    """Write a contiguous byte range into a device buffer."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        data = np.frombuffer(data, dtype=np.uint8)
    else:
        data = np.ascontiguousarray(data, dtype=np.uint8)
    if offset < 0 or offset + data.nbytes > _buffer_nbytes(buffer):
        raise ValueError("checkpoint region exceeds its state buffer")
    if device.info.get("provider") == "cuda":
        device.synchronize()
        device.driver.call(
            "cuMemcpyHtoD_v2",
            buffer.pointer + offset,
            _ct.c_void_p(data.ctypes.data),
            data.nbytes,
        )
        device.driver.call("cuStreamSynchronize", None)
        return
    raw = bytearray(_storage_bytes(buffer))
    raw[offset : offset + data.nbytes] = data.tobytes()
    if str(buffer.dtype) == "bfloat16":
        from tensor.runtime.dtypes import decode_bfloat16

        values = decode_bfloat16(
            np.frombuffer(bytes(raw), dtype=np.uint16)
        ).reshape(buffer.shape)
        device.write(buffer, values)
    else:
        values = np.frombuffer(bytes(raw), dtype=buffer.dtype).reshape(buffer.shape)
        device.write(buffer, values)


def export_slot(executor, layout, slot):
    """Read one slot's state as raw storage bytes."""
    if not 0 <= slot < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    blocks = {}
    for block in layout.blocks:
        buffer = executor.batches.states[block.name]
        offset = slot * block.nbytes
        blocks[block.name] = read_region(
            executor.device, buffer, offset, block.nbytes
        )
    return blocks


def restore_slot(executor, layout, slot, payload):
    """Restore one slot's state from raw storage bytes."""
    if not 0 <= slot < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    for block in layout.blocks:
        data = payload[block.name]
        if len(data) != block.nbytes:
            raise ValueError(f"state block {block.name} has an invalid size")
        buffer = executor.batches.states[block.name]
        write_region(
            executor.device,
            buffer,
            slot * block.nbytes,
            data,
        )