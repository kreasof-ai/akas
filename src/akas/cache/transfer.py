"""Contiguous state-buffer region transfers used by checkpoint tiers."""

import ctypes as _ct

import numpy as np


def _cuda_transfer_bindings(device):
    """Bind async/pinned entry points for older installed Tensor wheels."""
    lib = getattr(getattr(device, "driver", None), "lib", None)
    if lib is None:
        return
    signatures = {
        "cuMemAllocHost_v2": [_ct.POINTER(_ct.c_void_p), _ct.c_size_t],
        "cuMemFreeHost": [_ct.c_void_p],
        "cuMemcpyHtoDAsync_v2": [
            _ct.c_uint64,
            _ct.c_void_p,
            _ct.c_size_t,
            _ct.c_void_p,
        ],
        "cuMemcpyDtoHAsync_v2": [
            _ct.c_void_p,
            _ct.c_uint64,
            _ct.c_size_t,
            _ct.c_void_p,
        ],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, name, None)
        if function is not None:
            function.argtypes = arguments
            function.restype = _ct.c_int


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


def restore_slot(executor, layout, slot, payload, *, blocks=None):
    """Restore one slot's state from raw storage bytes."""
    if not 0 <= slot < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    selected = None if blocks is None else set(blocks)
    for block in layout.blocks:
        if selected is not None and block.name not in selected:
            continue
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


class PinnedAllocation:
    """Page-locked host staging owned until the associated event completes."""

    def __init__(self, device, nbytes):
        if nbytes < 0:
            raise ValueError("invalid pinned allocation")
        _cuda_transfer_bindings(device)
        self.device = device
        self.nbytes = int(nbytes)
        self.pointer = None
        self._array = None
        if self.nbytes:
            pointer = _ct.c_void_p()
            device.driver.call(
                "cuMemAllocHost_v2", _ct.byref(pointer), self.nbytes
            )
            self.pointer = pointer.value
            self._array = np.ctypeslib.as_array(
                _ct.cast(pointer, _ct.POINTER(_ct.c_ubyte)),
                shape=(self.nbytes,),
            )

    def write(self, data):
        if isinstance(data, (bytes, bytearray, memoryview)):
            data = np.frombuffer(data, dtype=np.uint8)
        else:
            data = np.ascontiguousarray(data, dtype=np.uint8)
        if data.nbytes > self.nbytes:
            raise ValueError("pinned allocation is too small")
        self._array[: data.nbytes] = data

    def close(self):
        if self.pointer is not None:
            self.device.driver.call("cuMemFreeHost", _ct.c_void_p(self.pointer))
            self.pointer = None
            self._array = None


class AsyncTransferContext:
    """Shared pinned arenas and one transfer stream for layer restores."""

    def __init__(self, executor, staging, sizes, *, synchronous=False):
        self.device = executor.device
        self.executor_states = executor.batches.states
        self.staging = staging or {}
        self.sizes = sizes
        self.synchronous = synchronous or self.device.info.get("provider") != "cuda"
        self.owned = {}
        self.offsets = {}
        self.stream = None
        self.events = {}
        if not self.synchronous:
            _cuda_transfer_bindings(self.device)
            stream = _ct.c_void_p()
            self.device.driver.call("cuStreamCreate", _ct.byref(stream), 1)
            self.stream = stream

    def _arena(self, slot):
        arena = self.staging.get(slot)
        if arena is not None:
            return arena
        if slot not in self.owned:
            self.owned[slot] = PinnedAllocation(
                self.device, self.sizes.get(slot, 0)
            )
        return self.owned[slot]

    def issue(self, layer, items):
        if self.synchronous:
            for slot, block, payload in items:
                write_region(
                    self.device,
                    self.executor_states[block.name],
                    slot * block.nbytes,
                    payload,
                )
            self.events[layer] = None
            return
        for slot, block, payload in items:
            arena = self._arena(slot)
            offset = self.offsets.get(slot, 0)
            if offset + block.nbytes > arena.nbytes:
                raise ValueError("layer restore arena is too small")
            arena._array[offset : offset + block.nbytes] = (
                np.frombuffer(payload, dtype=np.uint8)
                if isinstance(payload, (bytes, bytearray, memoryview))
                else np.ascontiguousarray(payload, dtype=np.uint8)
            )
            buffer = self.executor_states[block.name]
            self.device.driver.call(
                "cuMemcpyHtoDAsync_v2",
                buffer.pointer + slot * block.nbytes,
                _ct.c_void_p(arena.pointer + offset),
                block.nbytes,
                self.stream,
            )
            self.offsets[slot] = offset + block.nbytes
        event = _ct.c_void_p()
        self.device.driver.call("cuEventCreate", _ct.byref(event), 2)
        self.device.driver.call("cuEventRecord", event, self.stream)
        self.events[layer] = event

    def wait(self, layer):
        event = self.events.get(layer)
        if event is not None:
            self.device.driver.call(
                "cuStreamWaitEvent", self.device.stream, event, 0
            )

    def close(self):
        for event in self.events.values():
            if event is not None:
                self.device.driver.call("cuEventSynchronize", event)
                self.device.driver.call("cuEventDestroy_v2", event)
        self.events.clear()
        if self.stream is not None:
            self.device.driver.call("cuStreamDestroy_v2", self.stream)
            self.stream = None
        for arena in self.owned.values():
            arena.close()
        self.owned.clear()
        self.offsets.clear()


class LayerRestorePlan:
    """Bounded one-layer-ahead KV restore interleaved with forward execution."""

    def __init__(self, executor, slots, streams):
        self.executor = executor
        self.device = executor.device
        self.layers = {}
        self.staging = {}
        self.sizes = {}
        self.group_layers = 1
        for slot in slots:
            pending = streams.get(slot)
            if pending is None:
                continue
            checkpoint, layout = pending.checkpoint, pending.layout
            self.group_layers = max(
                self.group_layers, int(getattr(pending, "group_layers", 1))
            )
            self.staging[slot] = pending.staging
            self.sizes[slot] = sum(
                block.nbytes
                for blocks in layout.kv_layers().values()
                for block in blocks
            )
            for layer, blocks in layout.kv_layers().items():
                for block in blocks:
                    self.layers.setdefault(layer, []).append(
                        (slot, block, checkpoint.payload[block.name])
                    )
        self.issued = set()
        self.context = None

    def _uses(self, forward):
        wanted = {
            block.name
            for items in self.layers.values()
            for _, block, _ in items
        }
        uses = {}
        for index, call in enumerate(forward.definition.calls):
            for name in (*call.arguments, *call.bindings.values()):
                owner = forward.definition.storage_owner(name)
                if owner in wanted and owner not in uses:
                    uses[owner] = index
        return uses

    def _issue(self, layer):
        if layer in self.issued:
            return
        self.issued.add(layer)
        if self.context is None:
            self.context = AsyncTransferContext(
                self.executor, self.staging, self.sizes
            )
        self.context.issue(layer, self.layers[layer])

    def _wait(self, layer):
        if self.context is not None:
            self.context.wait(layer)

    def run(self, forward):
        if not self.layers:
            forward.run()
            return
        uses = self._uses(forward)
        first_use = {}
        for layer, items in self.layers.items():
            indices = [
                uses[block.name]
                for _, block, _ in items
                if block.name in uses
            ]
            if indices:
                first_use[layer] = min(indices)
        boundaries = {}
        ordered = sorted(first_use, key=first_use.get)
        for start in range(0, len(ordered), self.group_layers):
            group = ordered[start : start + self.group_layers]
            boundary = min(first_use[layer] for layer in group)
            boundaries.setdefault(boundary, []).extend(group)
        points = sorted(boundaries)
        if not points:
            for layer in self.layers:
                self._issue(layer)
            forward.run()
            self._finish()
            return
        following = {
            point: points[index + 1]
            for index, point in enumerate(points[:-1])
        }

        def before(index):
            for layer in boundaries.get(index, ()):
                self._wait(layer)
            if index in following:
                self._issue_many(boundaries[following[index]])

        forward.submit_scheduled(
            {point: before for point in points},
            prepare=lambda: self._issue_many(boundaries[points[0]]),
        )
        for layer in self.layers:
            self._issue(layer)
        self._finish()

    def _issue_many(self, layers):
        for layer in layers:
            self._issue(layer)

    def _finish(self):
        if self.context is not None:
            self.context.close()
            self.context = None
        self.device.synchronize()

    def close(self):
        self._finish()