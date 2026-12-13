"""Contiguous state-buffer region transfers used by checkpoint tiers."""

import ctypes as _ct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from akas.profiling import kv_upload, timed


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
    if source_offset + nbytes > _buffer_nbytes(
        source
    ) or destination_offset + nbytes > _buffer_nbytes(destination):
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


def _regions(block):
    return ((0, block.nbytes),) if block.ranges is None else block.ranges


def clear_sealed_codes(executor, slot, position):
    """Clear the previous occupant's codes in stream order, before slot reuse."""
    from akas.quantization.kv.sealkv.definition import sealed_tokens

    rows = sealed_tokens(position)
    if not rows:
        return
    device = executor.device
    for name, buffer in executor.batches.states.items():
        if not name.endswith((".kc", ".vc")):
            continue
        pool, heads, capacity, width = buffer.shape
        if str(buffer.dtype) != "uint8" or rows > capacity or not 0 <= slot < pool:
            raise ValueError("invalid SealKV code plane")
        stride = capacity * width
        offset = slot * heads * stride
        # Use a single fill for dense slots; otherwise clear only live rows.
        count, size = (
            (1, heads * stride) if rows * 2 >= capacity else (heads, rows * width)
        )
        for head in range(count):
            start = offset + head * stride
            if device.info.get("provider") == "cuda":
                device.driver.call(
                    "cuMemsetD8Async", buffer.pointer + start, 0, size, device.stream
                )
            else:
                write_region(device, buffer, start, bytes(size))


def _clear_gaps(device, buffer, offset, block, stream):
    """Clear omitted storage locally, including any stale seal flags."""
    if block.ranges is None:
        return
    if device.info.get("provider") == "cuda" and block.stored_bytes < block.nbytes // 2:
        # For sparse planes one device-local fill before the scatter avoids
        # dispatching a separate memset for each head and metadata field.
        device.driver.call(
            "cuMemsetD8Async", buffer.pointer + offset, 0, block.nbytes, stream
        )
        return
    cursor = 0
    for start, size in (*block.ranges, (block.nbytes, 0)):
        if start > cursor:
            if device.info.get("provider") == "cuda":
                device.driver.call(
                    "cuMemsetD8Async",
                    buffer.pointer + offset + cursor,
                    0,
                    start - cursor,
                    stream,
                )
            else:
                write_region(device, buffer, offset + cursor, bytes(start - cursor))
        cursor = start + size


def copy_slot(executor, source, destination, layout):
    """Copy a committed prefix while keeping both slots' lifecycle unchanged."""
    if not 0 <= source < executor.capacity or not 0 <= destination < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    if source == destination:
        return
    device = executor.device
    cuda = device.info.get("provider") == "cuda"
    for block in layout.blocks:
        buffer = executor.batches.states[block.name]
        src, dst = source * block.nbytes, destination * block.nbytes
        if max(src, dst) + block.nbytes > _buffer_nbytes(buffer):
            raise ValueError("checkpoint region exceeds its state buffer")
        _clear_gaps(device, buffer, dst, block, getattr(device, "stream", None))
        for start, size in _regions(block):
            if cuda:
                device.driver.call(
                    "cuMemcpyDtoDAsync_v2",
                    buffer.pointer + dst + start,
                    buffer.pointer + src + start,
                    size,
                    device.stream,
                )
            else:
                copy_region(device, buffer, src + start, buffer, dst + start, size)
    if cuda:
        device.synchronize()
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

        values = decode_bfloat16(np.frombuffer(bytes(raw), dtype=np.uint16)).reshape(
            buffer.shape
        )
        device.write(buffer, values)
    else:
        values = np.frombuffer(bytes(raw), dtype=buffer.dtype).reshape(buffer.shape)
        device.write(buffer, values)


def export_slot(executor, layout, slot):
    """Read one slot's state as raw storage bytes."""
    if not 0 <= slot < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    blocks = {}
    device = executor.device
    cuda = device.info.get("provider") == "cuda"
    if cuda:
        device.synchronize()
    for block in layout.blocks:
        buffer = executor.batches.states[block.name]
        offset = slot * block.nbytes
        if offset + block.nbytes > _buffer_nbytes(buffer):
            raise ValueError("checkpoint region exceeds its state buffer")
        if cuda:
            host = np.empty(block.stored_bytes, dtype=np.uint8)
            cursor = 0
            for start, size in _regions(block):
                device.driver.call(
                    "cuMemcpyDtoH_v2",
                    _ct.c_void_p(host.ctypes.data + cursor),
                    buffer.pointer + offset + start,
                    size,
                )
                cursor += size
            blocks[block.name] = host.tobytes()
        else:
            raw = _storage_bytes(buffer)
            blocks[block.name] = b"".join(
                raw[offset + start : offset + start + size]
                for start, size in _regions(block)
            )
    return blocks


def _restore_block(device, buffer, slot, block, data):
    if hasattr(data, "copy_into"):
        data = bytes(data)
    offset = slot * block.nbytes
    if (
        offset + block.nbytes > _buffer_nbytes(buffer)
        or len(data) != block.stored_bytes
    ):
        raise ValueError(f"state block {block.name} has an invalid size")
    if block.ranges is None:
        write_region(device, buffer, offset, data)
        return
    _clear_gaps(device, buffer, offset, block, getattr(device, "stream", None))
    cursor = 0
    cuda = device.info.get("provider") == "cuda"
    if cuda:
        device.synchronize()
        host = np.frombuffer(data, dtype=np.uint8)
    else:
        host = memoryview(data)
    for start, size in block.ranges:
        if cuda:
            device.driver.call(
                "cuMemcpyHtoD_v2",
                buffer.pointer + offset + start,
                _ct.c_void_p(host.ctypes.data + cursor),
                size,
            )
        else:
            write_region(device, buffer, offset + start, host[cursor : cursor + size])
        cursor += size
    if cuda and cursor:
        device.driver.call("cuStreamSynchronize", None)


def restore_slot(executor, layout, slot, payload, *, blocks=None):
    """Restore one slot's state from raw storage bytes."""
    if not 0 <= slot < executor.capacity:
        raise ValueError("invalid checkpoint slot")
    selected = None if blocks is None else set(blocks)
    for block in layout.blocks:
        if selected is not None and block.name not in selected:
            continue
        _restore_block(
            executor.device,
            executor.batches.states[block.name],
            slot,
            block,
            payload[block.name],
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
            device.driver.call("cuMemAllocHost_v2", _ct.byref(pointer), self.nbytes)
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
            self.owned[slot] = PinnedAllocation(self.device, self.sizes.get(slot, 0))
        return self.owned[slot]

    def reserve(self):
        if not self.synchronous:
            for slot, size in self.sizes.items():
                arena = self._arena(slot)
                if arena.nbytes < size:
                    raise ValueError("layer restore arena is too small")
                self.staging[slot] = arena

    def stage(self, group, items):
        """Run on a host worker. No CUDA calls or device ownership here."""
        offsets = {slot: (group % 2) * (size // 2) for slot, size in self.sizes.items()}
        ready = []
        for slot, block, payload in items:
            arena = self.staging[slot]
            offset = offsets[slot]
            end = offset + block.stored_bytes
            if len(payload) != block.stored_bytes or end > (group % 2 + 1) * (
                self.sizes[slot] // 2
            ):
                raise ValueError("invalid layer restore range")
            if hasattr(payload, "copy_into"):
                payload.copy_into(arena._array[offset:end])
            else:
                arena._array[offset:end] = np.frombuffer(payload, dtype=np.uint8)
            offsets[slot] = end
            ready.append((slot, block, offset))
        return ready

    def prepare(self, group, items, pool):
        if self.synchronous:
            return items
        if group >= 2:
            self.device.driver.call("cuEventSynchronize", self.events[group - 2])
        return pool.submit(self.stage, group, items)

    def issue(self, layer, items):
        if self.synchronous:
            for slot, block, payload in items:
                _restore_block(
                    self.device,
                    self.executor_states[block.name],
                    slot,
                    block,
                    payload,
                )
            self.events[layer] = None
            return
        ready = items.result()
        with kv_upload(self.stream):
            self._upload(ready)
        event = _ct.c_void_p()
        self.device.driver.call("cuEventCreate", _ct.byref(event), 2)
        self.device.driver.call("cuEventRecord", event, self.stream)
        self.events[layer] = event

    def _upload(self, ready):
        for slot, block, offset in ready:
            arena = self.staging[slot]
            buffer = self.executor_states[block.name]
            base = slot * block.nbytes
            if base + block.nbytes > _buffer_nbytes(buffer):
                raise ValueError("checkpoint region exceeds its state buffer")
            _clear_gaps(self.device, buffer, base, block, self.stream)
            for start, size in _regions(block):
                self.device.driver.call(
                    "cuMemcpyHtoDAsync_v2",
                    buffer.pointer + base + start,
                    _ct.c_void_p(arena.pointer + offset),
                    size,
                    self.stream,
                )
                offset += size

    def wait(self, layer):
        event = self.events.get(layer)
        if event is not None:
            self.device.driver.call("cuStreamWaitEvent", self.device.stream, event, 0)

    def close(self):
        # Also drain partially submitted groups if a copy failed before
        # the group's completion event could be recorded.
        if self.stream is not None:
            self.device.driver.call("cuStreamSynchronize", self.stream)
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


class LayerRestorePlan:
    """Choose and schedule a restore for one physical forward, after batching."""

    def __init__(self, executor, slots, streams, lengths):
        self.executor = executor
        self.device = executor.device
        self.layers = {}
        self.pending = {s: streams[s] for s in slots if s in streams}
        self.rows = [
            (int(executor.positions[s]), int(q)) for s, q in zip(slots, lengths)
        ]
        self.group_layers = 1
        for slot, pending in self.pending.items():
            checkpoint, layout = pending.checkpoint, pending.layout
            self.group_layers = max(
                self.group_layers, int(getattr(pending, "group_layers", 1))
            )
            for layer, blocks in layout.kv_layers().items():
                for block in blocks:
                    self.layers.setdefault(layer, []).append(
                        (slot, block, checkpoint.payload[block.name])
                    )
        self.context = None

    def _uses(self, forward):
        wanted = {block.name for items in self.layers.values() for _, block, _ in items}
        uses = {}
        for index, call in enumerate(forward.definition.calls):
            for name in (*call.arguments, *call.bindings.values()):
                owner = forward.definition.storage_owner(name)
                if owner in wanted and owner not in uses:
                    uses[owner] = index
        return uses

    def _groups(self, forward):
        uses = self._uses(forward)
        first_use = {}
        for layer, items in self.layers.items():
            indices = [uses[block.name] for _, block, _ in items if block.name in uses]
            if indices:
                first_use[layer] = min(indices)
        if len(first_use) != len(self.layers):
            return {}
        boundaries = {}
        ordered = sorted(first_use, key=first_use.get)
        for start in range(0, len(ordered), self.group_layers):
            group = ordered[start : start + self.group_layers]
            boundary = min(first_use[layer] for layer in group)
            for layer in group:
                boundaries.setdefault(boundary, []).extend(self.layers[layer])
        return boundaries

    def _select(self, groups):
        config = next(iter(self.pending.values())).config
        sizes = {slot: 0 for slot in self.pending}
        costs = []
        for items in groups:
            current = dict.fromkeys(sizes, 0)
            for slot, block, _ in items:
                current[slot] += block.stored_bytes
            for slot, size in current.items():
                sizes[slot] = max(sizes[slot], 2 * size)
            costs.append(
                (
                    sum(current.values()),
                    sum(
                        block.stored_bytes
                        for slot, block, payload in items
                        if self.pending[slot].tier == "ssd"
                        and (
                            isinstance(payload, memoryview)
                            or getattr(payload, "mapped", False)
                        )
                    ),
                )
            )
        total = sum(x for x, _ in costs)
        ranges = sum(len(_regions(b)) for items in groups for _, b, _ in items)
        use = bool(groups) and self.device.info.get("provider") == "cuda"
        prediction = {}
        if config is not None and groups:
            use = use and (
                total >= config.streaming_min_kv_bytes
                and max(q for _, q in self.rows) >= config.streaming_min_suffix
            )
            if config.streaming_cost is not None:
                prediction = config.streaming_cost.estimate(
                    costs, self.rows, ssd_bandwidth=config.ssd_bandwidth, ranges=ranges
                )
                use = use and prediction["worth_streaming"]
        self.executor.last_restore = dict(
            **prediction,
            streamed=use,
            groups=len(groups),
            kv_bytes=total,
            upload_ranges=ranges,
            batch=len(self.rows),
            pinned_bytes=sum(sizes.values()) if use else 0,
        )
        return sizes if use else None

    @timed("deferred_restore_and_submit")
    def run(self, forward):
        boundaries = self._groups(forward)
        groups = list(boundaries.values())
        sizes = self._select(groups)
        if sizes:
            try:
                staging = {
                    s: p.allocate(s, sizes[s]) if p.allocate else p.staging
                    for s, p in self.pending.items()
                }
                self.context = AsyncTransferContext(self.executor, staging, sizes)
                self.context.reserve()
            except (MemoryError, RuntimeError, OSError):
                # No copies or forward launches have started. Restore directly
                # if page-lock limits prevent reserving both buffers.
                self.executor.last_restore.update(
                    streamed=False, pinned_bytes=0, fallback="staging unavailable"
                )
                sizes = None
        if not sizes:
            for slot, pending in self.pending.items():
                names = [
                    b.name
                    for layer in pending.layout.kv_layers().values()
                    for b in layer
                ]
                self._bulk(slot, pending, names)
            forward.run()
            return
        context = self.context
        indices = {point: i for i, point in enumerate(boundaries)}
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="akas-kv") as pool:
            ready = {}

            def prepare(i=0):
                ready[i] = context.prepare(i, groups[i], pool)

            def before(point):
                i = indices[point]
                context.issue(i, ready.pop(i))
                context.wait(i)
                if i + 1 < len(groups):
                    prepare(i + 1)

            forward.submit_scheduled(dict.fromkeys(boundaries, before), prepare=prepare)

    @timed("bulk_kv_restore")
    def _bulk(self, slot, pending, names):
        restore_slot(
            self.executor,
            pending.layout,
            slot,
            pending.checkpoint.payload,
            blocks=names,
        )

    def close(self):
        if self.context is not None:
            self.context.close()
            self.context = None
        self.device.synchronize()
