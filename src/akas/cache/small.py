"""GPU-resident copies of small linear/recurrent state."""

from collections import OrderedDict

from akas.cache.transfer import copy_region, write_region


class SmallStateStore:
    """Byte-bounded GPU pool for state that is cheap relative to KV."""

    def __init__(self, executor, layout, capacity_bytes):
        self.device = executor.device
        self.layout = layout
        self.blocks = tuple(layout.small_blocks)
        self.capacity_bytes = int(capacity_bytes)
        self.entries = OrderedDict()
        self.nbytes = 0

    def _cuda(self):
        return self.device.info.get("provider") == "cuda" and hasattr(
            self.device, "empty"
        )

    def put(self, key, payload):
        if key in self.entries or self.capacity_bytes <= 0 or not self.blocks:
            return
        if any(block.name not in payload for block in self.blocks):
            return
        records = {}
        size = 0
        if self._cuda():
            for block in self.blocks:
                value = self.device.empty((1, *block.shape), block.dtype)
                write_region(
                    self.device, value, 0, payload[block.name]
                )
                records[block.name] = value
                size += block.nbytes
        else:
            for block in self.blocks:
                records[block.name] = bytes(payload[block.name])
                size += block.nbytes
        if size > self.capacity_bytes:
            for value in records.values():
                if hasattr(value, "release"):
                    value.release()
            return
        self.entries[key] = records
        self.nbytes += size
        self._evict()

    def restore(self, executor, key, slot):
        records = self.entries.get(key)
        if records is None:
            return False
        self.entries.move_to_end(key)
        for block in self.blocks:
            value = records[block.name]
            destination = executor.batches.states[block.name]
            if hasattr(value, "pointer"):
                copy_region(
                    self.device,
                    value,
                    0,
                    destination,
                    slot * block.nbytes,
                    block.nbytes,
                )
            else:
                write_region(
                    self.device,
                    destination,
                    slot * block.nbytes,
                    value,
                )
        return True

    def _evict(self):
        while self.entries and self.nbytes > self.capacity_bytes:
            _, records = self.entries.popitem(last=False)
            for value in records.values():
                if hasattr(value, "release"):
                    value.release()
            self.nbytes = sum(
                block.nbytes
                for record in self.entries.values()
                for block in self.blocks
            )

    def discard(self, key):
        records = self.entries.pop(key, None)
        if records is None:
            return
        for value in records.values():
            if hasattr(value, "release"):
                value.release()
        self.nbytes = sum(
            block.nbytes for record in self.entries.values() for block in self.blocks
        )

    def close(self):
        for records in self.entries.values():
            for value in records.values():
                if hasattr(value, "release"):
                    value.release()
        self.entries.clear()
        self.nbytes = 0