"""Byte-bounded RAM and SSD checkpoint backends."""

from collections import OrderedDict
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import threading

from akas.cache.checkpoint import TOKENS_FIELD, checkpoint_from_serialized


MAGIC = b"AKAS-C\x01\x00"
HEADER = struct.Struct(">8sQ")


def _expired(deadline):
    import time

    return deadline is not None and time.monotonic() >= deadline


def _check_deadline(deadline):
    if _expired(deadline):
        raise TimeoutError("cache backend deadline expired")


class RamBackend:
    """In-memory checkpoint store with explicit eviction callbacks."""

    def __init__(self, capacity_bytes, *, on_evict=None, score=None):
        if type(capacity_bytes) is not int or capacity_bytes < 0:
            raise ValueError("RAM cache capacity must be nonnegative")
        self.capacity_bytes = capacity_bytes
        self.on_evict = on_evict
        self.score = score or (lambda key, checkpoint: 0.0)
        self.entries = OrderedDict()
        self.nbytes = 0
        self.closed = False
        self._lock = threading.RLock()

    def _check(self):
        if self.closed:
            raise RuntimeError("cache backend is closed")

    def get(self, key, deadline=None):
        self._check()
        _check_deadline(deadline)
        with self._lock:
            checkpoint = self.entries.get(key)
            if checkpoint is None:
                return None
            self.entries.move_to_end(key)
            checkpoint.touch()
            return checkpoint

    def peek(self, key):
        self._check()
        with self._lock:
            return self.entries.get(key)

    def put(self, key, checkpoint, deadline=None):
        self._check()
        _check_deadline(deadline)
        with self._lock:
            if key in self.entries:
                self.nbytes -= self.entries.pop(key).nbytes
            self.entries[key] = checkpoint
            self.nbytes += checkpoint.nbytes
            self.entries.move_to_end(key)
            self._evict()
            return True

    def _evict(self):
        while self.entries and self.nbytes > self.capacity_bytes:
            position, key = min(
                enumerate(self.entries),
                key=lambda item: (
                    self.score(item[1], self.entries[item[1]]),
                    item[0],
                ),
            )
            del position
            checkpoint = self.entries.pop(key)
            self.nbytes -= checkpoint.nbytes
            if self.on_evict is not None:
                self.on_evict(key, checkpoint)

    def discard(self, key):
        self._check()
        with self._lock:
            checkpoint = self.entries.pop(key, None)
            if checkpoint is not None:
                self.nbytes -= checkpoint.nbytes

    def __len__(self):
        return len(self.entries)

    def __contains__(self, key):
        return key in self.entries

    def close(self):
        self.closed = True
        with self._lock:
            self.entries.clear()
            self.nbytes = 0


class SSDBackend:
    """Atomic file-per-checkpoint SSD tier with an in-memory index."""

    def __init__(
        self,
        directory,
        capacity_bytes,
        *,
        on_evict=None,
        score=None,
        write_through=False,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if type(capacity_bytes) is not int or capacity_bytes < 0:
            raise ValueError("SSD cache capacity must be nonnegative")
        self.capacity_bytes = capacity_bytes
        self.on_evict = on_evict
        self.score = score or (lambda key, checkpoint: 0.0)
        self.write_through = write_through
        self.entries = OrderedDict()
        self.nbytes = 0
        self.closed = False
        self._lock = threading.RLock()

    def _check(self):
        if self.closed:
            raise RuntimeError("cache backend is closed")

    def _path(self, key):
        digest = hashlib.sha256(key.token().encode()).hexdigest()
        return self.directory / f"{digest}.akc"

    @staticmethod
    def _encode(checkpoint):
        records = [TOKENS_FIELD] + sorted(
            set(checkpoint.payload) - {TOKENS_FIELD}
        )
        manifest = dict(checkpoint.manifest)
        manifest["records"] = [
            dict(name=name, nbytes=len(checkpoint.payload[name]))
            for name in records
        ]
        encoded = json.dumps(
            manifest, sort_keys=True, separators=(",", ":")
        ).encode()
        payload = b"".join(checkpoint.payload[name] for name in records)
        return HEADER.pack(MAGIC, len(encoded)) + encoded + payload

    @staticmethod
    def _decode(data):
        if len(data) < HEADER.size or data[:8] != MAGIC:
            raise ValueError("invalid checkpoint file")
        _, size = HEADER.unpack(data[: HEADER.size])
        manifest = json.loads(bytes(data[HEADER.size : HEADER.size + size]))
        records = manifest["records"]
        offset = HEADER.size + size
        payload = {}
        for record in records:
            length = int(record["nbytes"])
            if length < 0 or record["name"] in payload:
                raise ValueError("invalid checkpoint record")
            payload[record["name"]] = data[offset : offset + length]
            offset += length
        if offset != len(data):
            raise ValueError("checkpoint file has trailing or missing data")
        return checkpoint_from_serialized(manifest, payload)

    @classmethod
    def _map(cls, path):
        # Only touch the header and token index at admission. Views retain
        # the inode even if eviction unlinks the path during a queued restore.
        with path.open("rb") as file:
            data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        return cls._decode(memoryview(data))

    def scan(self, *, mapped=False):
        """Recover committed checkpoints after a process restart."""
        self._check()
        self.entries.clear()
        self.nbytes = 0
        recovered = []
        for path in sorted(self.directory.glob("*.akc")):
            try:
                checkpoint = self._map(path) if mapped else self._decode(path.read_bytes())
                key = checkpoint.key
                if path != self._path(key):
                    raise ValueError("checkpoint filename does not match its key")
                self.entries[key] = (path, path.stat().st_size)
                self.nbytes += path.stat().st_size
                recovered.append(checkpoint)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
        self._evict()
        return recovered

    def get(self, key, deadline=None, *, mapped=False):
        self._check()
        _check_deadline(deadline)
        with self._lock:
            entry = self.entries.get(key)
            if entry is None:
                return None
            path = entry[0]
            self.entries.move_to_end(key)
        try:
            checkpoint = self._map(path) if mapped else self._decode(path.read_bytes())
            if checkpoint.key != key:
                raise ValueError("checkpoint identity mismatch")
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            self.discard(key)
            return None
        checkpoint.touch()
        return checkpoint

    def peek(self, key):
        self._check()
        return key in self.entries

    def put(self, key, checkpoint, deadline=None):
        self._check()
        _check_deadline(deadline)
        data = self._encode(checkpoint)
        path = self._path(key)
        temporary = path.with_suffix(
            f".tmp-{os.getpid()}-{threading.get_ident()}"
        )
        with self._lock:
            try:
                with temporary.open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
                previous = self.entries.pop(key, None)
                if previous is not None:
                    self.nbytes -= previous[1]
                self.entries[key] = (path, len(data))
                self.nbytes += len(data)
                self._evict()
                return True
            finally:
                temporary.unlink(missing_ok=True)

    def _evict(self):
        while self.entries and self.nbytes > self.capacity_bytes:
            _, key = min(
                enumerate(self.entries),
                key=lambda item: (
                    self.score(item[1], None),
                    item[0],
                ),
            )
            self._remove(key)

    def _remove(self, key):
        entry = self.entries.pop(key, None)
        if entry is None:
            return
        self.nbytes -= entry[1]
        try:
            entry[0].unlink()
        except FileNotFoundError:
            pass
        if self.on_evict is not None:
            self.on_evict(key, None)

    def discard(self, key):
        self._check()
        with self._lock:
            self._remove(key)

    def __len__(self):
        return len(self.entries)

    def __contains__(self, key):
        return key in self.entries

    def close(self):
        self.closed = True
        with self._lock:
            self.entries.clear()
            self.nbytes = 0
