"""Byte-bounded RAM and SSD checkpoint backends."""

from collections import Counter, OrderedDict
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import threading

from akas.cache.checkpoint import TOKENS_FIELD, checkpoint_from_serialized
from akas.cache.segments import intern
from akas.profiling import timed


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
        self.score = score
        self.entries = OrderedDict()
        self._resident = {}
        self._refs = Counter()
        self.nbytes = 0
        self.closed = False
        self._lock = threading.RLock()

    def _check(self):
        if self.closed:
            raise RuntimeError("cache backend is closed")

    @timed("ram_get")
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

    def touch(self, key):
        with self._lock:
            if key in self.entries:
                self.entries.move_to_end(key)

    def put(self, key, checkpoint, deadline=None):
        self._check()
        _check_deadline(deadline)
        with self._lock:
            if checkpoint.nbytes > self.capacity_bytes:
                if self.on_evict is not None:
                    self.on_evict(key, checkpoint)
                return False
            checkpoint = intern(checkpoint, self._resident)
            if key in self.entries:
                self._pop(key)
            self.entries[key] = checkpoint
            self.nbytes += checkpoint.private_bytes
            for segment in checkpoint.segments:
                if not self._refs[segment.identity]:
                    self._resident[segment.identity] = segment
                    self.nbytes += segment.size
                self._refs[segment.identity] += 1
            self._evict()
            return key in self.entries

    def _pop(self, key):
        checkpoint = self.entries.pop(key)
        self.nbytes -= checkpoint.private_bytes
        for segment in checkpoint.segments:
            self._refs[segment.identity] -= 1
            if not self._refs[segment.identity]:
                del self._refs[segment.identity], self._resident[segment.identity]
                self.nbytes -= segment.size
        return checkpoint

    @timed("ram_evict")
    def _evict(self):
        while self.entries and self.nbytes > self.capacity_bytes:
            key = (
                next(iter(self.entries))
                if self.score is None
                else min(self.entries, key=lambda k: self.score(k, self.entries[k]))
            )
            checkpoint = self._pop(key)
            if self.on_evict is not None:
                self.on_evict(key, checkpoint)

    def discard(self, key):
        self._check()
        with self._lock:
            if key in self.entries:
                self._pop(key)

    def __len__(self):
        return len(self.entries)

    def __contains__(self, key):
        return key in self.entries

    def close(self):
        self.closed = True
        with self._lock:
            self.entries.clear()
            self._resident.clear()
            self._refs.clear()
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
        self.score = score
        self.write_through = write_through
        self.entries = OrderedDict()
        self._refs = Counter()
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
        data = checkpoint.private_payload()
        records = sorted(data, key=lambda name: (name != TOKENS_FIELD, name))
        manifest = dict(checkpoint.manifest)
        manifest["records"] = [
            dict(name=name, nbytes=len(data[name])) for name in records
        ]
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        payload = b"".join(data[name] for name in records)
        return HEADER.pack(MAGIC, len(encoded)) + encoded + payload

    @staticmethod
    def _decode(data, read_segment=None, segment_cache=None):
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
        return checkpoint_from_serialized(
            manifest, payload, read_segment=read_segment, segment_cache=segment_cache
        )

    @staticmethod
    def _map(path):
        # Only touch the header and token index at admission. Views retain
        # the inode even if eviction unlinks the path during a queued restore.
        with path.open("rb") as file:
            data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        return memoryview(data)

    def _load(self, path, mapped, segment_cache=None):
        read = self._map if mapped else Path.read_bytes
        return self._decode(
            read(path),
            lambda identity: read(self.directory / f"{identity}.akv"),
            segment_cache,
        )

    def _register(self, key, path, size, segments):
        extents = tuple((s.identity, s.size) for s in segments)
        self.nbytes += size
        for identity, length in extents:
            if not self._refs[identity]:
                self.nbytes += length
            self._refs[identity] += 1
        if key in self.entries:
            self._release(self.entries.pop(key))
        self.entries[key] = (path, size, extents)

    def _release(self, entry):
        self.nbytes -= entry[1]
        for identity, length in entry[2]:
            self._refs[identity] -= 1
            if not self._refs[identity]:
                del self._refs[identity]
                self.nbytes -= length
                (self.directory / f"{identity}.akv").unlink(missing_ok=True)

    def touch(self, key):
        with self._lock:
            if key in self.entries:
                self.entries.move_to_end(key)

    def scan(self, *, mapped=False):
        """Recover committed checkpoints after a process restart."""
        self._check()
        self.entries.clear()
        self._refs.clear()
        self.nbytes = 0
        recovered = []
        # One mapping and set of physical spans per immutable extent across
        # this scan, even if dozens of later manifests reference it.
        segment_cache = {}
        for path in sorted(
            self.directory.glob("*.akc"), key=lambda p: p.stat().st_mtime_ns
        ):
            try:
                checkpoint = self._load(path, mapped, segment_cache)
                key = checkpoint.key
                if path != self._path(key):
                    raise ValueError("checkpoint filename does not match its key")
                self._register(key, path, path.stat().st_size, checkpoint.segments)
                recovered.append(checkpoint)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        self._evict()
        return [
            checkpoint for checkpoint in recovered if checkpoint.key in self.entries
        ]

    @timed("ssd_get")
    def get(self, key, deadline=None, *, mapped=False, refresh=True):
        self._check()
        _check_deadline(deadline)
        with self._lock:
            entry = self.entries.get(key)
            if entry is None:
                return None
            path = entry[0]
            if refresh:
                self.entries.move_to_end(key)
        try:
            checkpoint = self._load(path, mapped)
            if checkpoint.key != key:
                raise ValueError("checkpoint identity mismatch")
        except (OSError, ValueError, KeyError, TypeError):
            self.discard(key)
            return None
        checkpoint.touch()
        return checkpoint

    def peek(self, key):
        self._check()
        return key in self.entries

    @staticmethod
    def _write(path, data):
        temporary = path.with_suffix(f".tmp-{os.getpid()}-{threading.get_ident()}")
        try:
            with temporary.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @timed("ssd_put")
    def put(self, key, checkpoint, deadline=None):
        self._check()
        _check_deadline(deadline)
        if checkpoint.nbytes > self.capacity_bytes:
            return False
        data = self._encode(checkpoint)
        if len(data) + sum(s.size for s in checkpoint.segments) > self.capacity_bytes:
            return False
        path = self._path(key)
        with self._lock:
            created = []
            try:
                for segment in checkpoint.segments:
                    if not self._refs[segment.identity]:
                        extent = self.directory / f"{segment.identity}.akv"
                        self._write(extent, segment.raw)
                        created.append(extent)
                self._write(path, data)
            except BaseException:
                for extent in created:
                    extent.unlink(missing_ok=True)
                raise
            self._register(key, path, len(data), checkpoint.segments)
            self._evict()
            return key in self.entries

    @timed("ssd_evict")
    def _evict(self):
        while self.entries and self.nbytes > self.capacity_bytes:
            key = (
                next(iter(self.entries))
                if self.score is None
                else min(self.entries, key=lambda k: self.score(k, None))
            )
            self._remove(key)

    def _remove(self, key):
        entry = self.entries.pop(key, None)
        if entry is None:
            return
        try:
            entry[0].unlink()
        except FileNotFoundError:
            pass
        self._release(entry)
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
            self._refs.clear()
            self.nbytes = 0
