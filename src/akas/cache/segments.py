"""Immutable SealKV extents. All physical offsets come from codec geometry."""

from dataclasses import dataclass, replace
import hashlib
import json
import re


def _identity(key, parent, start, end, tokens, content):
    # Token equality alone does not guarantee equal encoded bytes across
    # execution geometries. Bind both the ancestry and the actual storage.
    h = hashlib.sha256(
        json.dumps(
            [key.namespace, key.model, key.layout, parent, start, end, content],
            separators=(",", ":"),
        ).encode()
    )
    h.update(tokens[start * 4 : end * 4])
    return h.hexdigest()


def _spans(block, raw, cursor=0):
    spans = []
    view = memoryview(raw)
    for start, size in block.ranges:
        spans.append((start, view[cursor : cursor + size]))
        cursor += size
    return tuple(spans)


@dataclass(frozen=True, eq=False)
class Segment:
    """One immutable append across all layers, stored in layout order."""

    end: int
    identity: str
    content: str
    raw: object
    spans: dict

    @property
    def size(self):
        return len(self.raw)

    def record(self):
        return dict(end=self.end, identity=self.identity, content=self.content)

    @classmethod
    def bind(cls, layout, end, identity, content, raw):
        cursor, spans = 0, {}
        for block in layout.blocks:
            spans[block.name] = _spans(block, raw, cursor)
            cursor += block.stored_bytes
        if not cursor or cursor != len(raw):
            raise ValueError("invalid immutable extent size")
        return cls(end, identity, content, raw, spans)

    def resident(self):
        """Detach a promoted extent from its mapped inode once per RAM tier."""
        if isinstance(self.raw, bytes):
            return self
        raw = bytes(self.raw)
        if hashlib.sha256(raw).hexdigest() != self.content:
            raise ValueError("invalid immutable extent checksum")
        view = memoryview(raw)
        cursor, spans = 0, {}
        for name, pieces in self.spans.items():
            fields = []
            for start, data in pieces:
                fields.append((start, view[cursor : cursor + len(data)]))
                cursor += len(data)
            spans[name] = tuple(fields)
        return replace(self, raw=raw, spans=spans)


@dataclass(frozen=True)
class Plane:
    """Logical compact plane assembled only at bulk upload or pinned staging."""

    name: str
    size: int
    private: object
    spans: tuple
    segments: tuple

    def __len__(self):
        return self.size

    def _parts(self):
        parts = list(self.spans)
        for segment in self.segments:
            parts.extend(segment.spans[self.name])
        return (data for _, data in sorted(parts, key=lambda piece: piece[0]))

    def __bytes__(self):
        return b"".join(self._parts())

    def copy_into(self, target):
        cursor = 0
        view = memoryview(target)
        for part in self._parts():
            view[cursor : cursor + len(part)] = part
            cursor += len(part)
        if cursor != len(target):
            raise ValueError("incomplete checkpoint plane")

    @property
    def mapped(self):
        return isinstance(self.private, memoryview)


def _assemble(layout, position, payload, segments):
    result = dict(payload)
    packed = layout.for_prefix(position)
    for block, live in zip(
        layout.snapshot(position).blocks, packed.blocks, strict=True
    ):
        data = payload[block.name]
        if len(data) != block.stored_bytes:
            raise ValueError("invalid boundary state size")
        if block.ranges is not None:
            result[block.name] = Plane(
                block.name, live.stored_bytes, data, _spans(block, data), segments
            )
    return result


def capture(executor, slot, layout, key, tokens, segments):
    """Read only new sealed bytes plus the current mutable state."""
    position = key.length
    start = segments[-1].end if segments else 0
    delta = layout.snapshot(position, previous=start)
    if delta.stored_kv_bytes:
        state = executor.export_state(slot, delta)
        raw = b"".join(state[b.name] for b in delta.blocks)
        content = hashlib.sha256(raw).hexdigest()
        identity = _identity(
            key,
            segments[-1].identity if segments else "",
            start,
            position,
            memoryview(tokens).cast("B"),
            content,
        )
        segments = (*segments, Segment.bind(delta, position, identity, content, raw))
    private = executor.export_state(slot, layout.snapshot(position))
    return segments, _assemble(layout, position, private, segments)


def recover(layout, key, records, payload, tokens, read, cache):
    if (
        not layout.sealkv_capacity
        or not read
        or not records
        or not isinstance(records, list)
    ):
        raise ValueError("missing immutable checkpoint extents")
    start, parent, segments = 0, "", []
    for record in records:
        end, content = record["end"], record["content"]
        if (
            type(end) is not int
            or not start < end <= key.length
            or not re.fullmatch("[0-9a-f]{64}", content)
        ):
            raise ValueError("invalid immutable extent record")
        identity = _identity(key, parent, start, end, tokens, content)
        if identity != record["identity"]:
            raise ValueError("checkpoint ancestry mismatch")
        segment = cache.get(identity) if cache is not None else None
        if segment is None:
            delta = layout.snapshot(end, previous=start)
            raw = read(identity)
            if isinstance(raw, bytes) and hashlib.sha256(raw).hexdigest() != content:
                raise ValueError("invalid immutable extent checksum")
            segment = Segment.bind(delta, end, identity, content, raw)
            if cache is not None:
                cache[identity] = segment
        segments.append(segment)
        start, parent = end, identity
    if layout.snapshot(key.length, previous=start).stored_kv_bytes:
        raise ValueError("missing immutable checkpoint tail")
    segments = tuple(segments)
    return segments, _assemble(layout, key.length, payload, segments)


def intern(checkpoint, resident):
    """Canonicalize shared references, including SSD-to-RAM promotions."""
    if not checkpoint.segments:
        return checkpoint
    segments = tuple(
        resident.get(s.identity) or s.resident() for s in checkpoint.segments
    )
    if segments == checkpoint.segments:
        return checkpoint
    payload = {
        name: replace(data, segments=segments) if isinstance(data, Plane) else data
        for name, data in checkpoint.payload.items()
    }
    return replace(checkpoint, payload=payload, segments=segments)
