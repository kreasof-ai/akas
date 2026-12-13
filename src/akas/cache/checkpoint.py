"""Immutable array and per-slot state checkpoints and compatibility identities."""

from dataclasses import dataclass, field, replace
import hashlib
import json
import re
import time

import numpy as np


STATE_FORMAT = "akas.slot-checkpoint.v1"
ARRAY_FORMAT = "akas.array-checkpoint.v1"
TOKENS_FIELD = "\x00tokens"
AUXILIARY_PREFIX = "\x00aux:"


def digest_tokens(tokens):
    values = np.ascontiguousarray(tokens, dtype=np.int32)
    return hashlib.sha256(values.tobytes()).hexdigest()


@dataclass(frozen=True)
class CacheKey:
    """Exact checkpoint identity; prefix search lives above this contract."""

    namespace: str
    model: str
    layout: str
    length: int
    digest: str
    kind: str

    def __post_init__(self):
        if not self.namespace or not self.model or not self.layout:
            raise ValueError("cache key requires namespace, model, and layout")
        if type(self.length) is not int or self.length < 0:
            raise ValueError("cache key length must be a nonnegative integer")
        if self.kind not in ("prompt", "turn", "chunk", "phase", "state"):
            raise ValueError("unsupported checkpoint kind")
        if len(self.digest) != 64:
            raise ValueError("cache key digest must be a SHA-256 hex string")

    def token(self):
        return (
            f"{self.namespace}:{self.model}:{self.layout}:{self.length}:"
            f"{self.kind}:{self.digest}"
        )


@dataclass(frozen=True)
class StateBlock:
    name: str
    shape: tuple
    dtype: str
    nbytes: int
    ranges: tuple | None = None

    def __post_init__(self):
        end = 0
        for start, size in self.ranges or ():
            if start < end or size <= 0 or start + size > self.nbytes:
                raise ValueError(f"invalid checkpoint range for {self.name}")
            end = start + size

    @property
    def stored_bytes(self):
        if self.ranges is None:
            return self.nbytes
        return sum(size for _, size in self.ranges)


@dataclass(frozen=True)
class StateLayout:
    """Per-slot state layout shared by live export and storage restore."""

    blocks: tuple
    version: str = STATE_FORMAT
    sealkv_capacity: int | None = None
    packed_position: int | None = None

    @classmethod
    def arrays(cls, specs):
        """A named numeric array contract, independent of slots and devices."""
        blocks = []
        for name, (shape, dtype) in sorted(specs.items()):
            dtype = np.dtype(dtype)
            if (
                not isinstance(name, str)
                or not name
                or "\x00" in name
                or dtype.kind not in "biufc"
            ):
                raise ValueError("expected a named numeric array")
            size = dtype.itemsize
            for extent in shape:
                if type(extent) is not int or extent <= 0:
                    raise ValueError("invalid array extent")
                size *= extent
            blocks.append(StateBlock(name, tuple(shape), dtype.str, size))
        if not blocks:
            raise ValueError("empty array layout")
        return cls(tuple(blocks), version=ARRAY_FORMAT)

    @classmethod
    def from_executor(cls, executor):
        states = getattr(getattr(executor, "batches", None), "states", {})
        capacity = executor.capacity
        if not states:
            states = cls._program_states(executor)
        blocks = []
        for name, buffer in states.items():
            shape = tuple(buffer.shape if hasattr(buffer, "shape") else buffer["shape"])
            if not shape:
                raise ValueError(f"state buffer {name} is not slot-major")
            dtype = str(buffer.dtype if hasattr(buffer, "dtype") else buffer["dtype"])
            itemsize = 2 if dtype == "bfloat16" else np.dtype(dtype).itemsize
            if shape[0] == capacity:
                per_slot = shape[1:]
            elif len(shape) == 1 and shape[0] % capacity == 0:
                # Flattened slot-major state retains one contiguous region per
                # request even though its logical dimensions are not exposed.
                per_slot = (shape[0] // capacity,)
            else:
                raise ValueError(f"state buffer {name} is not slot-major")
            nbytes = int(itemsize)
            for extent in per_slot:
                nbytes *= extent
            blocks.append(StateBlock(name, per_slot, dtype, nbytes))
        if not blocks:
            raise ValueError("executor has no exportable state")
        program = getattr(executor, "program", None) or {}
        sealkv = program.get("model_options", {}).get("kv_dtype") == "sealkv"
        return cls(
            tuple(sorted(blocks, key=lambda block: block.name)),
            sealkv_capacity=executor.context if sealkv else None,
        )

    def for_prefix(self, position):
        """Select transfers without changing slot strides or compatibility keys."""
        capacity = self.sealkv_capacity
        if self.packed_position is not None and position != self.packed_position:
            raise ValueError("cannot resize a packed checkpoint layout")
        if capacity is None or position == capacity or self.packed_position is not None:
            return self
        from akas.quantization.kv.sealkv.definition import checkpoint_ranges

        blocks = []
        for block in self.blocks:
            if self.kv_layer(block.name) is not None:
                if block.dtype != "uint8":
                    raise ValueError("SealKV checkpoint requires byte storage")
                ranges = checkpoint_ranges(
                    block.name.rsplit(".", 1)[1], block.shape, capacity, position
                )
                block = replace(block, ranges=ranges)
            blocks.append(block)
        return replace(self, blocks=tuple(blocks), packed_position=position)

    def snapshot(self, position, *, previous=None):
        """Private boundary state, or the immutable append since previous."""
        if self.sealkv_capacity is None:
            return self
        from akas.quantization.kv.sealkv.definition import snapshot_ranges

        blocks = []
        for block in self.blocks:
            if self.kv_layer(block.name) is None:
                if previous is None:
                    blocks.append(block)
                continue
            ranges = snapshot_ranges(
                block.name.rsplit(".", 1)[1],
                block.shape,
                self.sealkv_capacity,
                position,
                previous=previous,
            )
            blocks.append(replace(block, ranges=ranges))
        return replace(self, blocks=tuple(blocks), packed_position=position)

    @property
    def stored_kv_bytes(self):
        return sum(
            block.stored_bytes
            for block in self.blocks
            if self.kv_layer(block.name) is not None
        )

    @staticmethod
    def _program_states(executor):
        """Read the union of persistent state declarations without allocating."""
        import json
        from pathlib import Path

        bundle = getattr(executor, "bundle", None)
        program = getattr(executor, "program", None)
        if bundle is None or program is None:
            return {}
        states = {}
        for record in program.get("phases", ()):
            path = Path(bundle) / record["path"]
            try:
                manifest = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            declared = manifest.get("forward", {}).get("buffers", ())
            values = declared.values() if isinstance(declared, dict) else declared
            for spec in values:
                if spec.get("role") != "state" or spec.get("alias_of") is not None:
                    continue
                name = spec.get("name")
                if name is None and isinstance(declared, dict):
                    name = next(key for key, value in declared.items() if value is spec)
                previous = states.setdefault(name, spec)
                if (tuple(previous["shape"]), previous["dtype"]) != (
                    tuple(spec["shape"]),
                    spec["dtype"],
                ):
                    raise ValueError("state layout differs across program phases")
        return states

    def digest(self):
        payload = dict(
            version=self.version,
            blocks=[
                dict(name=b.name, shape=b.shape, dtype=b.dtype, nbytes=b.nbytes)
                for b in self.blocks
            ],
        )
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def manifest(self):
        return dict(
            version=self.version,
            digest=self.digest(),
            blocks=[
                dict(name=b.name, shape=b.shape, dtype=b.dtype, nbytes=b.nbytes)
                for b in self.blocks
            ],
        )

    @classmethod
    def from_manifest(cls, data):
        if not isinstance(data, dict) or data.get("version") not in (
            STATE_FORMAT,
            ARRAY_FORMAT,
        ):
            raise ValueError("unsupported state checkpoint format")
        return cls(
            tuple(
                StateBlock(
                    block["name"],
                    tuple(block["shape"]),
                    block["dtype"],
                    int(block["nbytes"]),
                )
                for block in data["blocks"]
            ),
            data["version"],
        )

    @property
    def nbytes(self):
        return sum(block.nbytes for block in self.blocks)

    @staticmethod
    def kv_layer(name):
        """Return the transformer layer for a KV/cache state name, if any."""
        match = re.match(r"blk\.(\d+)\.(?:kc|vc|ks|vs)$", name)
        if match is None:
            match = re.match(r"layer\.(\d+)\.(?:kc|vc|ks|vs)$", name)
        return None if match is None else int(match.group(1))

    @property
    def small_blocks(self):
        """State that is cheap to keep GPU-resident (recurrent, conv, positions)."""
        return tuple(
            block for block in self.blocks if self.kv_layer(block.name) is None
        )

    def kv_layers(self):
        """KV blocks grouped by transformer layer for streaming restore."""
        layers = {}
        for block in self.blocks:
            layer = self.kv_layer(block.name)
            if layer is not None:
                layers.setdefault(layer, []).append(block)
        return {
            layer: tuple(sorted(blocks, key=lambda block: block.name))
            for layer, blocks in sorted(layers.items())
        }


@dataclass
class Checkpoint:
    """Immutable host checkpoint: manifest plus named array bytes."""

    key: CacheKey
    manifest: dict
    payload: dict = field(default_factory=dict)
    segments: tuple = ()

    def __post_init__(self):
        expected = set(self.array_names)
        if self.manifest["version"] == STATE_FORMAT:
            expected.add(TOKENS_FIELD)
            expected.update(AUXILIARY_PREFIX + name for name in self.auxiliary_names)
        if set(self.payload) != expected:
            raise ValueError("checkpoint payload does not match its manifest")
        if self.nbytes <= 0:
            raise ValueError("checkpoint has no payload")

    @property
    def array_names(self):
        return tuple(self.manifest.get("arrays", ()))

    @property
    def auxiliary_names(self):
        return tuple(self.manifest.get("auxiliary", ()))

    @property
    def auxiliary(self):
        return {
            name: self.payload[AUXILIARY_PREFIX + name] for name in self.auxiliary_names
        }

    @property
    def tokens(self):
        return np.frombuffer(self.payload[TOKENS_FIELD], dtype=np.int32)

    @classmethod
    def from_arrays(cls, key, layout, arrays, *, value):
        if key.kind not in ("phase", "state") or layout.digest() != key.layout:
            raise ValueError("invalid array checkpoint identity")
        if set(arrays) != {b.name for b in layout.blocks}:
            raise ValueError("incomplete array checkpoint")
        payload = {}
        for block in layout.blocks:
            array = np.asarray(arrays[block.name])
            if array.shape != block.shape or array.dtype.str != block.dtype:
                raise ValueError(f"unexpected array layout for {block.name}")
            payload[block.name] = array.tobytes()
        manifest = dict(
            version=ARRAY_FORMAT,
            key=vars(key).copy(),
            position=key.length,
            layout=layout.manifest(),
            value=value,
            arrays={name: len(data) for name, data in payload.items()},
            checksums={
                name: hashlib.sha256(data).hexdigest() for name, data in payload.items()
            },
        )
        return cls(key, manifest, payload)

    def arrays(self, layout):
        """Validate against the caller's contract before returning mutable copies."""
        self.transfer_layout(layout)
        result = {}
        for block in layout.blocks:
            data = self.payload[block.name]
            if (
                hashlib.sha256(data).hexdigest()
                != self.manifest["checksums"][block.name]
            ):
                raise ValueError("array checkpoint checksum mismatch")
            result[block.name] = (
                np.frombuffer(data, dtype=block.dtype).reshape(block.shape).copy()
            )
        return result

    @property
    def position(self):
        return int(self.manifest["position"])

    @property
    def next_token(self):
        value = self.manifest.get("next_token")
        return None if value is None else int(value)

    @property
    def nbytes(self):
        return sum(len(value) for value in self.payload.values())

    @property
    def private_bytes(self):
        return self.nbytes - sum(segment.size for segment in self.segments)

    def private_payload(self):
        return {
            name: getattr(data, "private", data) for name, data in self.payload.items()
        }

    @property
    def value(self):
        return float(self.manifest.get("value", self.position))

    def touch(self):
        self.manifest["last_used"] = time.time()

    def transfer_layout(self, layout):
        """Derive trusted offsets from the live layout, never from disk."""
        if self.position != self.key.length:
            raise ValueError("checkpoint position mismatch")
        if self.key.layout != layout.digest():
            raise ValueError("checkpoint layout identity mismatch")
        if "packing" in self.manifest:
            if layout.sealkv_capacity is None or self.manifest["packing"] != {
                "format": "sealkv-prefix-v1",
                "capacity": layout.sealkv_capacity,
            }:
                raise ValueError("incompatible checkpoint packing")
            layout = layout.for_prefix(self.position)
        expected = {block.name: block.stored_bytes for block in layout.blocks}
        if expected != self.manifest["arrays"] or any(
            len(self.payload[name]) != size for name, size in expected.items()
        ):
            raise ValueError("checkpoint array layout mismatch")
        return layout


@dataclass(frozen=True)
class PendingRestore:
    """A partial restore whose KV layers are fetched during prefill."""

    checkpoint: Checkpoint
    layout: StateLayout
    staging: object = None
    group_layers: int = 1
    tier: str = "ram"
    config: object = None
    allocate: object = None


def key_for(namespace, model, layout, tokens, kind, *, position=None):
    if kind not in ("prompt", "turn", "chunk") or layout.version != STATE_FORMAT:
        raise ValueError("expected a token checkpoint")
    tokens = np.ascontiguousarray(tokens, dtype=np.int32)
    if tokens.ndim != 1:
        raise ValueError("checkpoint tokens must be one-dimensional")
    return CacheKey(
        namespace=namespace,
        model=model,
        layout=layout.digest(),
        length=len(tokens),
        digest=digest_tokens(tokens),
        kind=kind,
    )


def make_checkpoint(
    *,
    namespace,
    model,
    layout,
    tokens,
    position,
    next_token,
    kind,
    state,
    value=None,
    created_at=0.0,
    auxiliary=None,
    segments=(),
):
    """Build a checkpoint from raw per-slot state blocks."""
    tokens = np.ascontiguousarray(tokens, dtype=np.int32)
    if position < 0 or len(tokens) != position:
        raise ValueError("checkpoint position must equal its committed token count")
    if layout.packed_position not in (None, position):
        raise ValueError("packed checkpoint position mismatch")
    expected = {block.name: block.stored_bytes for block in layout.blocks}
    if set(state) != set(expected):
        raise ValueError("checkpoint state does not match its layout")
    for name, size in expected.items():
        if len(state[name]) != size:
            raise ValueError(f"checkpoint state size mismatch for {name}")
    payload = {
        TOKENS_FIELD: tokens.tobytes(),
        **{
            name: data
            if segments and layout.kv_layer(name) is not None
            else bytes(data)
            for name, data in state.items()
        },
        **{
            AUXILIARY_PREFIX + name: bytes(data)
            for name, data in (auxiliary or {}).items()
        },
    }
    key = key_for(namespace, model, layout, tokens, kind)
    manifest = dict(
        version=STATE_FORMAT,
        key=dict(
            namespace=namespace,
            model=model,
            layout=layout.digest(),
            length=len(tokens),
            digest=key.digest,
            kind=kind,
        ),
        position=int(position),
        next_token=None if next_token is None else int(next_token),
        value=float(position if value is None else value),
        created_at=float(created_at),
        last_used=float(created_at),
        arrays={name: len(data) for name, data in state.items()},
        auxiliary={name: len(data) for name, data in (auxiliary or {}).items()},
        layout=layout.manifest(),
    )
    if layout.packed_position is not None:
        manifest["packing"] = dict(
            format="sealkv-prefix-v1", capacity=layout.sealkv_capacity
        )
    if segments:
        manifest["segments"] = [segment.record() for segment in segments]
    return Checkpoint(key, manifest, payload, segments)


def checkpoint_from_serialized(
    manifest, payload, *, read_segment=None, segment_cache=None
):
    """Validate a checkpoint read from a backend."""
    if not isinstance(manifest, dict) or manifest.get("version") not in (
        STATE_FORMAT,
        ARRAY_FORMAT,
    ):
        raise ValueError("unsupported checkpoint version")
    key_data = manifest["key"]
    key = CacheKey(**key_data)
    layout = StateLayout.from_manifest(manifest["layout"])
    if layout.version != manifest["version"] or key.layout != layout.digest():
        raise ValueError("checkpoint layout identity mismatch")
    if key.kind in ("phase", "state"):
        if (
            manifest["version"] != ARRAY_FORMAT
            or "packing" in manifest
            or "segments" in manifest
            or not isinstance(manifest.get("checksums"), dict)
            or set(manifest["checksums"]) != set(payload)
        ):
            raise ValueError("invalid array checkpoint")
        checkpoint = Checkpoint(key, manifest, payload)
        checkpoint.transfer_layout(layout)
        return checkpoint
    if manifest["version"] != STATE_FORMAT:
        raise ValueError("unsupported slot checkpoint version")
    expected = {TOKENS_FIELD, *manifest.get("arrays", ())}
    expected |= {AUXILIARY_PREFIX + name for name in manifest.get("auxiliary", ())}
    if set(payload) != expected:
        raise ValueError("checkpoint payload is incomplete")
    if "packing" in manifest:
        packing = manifest["packing"]
        capacity = packing.get("capacity") if isinstance(packing, dict) else None
        if type(capacity) is not int or capacity <= key.length:
            raise ValueError("invalid packed capacity")
        layout = replace(layout, sealkv_capacity=capacity)
    segments = ()
    if "segments" in manifest:
        from akas.cache.segments import recover

        segments, payload = recover(
            layout,
            key,
            manifest["segments"],
            payload,
            payload[TOKENS_FIELD],
            read_segment,
            segment_cache,
        )
    for name, size in manifest["arrays"].items():
        if len(payload[name]) != size:
            raise ValueError(f"checkpoint payload size mismatch for {name}")
    for name, size in manifest.get("auxiliary", {}).items():
        if len(payload[AUXILIARY_PREFIX + name]) != size:
            raise ValueError(f"checkpoint payload size mismatch for {name}")
    checkpoint = Checkpoint(key, manifest, payload, segments)
    tokens = checkpoint.tokens
    if (
        len(tokens) != key.length
        or checkpoint.position != key.length
        or digest_tokens(tokens) != key.digest
    ):
        raise ValueError("checkpoint token identity mismatch")
    checkpoint.transfer_layout(layout)
    return checkpoint
