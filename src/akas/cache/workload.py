"""Opt-in reuse for deterministic phases and causal array reductions."""

from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np

from akas.cache.checkpoint import CacheKey, Checkpoint, StateLayout
from akas.cache.manager import CacheConfig, CheckpointStore


def _identity(*fields):
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    )


def _inputs(values):
    """Hash names, dtype (including byte order), shape and logical C-order bytes."""
    fields = []
    for name, value in sorted(values.items()):
        array = np.asarray(value)
        if not isinstance(name, str) or not name or array.dtype.kind not in "biufc":
            raise ValueError("expected a named numeric input")
        raw = np.ascontiguousarray(array)
        fields.append(
            (name, array.dtype.str, array.shape, hashlib.sha256(raw).hexdigest())
        )
    return fields


class WorkloadCache(CheckpointStore):
    """Single-owner host cache. Identity must bind weights, executable and options."""

    def __init__(self, config, *, identity):
        if not isinstance(identity, str) or not identity:
            raise ValueError("workload cache requires an execution identity")
        config = CacheConfig.resolve(config)
        super().__init__(config)
        self.model = _identity("workload-v1", config.model, identity).hexdigest()
        self.costs = config.tier_costs()
        self._spacing = config.spacing
        self._positions = Counter()
        self._recover(self.model, ("phase", "state"))

    @classmethod
    def for_forward(cls, config, *, index, weights, device):
        """Bind a validated forward set to its program, weights and adapter."""
        from akas.benchmarking.provenance import digest

        identity = _identity(
            digest(Path(index)),
            [digest(path) for path in weights],
            device.info["provider"],
            device.info.get("arch"),
            device.info.get("adapter"),
        )
        return cls(config, identity=identity.hexdigest())

    def _index_key(self, key, checkpoint, tokens):
        if key.kind == "state":
            self._positions[key.layout, key.length] += 1

    def _forget_key(self, key):
        if key.kind == "state":
            slot = key.layout, key.length
            self._positions[slot] -= 1
            if not self._positions[slot]:
                del self._positions[slot]

    def _save(self, key, layout, arrays, value):
        checkpoint = Checkpoint.from_arrays(key, layout, arrays, value=value)
        tiers = ("ram", "ssd") if self.config.write_through else ("ram",)
        self.put(checkpoint, tiers=tiers)

    def _restore(self, keys, layout, seconds_per_unit):
        candidates = []
        for key in keys:
            tier = self._host_tier(key)
            if tier is None:
                continue
            saving = key.length
            if seconds_per_unit is not None:
                cost = self.costs[tier]
                saving = (
                    key.length * seconds_per_unit
                    - cost.setup_seconds
                    - layout.nbytes / cost.bandwidth_bytes_per_second
                )
                if saving <= 0:
                    self._count("recomputes")
                    continue
            candidates.append((saving, key))
        for _, key in sorted(candidates, key=lambda pair: pair[0], reverse=True):
            checkpoint, tier = self.get(key)
            if checkpoint is None:
                continue
            try:
                arrays = checkpoint.arrays(layout)
            except (ValueError, KeyError):
                self._count("restore_failures")
                self.discard(key)
                continue
            return key.length, arrays, self._hit(key, tier, checkpoint.nbytes)
        self._count("misses")
        return 0, None, 0

    def phase(self, name, inputs, outputs, compute, *, recompute_seconds=None):
        """Reuse a complete deterministic transform. Partial matches are ineligible."""
        if recompute_seconds is not None and (
            not isfinite(recompute_seconds) or recompute_seconds < 0
        ):
            raise ValueError("invalid phase compute time")
        layout = StateLayout.arrays(outputs)
        digest = _identity(name, _inputs(inputs)).hexdigest()
        key = CacheKey(self.namespace, self.model, layout.digest(), 1, digest, "phase")
        _, result, _ = self._restore((key,), layout, recompute_seconds)
        if result is None:
            result = compute()
            if key not in self.locations:
                self._save(
                    key,
                    layout,
                    result,
                    1 if recompute_seconds is None else recompute_seconds,
                )
        return result

    def reduce(
        self, name, frames, initial, advance, *, chunk, units_per_second, inputs=None
    ):
        """Run a causal leading-axis reduction, resuming only committed state.

        advance(state, frame_slice, offset) returns the complete next state.
        A short final launch is reusable only as an exact terminal hit.
        """
        frames = np.asarray(frames)
        if (
            not frames.ndim
            or not frames.size
            or frames.dtype.kind not in "biufc"
            or type(chunk) is not int
            or chunk < 1
            or not isfinite(units_per_second)
            or units_per_second <= 0
        ):
            raise ValueError("invalid causal workload geometry")
        # An in-place transform must not change the input identity mid-run.
        frames = np.ascontiguousarray(frames).view()
        frames.flags.writeable = False
        layout = StateLayout.arrays({k: (v.shape, v.dtype) for k, v in initial.items()})
        schema = layout.digest()
        length = len(frames)
        seed = _identity(
            name,
            chunk,
            frames.shape[1:],
            frames.dtype.str,
            _inputs(initial),
            _inputs(inputs or {}),
        )

        def key_at(end, digest):
            return CacheKey(
                self.namespace, self.model, schema, end, digest.hexdigest(), "state"
            )

        def candidates():
            # One linear hash pass over the occupied prefix, independent of
            # checkpoint count. The cache retains no raw input frames.
            digest, start = seed.copy(), 0
            for end in sorted(
                n
                for s, n in self._positions
                if s == schema and (n == length or (n < length and n % chunk == 0))
            ):
                digest.update(frames[start:end])
                yield key_at(end, digest)
                start = end

        position, state, hits = self._restore(
            candidates(), layout, 1 / units_per_second
        )
        if position == length:
            return state
        if state is None:
            state = {k: v.copy() for k, v in initial.items()}
        spacing = self._spacing(
            length - position,
            chunk=chunk,
            snapshot_bytes=layout.nbytes,
            units_per_second=units_per_second,
            observed_hits=hits,
        )
        previous, hashed = position, 0
        for start in range(position, length, chunk):
            end = min(start + chunk, length)
            state = advance(state, frames[start:end], start)
            if end == length or (spacing and end - previous >= spacing):
                seed.update(frames[hashed:end])
                key = key_at(end, seed)
                if key not in self.locations:
                    self._save(key, layout, state, end / units_per_second)
                previous = hashed = end
        return state
