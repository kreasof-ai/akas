"""Automatic prefix reuse and GPU/RAM/SSD checkpoint lifecycle."""

from dataclasses import dataclass, replace
from abc import ABC, abstractmethod
import hashlib
from math import isfinite
import time

import numpy as np

from akas.cache.backend import RamBackend, SSDBackend
from akas.cache.checkpoint import (
    CacheKey,
    PendingRestore,
    StateLayout,
    key_for,
    make_checkpoint,
)
from akas.cache.cost import CostModel, StreamingCost, TierCost, checkpoint_interval
from akas.cache.index import PrefixIndex
from akas.cache.segments import capture
from akas.cache.small import SmallStateStore
from akas.cache.transfer import PinnedAllocation
from akas.profiling import timed


@dataclass(frozen=True)
class CacheConfig:
    """Serving cache placement and policy knobs."""

    namespace: str = "default"
    model: str | None = None
    ram_bytes: int = 256 * 1024**2
    ssd_path: str | None = None
    ssd_bytes: int = 0
    gpu_slots: int = 1
    gpu_bytes: int | None = None
    prefill_tokens_per_second: float | None = None
    kv_bytes_per_token: float | None = None
    ram_bandwidth: float = 20e9
    ssd_bandwidth: float = 2e9
    ram_fixed_seconds: float = 0.0
    ssd_fixed_seconds: float = 0.001
    ram_queue_seconds: float = 0.0
    ssd_queue_seconds: float = 0.0
    ram_upload_seconds: float = 0.0
    ssd_upload_seconds: float = 0.0
    arrival_rate: float = 0.0
    write_through: bool = False
    policy: str = "lru"
    layer_streaming: bool = True
    streaming_group_layers: int = 2
    streaming_min_suffix: int = 256
    streaming_min_kv_bytes: int = 32 * 1024**2
    streaming_tiers: tuple = ("ram", "ssd")
    streaming_cost: StreamingCost | None = StreamingCost()
    small_gpu_bytes: int = 64 * 1024**2
    checkpoint_interval: int | str | None = "auto"
    checkpoint_min_tokens: int = 2048
    checkpoint_expected_hits: float = 1.0
    checkpoint_write_bandwidth: float | None = None

    def __post_init__(self):
        if isinstance(self.streaming_cost, dict):
            object.__setattr__(
                self, "streaming_cost", StreamingCost(**self.streaming_cost)
            )
        if self.streaming_cost is not None and not isinstance(
            self.streaming_cost, StreamingCost
        ):
            raise ValueError("invalid streaming cost model")
        if self.policy not in ("value", "lru"):
            raise ValueError("unknown cache eviction policy")
        if self.checkpoint_interval not in (None, "auto") and (
            type(self.checkpoint_interval) is not int or self.checkpoint_interval < 1
        ):
            raise ValueError(
                "checkpoint_interval must be 'auto', None or a positive integer"
            )
        if (
            type(self.checkpoint_min_tokens) is not int
            or self.checkpoint_min_tokens < 1
        ):
            raise ValueError("invalid minimum checkpoint interval")
        for rate in (
            self.checkpoint_expected_hits,
            self.checkpoint_write_bandwidth,
            self.ram_bandwidth,
            self.ssd_bandwidth,
        ):
            if rate is not None and (not isfinite(rate) or rate <= 0):
                raise ValueError("invalid checkpoint rate")
        for name in ("ram_bytes", "ssd_bytes", "gpu_slots"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.gpu_bytes is not None and (
            type(self.gpu_bytes) is not int or self.gpu_bytes < 0
        ):
            raise ValueError("GPU cache capacity must be nonnegative")
        if type(self.small_gpu_bytes) is not int or self.small_gpu_bytes < 0:
            raise ValueError("small-state GPU capacity must be nonnegative")
        if (
            type(self.streaming_group_layers) is not int
            or self.streaming_group_layers < 1
        ):
            raise ValueError("streaming prefetch group must be positive")
        if type(self.streaming_min_suffix) is not int or self.streaming_min_suffix < 0:
            raise ValueError("streaming suffix threshold must be nonnegative")
        if (
            type(self.streaming_min_kv_bytes) is not int
            or self.streaming_min_kv_bytes < 0
        ):
            raise ValueError("streaming KV threshold must be nonnegative")
        if any(tier not in ("ram", "ssd") for tier in self.streaming_tiers):
            raise ValueError("streaming tiers must be RAM and/or SSD")

    def build(self, executor, *, owner=None, prefill_chunk=None):
        return CacheManager(executor, self, owner=owner, prefill_chunk=prefill_chunk)

    @classmethod
    def resolve(cls, config):
        if config is None:
            return cls()
        if isinstance(config, dict):
            return cls(**config)
        if not isinstance(config, cls):
            raise TypeError("expected CacheConfig or cache options")
        return config

    def tier_costs(self):
        return dict(
            ram=TierCost(
                self.ram_bandwidth,
                self.ram_fixed_seconds,
                self.ram_queue_seconds,
                self.ram_upload_seconds,
            ),
            ssd=TierCost(
                self.ssd_bandwidth,
                self.ssd_fixed_seconds,
                self.ssd_queue_seconds,
                self.ssd_upload_seconds,
            ),
        )

    def spacing(
        self,
        units,
        *,
        chunk,
        snapshot_bytes,
        units_per_second,
        terminal_bytes=None,
        minimum=1,
        observed_hits=0,
    ):
        """Plan in the workload's committed units, reserving its final state."""
        if not self.ram_bytes and not (self.ssd_path and self.ssd_bytes):
            return 0
        if self.checkpoint_interval != "auto":
            return self.checkpoint_interval or 0
        if terminal_bytes is None:
            terminal_bytes = snapshot_bytes
        disk = (
            self.ssd_path
            and self.ssd_bytes
            and (self.write_through or self.ram_bytes < terminal_bytes + snapshot_bytes)
        )
        capacity = self.ssd_bytes if disk else self.ram_bytes
        bandwidth = self.ssd_bandwidth if disk else self.ram_bandwidth
        return checkpoint_interval(
            units,
            chunk=chunk,
            snapshot_bytes=snapshot_bytes,
            capacity_bytes=max(0, capacity - terminal_bytes),
            prefill_tokens_per_second=units_per_second,
            write_bandwidth=self.checkpoint_write_bandwidth or bandwidth,
            read_bandwidth=bandwidth,
            history_bytes_per_token=(terminal_bytes - snapshot_bytes) / max(1, units),
            expected_hits=max(self.checkpoint_expected_hits, observed_hits),
            minimum=minimum,
        )


@dataclass
class GpuEntry:
    key: CacheKey
    tokens: np.ndarray
    position: int
    next_token: int | None
    generation: int
    nbytes: int
    last_used: float
    auxiliary: dict = None


class CheckpointStore(ABC):
    """Shared RAM/SSD lifecycle. Adapters own indexing and device residency."""

    def __init__(self, config):
        self.config = CacheConfig.resolve(config)
        self.namespace = self.config.namespace
        self.locations = {}
        self.metadata = {}
        self.stats = dict(
            hits=0,
            misses=0,
            ram_hits=0,
            ssd_hits=0,
            restored_bytes=0,
            evictions=0,
            recomputes=0,
            restore_failures=0,
        )
        self.ram = RamBackend(
            self.config.ram_bytes,
            on_evict=self._ram_evicted,
            score=self._score if self.config.policy == "value" else None,
        )
        self.ssd = None
        if self.config.ssd_path:
            self.ssd = SSDBackend(
                self.config.ssd_path,
                self.config.ssd_bytes,
                on_evict=self._ssd_evicted,
                score=self._score if self.config.policy == "value" else None,
                write_through=self.config.write_through,
            )
        self.closed = False

    @abstractmethod
    def _index_key(self, key, checkpoint, tokens):
        """Index the first copy of a checkpoint."""

    @abstractmethod
    def _forget_key(self, key):
        """Remove the final copy from the workload's index."""

    def _recover(self, model, kinds, *, layout=None):
        if self.ssd is None:
            return
        for checkpoint in self.ssd.scan(mapped=True):
            key = checkpoint.key
            if (
                key.namespace == self.namespace
                and key.model == model
                and key.kind in kinds
                and (layout is None or key.layout == layout)
            ):
                self._add_location(key, "ssd", checkpoint)

    def _host_tier(self, key):
        tiers = self.locations.get(key, ())
        if "ram" in tiers:
            return "ram"
        return "ssd" if "ssd" in tiers else None

    def _hit(self, key, tier, nbytes=0):
        self.stats["hits"] += 1
        self.stats[f"{tier}_hits"] += 1
        self.stats["restored_bytes"] += nbytes
        if key not in self.metadata:
            return 0
        self.metadata[key]["hits"] += 1
        return self.metadata[key]["hits"]

    def _count(self, name):
        self.stats[name] += 1

    def close(self):
        self.ram.close()
        if self.ssd is not None:
            self.ssd.close()
        self.closed = True

    def _score(self, key, checkpoint):
        meta = self.metadata.get(key)
        if meta is None:
            return 0.0
        if self.config.policy == "lru":
            return meta["last_used"]
        return meta["value"] / max(1, meta["nbytes"])

    def _touch(self, key, checkpoint=None):
        now = time.time()
        if checkpoint is not None:
            self.metadata.setdefault(key, {"hits": 0}).update(
                value=checkpoint.value,
                nbytes=checkpoint.nbytes,
                last_used=now,
            )
        elif key in self.metadata:
            self.metadata[key]["last_used"] = now

    def _reuse(self, key):
        self._touch(key)
        self.ram.touch(key)
        if self.ssd is not None:
            self.ssd.touch(key)

    def _add_location(self, key, tier, checkpoint=None, *, tokens=None):
        first = key not in self.locations
        self.locations.setdefault(key, set()).add(tier)
        if checkpoint is not None:
            self._touch(key, checkpoint)
        if first:
            self._index_key(key, checkpoint, tokens)

    def _drop_location(self, key, tier):
        tiers = self.locations.get(key)
        if tiers is None:
            return
        tiers.discard(tier)
        if not tiers:
            self.locations.pop(key, None)
            self.metadata.pop(key, None)
            self._forget_key(key)

    def _ram_evicted(self, key, checkpoint):
        if self.ssd is not None and key not in self.ssd:
            self._touch(key, checkpoint)
            self.ssd.put(key, checkpoint)
            if key in self.ssd:
                self._add_location(key, "ssd", checkpoint)
            elif key not in self.locations:
                self.metadata.pop(key, None)
        self._drop_location(key, "ram")
        self.stats["evictions"] += 1

    def _ssd_evicted(self, key, checkpoint):
        self._drop_location(key, "ssd")
        self.stats["evictions"] += 1

    def put(self, checkpoint, *, tiers=("ram",)):
        """Publish an immutable checkpoint to selected tiers."""
        if tiers:
            self._touch(checkpoint.key, checkpoint)
        if "ram" in tiers and self.config.ram_bytes > 0:
            self.ram.put(checkpoint.key, checkpoint)
            if checkpoint.key in self.ram:
                self._add_location(checkpoint.key, "ram", checkpoint)
        if "ssd" in tiers and self.ssd is not None and checkpoint.key not in self.ssd:
            self.ssd.put(checkpoint.key, checkpoint)
            if checkpoint.key in self.ssd:
                self._add_location(checkpoint.key, "ssd", checkpoint)
        if (
            "ram" in tiers
            and self.config.ram_bytes == 0
            and self.ssd is not None
            and "ssd" not in tiers
        ):
            self.ssd.put(checkpoint.key, checkpoint)
            if checkpoint.key in self.ssd:
                self._add_location(checkpoint.key, "ssd", checkpoint)
        if checkpoint.key not in self.locations:
            self.metadata.pop(checkpoint.key, None)

    def get(self, key):
        checkpoint = self.ram.get(key)
        if checkpoint is not None:
            self._add_location(key, "ram", checkpoint)
            if self.ssd is not None:
                self.ssd.touch(key)
            return checkpoint, "ram"
        if self.ssd is not None and key in self.ssd:
            # Avoid materializing a checkpoint only to evict it immediately.
            promote = self.metadata[key]["nbytes"] <= self.config.ram_bytes
            checkpoint = self.ssd.get(key, mapped=not promote)
            if checkpoint is not None:
                self._add_location(key, "ssd", checkpoint)
                if promote:
                    self.ram.put(key, checkpoint)
                    if key in self.ram:
                        self._add_location(key, "ram", checkpoint)
                return checkpoint, "ssd"
            self._drop_location(key, "ssd")
        self._drop_location(key, "ram")
        return None, None

    def stat(self, name):
        """Return one cache counter without exposing mutable internals."""
        return self.stats[name]

    def discard(self, key):
        self.ram.discard(key)
        if self.ssd is not None:
            self.ssd.discard(key)
        self._drop_location(key, "ram")
        self._drop_location(key, "ssd")


class CacheManager(CheckpointStore):
    """Automatic token-prefix reuse with GPU, RAM, and SSD residency."""

    def __init__(self, executor, config=None, *, owner=None, prefill_chunk=None):
        super().__init__(config)
        self.executor = executor
        self.owner = executor if owner is None else owner
        self.layout = None
        self.model = self.config.model or self._model_identity(executor)
        self.prefill_chunk = prefill_chunk
        self.index = PrefixIndex()
        self.gpu = {}
        self.small_gpu = None
        self.staging = {}
        self.stats.update(
            gpu_hits=0,
            avoided_prefill_tokens=0,
            gpu_copies=0,
            small_gpu_hits=0,
            chunk_captures=0,
            chunk_hits=0,
        )
        self.cost = self._cost_model()
        if (
            getattr(getattr(executor, "batches", None), "states", None)
            or getattr(executor, "bundle", None) is not None
        ):
            self._ensure_layout()

    @staticmethod
    def _model_identity(executor):
        checkpoint = getattr(executor, "checkpoint", None)
        checkpoint_id = (
            getattr(checkpoint, "sha256", None)
            or getattr(checkpoint, "identity", None)
            or getattr(executor, "checkpoint_sha256", None)
        )
        if checkpoint_id is None:
            source = getattr(checkpoint, "path", None)
            if source is None:
                source = getattr(getattr(checkpoint, "gguf", None), "path", None)
            if source is not None:
                try:
                    from akas.checkpoints.identity import checkpoint_digest

                    checkpoint_id = checkpoint_digest(source)
                except (OSError, ValueError):
                    checkpoint_id = None
        if checkpoint_id is None:
            checkpoint_id = repr(getattr(executor, "config", None))
        bundle = getattr(executor, "bundle", None)
        program_id = "program"
        if bundle is not None:
            try:
                from pathlib import Path

                program_id = hashlib.sha256(
                    (Path(bundle) / "program.json").read_bytes()
                ).hexdigest()
            except OSError:
                pass
        name = type(getattr(executor, "config", object())).__name__
        return f"{name}:{checkpoint_id}:{program_id}"

    def _cost_model(self):
        rate = self.config.prefill_tokens_per_second
        if (
            rate is None
            and self.prefill_chunk
            and self.layout is not None
            and self.layout.sealkv_capacity is not None
            and self.config.checkpoint_interval == "auto"
            and self.config.streaming_cost is not None
        ):
            rate = self.config.streaming_cost.prefill_tokens_per_second
        if rate is None:
            return None
        per_token = self.config.kv_bytes_per_token
        if per_token is None:
            if self.layout is None:
                return None
            context = max(1, int(getattr(self.executor, "context", 1)))
            per_token = self.layout.nbytes / context
        return CostModel(rate, per_token, self.config.tier_costs())

    def _ensure_layout(self):
        if self.layout is not None:
            return
        load_states = getattr(
            getattr(self.executor, "batches", None), "load_states", None
        )
        if load_states is not None:
            load_states()
        self.layout = StateLayout.from_executor(self.executor)
        self.has_kv = bool(self.layout.kv_layers())
        if self.prefill_chunk is not None and self.layout.sealkv_capacity is not None:
            # A different dense/current vs compressed/history boundary can
            # change SealKV numerics even with the same program and tokens.
            self.model += f":prefill={self.prefill_chunk}"
        self.cost = self._cost_model()
        self.small_gpu = SmallStateStore(
            self.executor, self.layout, self.config.small_gpu_bytes
        )
        self._recover(
            self.model, ("prompt", "turn", "chunk"), layout=self.layout.digest()
        )

    def _touch(self, key, checkpoint=None):
        super()._touch(key, checkpoint)
        if checkpoint is not None:
            self.metadata[key]["predicted"] = checkpoint.next_token is not None

    def _index_key(self, key, checkpoint, tokens):
        self.index.add(checkpoint.tokens if tokens is None else tokens, key)

    def _forget_key(self, key):
        self.index.discard(key)
        if self.small_gpu is not None:
            self.small_gpu.discard(key)

    def put(self, checkpoint, *, tiers=("ram",)):
        super().put(checkpoint, tiers=tiers)
        if checkpoint.key in self.locations and self.small_gpu is not None:
            self.small_gpu.put(checkpoint.key, checkpoint.payload)

    def discard(self, key):
        """Remove a checkpoint from every tier and the prefix index."""
        super().discard(key)
        for slot, entry in tuple(self.gpu.items()):
            if entry.key == key:
                self.gpu.pop(slot, None)
                self._reclaim(self.executor, slot, entry.generation)
                self._release(self.executor, slot)
        self._drop_location(key, "gpu")

    def _export_auxiliary(self, slot):
        export = getattr(self.owner, "export_cache_state", None)
        if export is None:
            return {}
        return dict(export(slot) or {})

    def _restore_auxiliary(self, slot, auxiliary):
        restore = getattr(self.owner, "restore_cache_state", None)
        if restore is not None:
            restore(slot, dict(auxiliary or {}))

    @timed("restore_small")
    def _restore_small(self, executor, slot, checkpoint):
        """Restore recurrent/linear state first; KV can stream afterwards."""
        if self.small_gpu is not None and self.small_gpu.restore(
            executor, checkpoint.key, slot
        ):
            executor.positions[slot] = checkpoint.position
            self.stats["small_gpu_hits"] += 1
            return
        names = [block.name for block in self.layout.small_blocks]
        if names:
            executor.restore_state(slot, checkpoint, blocks=names)
        executor.positions[slot] = checkpoint.position
        if self.small_gpu is not None:
            self.small_gpu.put(checkpoint.key, checkpoint.payload)

    def _staging_for(self, slot, nbytes):
        if self.executor.device.info.get("provider") != "cuda":
            return None
        arena = self.staging.get(slot)
        if arena is None or arena.nbytes < nbytes:
            if arena is not None:
                arena.close()
                del self.staging[slot]
            self.staging[slot] = PinnedAllocation(self.executor.device, nbytes)
        return self.staging[slot]

    @timed("restore_checkpoint")
    def _restore_checkpoint(self, executor, slot, checkpoint):
        """Restore all state, using the GPU small-state pool when possible."""
        if (
            self.small_gpu is not None
            and getattr(executor, "supports_layer_streaming", False)
            and self.small_gpu.restore(executor, checkpoint.key, slot)
        ):
            names = [
                block.name
                for blocks in self.layout.kv_layers().values()
                for block in blocks
            ]
            if names:
                executor.restore_state(slot, checkpoint, blocks=names)
            executor.positions[slot] = checkpoint.position
            self.stats["small_gpu_hits"] += 1
            return
        executor.restore_state(slot, checkpoint)
        if self.small_gpu is not None:
            self.small_gpu.put(checkpoint.key, checkpoint.payload)

    def _interval(self, length, chunk, parent):
        config = self.config
        if config.checkpoint_interval is None:
            return 0
        if not config.ram_bytes and (self.ssd is None or not config.ssd_bytes):
            return 0
        if config.checkpoint_interval != "auto":
            return config.checkpoint_interval
        if length <= config.checkpoint_min_tokens:
            return 0
        layout = self.layout
        packed = layout.for_prefix(length)
        terminal = sum(b.stored_bytes for b in packed.blocks) + length * 4
        private = (
            sum(b.stored_bytes for b in layout.snapshot(length).blocks) + length * 4
        )
        calibration = config.streaming_cost or StreamingCost()
        rate = config.prefill_tokens_per_second or calibration.prefill_tokens_per_second
        if layout.kv_layers():
            rate = 1 / (1 / rate + length * calibration.attention_seconds_per_pair / 2)
        observed_hits = self.metadata.get(parent, {}).get("hits", 0)
        return config.spacing(
            length,
            chunk=chunk,
            snapshot_bytes=private,
            terminal_bytes=terminal,
            units_per_second=rate,
            observed_hits=observed_hits,
            minimum=config.checkpoint_min_tokens,
        )

    def checkpoint_chunk(self, request, token, chunk):
        """Publish only a committed boundary, never split an execution chunk."""
        if request.cancelled.is_set() or self.config.checkpoint_interval is None:
            return
        self._ensure_layout()
        if request.cache_interval is None:
            request.cache_interval = self._interval(
                len(request.prompt), chunk, request.cache_parent
            )
            request.cache_next_boundary = request.cached_tokens + request.cache_interval
        if not request.cache_interval or request.offset < request.cache_next_boundary:
            return
        if (
            request.offset >= len(request.prompt)
            or request.offset != self.executor.positions[request.slot]
        ):
            raise ValueError("invalid committed checkpoint boundary")
        key = self._capture(
            self.executor, request, token, prompt=True, intermediate=True
        )
        request.cache_next_boundary = request.offset + request.cache_interval
        if self._last_checkpoint is not None and key in self.locations:
            self.stats["chunk_captures"] += 1
        self._last_checkpoint = None

    def _parent_segments(self, request):
        key = request.cache_parent
        if key is None:
            return ()
        parent = self.ram.peek(key)
        if parent is None and self.ssd is not None:
            parent = self.ssd.get(key, mapped=True, refresh=False)
        return parent.segments if parent is not None else ()

    @timed("capture")
    def _capture(self, executor, request, token, *, prompt, intermediate=False):
        self._ensure_layout()
        self._last_checkpoint = None
        slot = request.slot
        if slot is None or (token is None and not intermediate):
            return None
        if prompt:
            tokens = np.asarray(
                request.prompt[: request.offset] if intermediate else request.prompt,
                dtype=np.int32,
            )
            kind = "chunk" if intermediate else "prompt"
        else:
            available = list(request.prompt) + list(request.output)
            position = int(executor.positions[slot])
            if position < 0 or position >= len(available) + 1:
                raise ValueError("request position exceeds its token history")
            tokens = np.asarray(available[:position], dtype=np.int32)
            kind = "turn"
        key = key_for(
            self.namespace,
            self.model,
            self.layout,
            tokens,
            kind,
        )
        if key in self.locations:
            if not intermediate:
                self._reuse(key)
            return key
        layout = self.layout.for_prefix(len(tokens))
        segments = ()
        if (
            layout.packed_position is not None
            and layout.kv_layers()
            and self.config.checkpoint_interval is not None
            and (
                intermediate
                or request.cache_interval
                or request.cache_parent is not None
            )
        ):
            segments, state = capture(
                executor, slot, self.layout, key, tokens, self._parent_segments(request)
            )
        else:
            state = executor.export_state(slot, layout)
        checkpoint = make_checkpoint(
            namespace=self.namespace,
            model=self.model,
            layout=layout,
            tokens=tokens,
            position=len(tokens),
            next_token=token,
            kind=kind,
            state=state,
            segments=segments,
            value=float(len(tokens)),
            created_at=time.time(),
            auxiliary=self._export_auxiliary(slot),
        )
        self.put(
            checkpoint, tiers=("ram", "ssd") if self.config.write_through else ("ram",)
        )
        if segments and key in self.locations:
            request.cache_parent = key
        self._last_checkpoint = checkpoint
        return key

    def capture_prompt(self, executor, request, token):
        self._last_checkpoint = None
        key = self._capture(executor, request, token, prompt=True)
        request.cache_prompt_key = key
        if self._last_checkpoint is not None:
            request.cache_prompt_checkpoint = self._last_checkpoint
        return key

    def capture_turn(self, executor, request, token):
        return self._capture(executor, request, token, prompt=False)

    def _gpu_candidate(self, tokens):
        best = None
        for slot, entry in self.gpu.items():
            if entry.position > len(tokens):
                continue
            if not np.array_equal(entry.tokens, tokens[: entry.position]):
                continue
            if entry.position == len(tokens) and entry.next_token is None:
                continue
            if best is None or (
                entry.position,
                entry.last_used,
            ) > (best[1].position, best[1].last_used):
                best = (slot, entry)
        return best

    def _fetch_cost(self, key):
        # SealKV's dense sink/ring and rounded blocks make a capacity-wide
        # bytes/token average inaccurate, especially for short prefixes.
        if (
            self.cost is not None
            and self.config.kv_bytes_per_token is None
            and self.layout.sealkv_capacity is not None
            and key.length
        ):
            return replace(
                self.cost, kv_bytes_per_token=self.metadata[key]["nbytes"] / key.length
            )
        return self.cost

    def _benefit(self, key, tier, suffix, cost):
        """Estimate exposed transfer on the candidate's first forward.

        Admission sees a single row. The actual group plan is evaluated again
        with all participating rows when the executor launches the batch.
        """
        load = cost.fetch_seconds(tier, key.length)
        config = self.config
        calibration = config.streaming_cost
        saved = cost.recompute_seconds(key.length)
        if calibration is not None and self.has_kv:
            saved += (
                key.length
                * (key.length + 1)
                / 2
                * calibration.attention_seconds_per_pair
            )
        if (
            calibration is not None
            and config.layer_streaming
            and self.prefill_chunk
            and self.owner is self.executor
            and tier in config.streaming_tiers
            and suffix >= max(1, config.streaming_min_suffix)
            and getattr(self.executor, "supports_layer_streaming", False)
            and self.executor.device.info.get("provider") == "cuda"
            and config.kv_bytes_per_token is None
        ):
            meta = self.metadata[key]
            if meta.get("transfer") is None:
                layout = self.layout.for_prefix(key.length)
                layers = list(layout.kv_layers().values())
                step = config.streaming_group_layers
                sizes = [
                    sum(b.stored_bytes for layer in layers[i : i + step] for b in layer)
                    for i in range(0, len(layers), step)
                ]
                ranges = sum(
                    1 if b.ranges is None else len(b.ranges)
                    for layer in layers
                    for b in layer
                )
                meta["transfer"] = sizes, ranges
            sizes, ranges = meta["transfer"]
            size = sum(sizes)
            if size and size >= config.streaming_min_kv_bytes:
                mapped = tier == "ssd" and meta["nbytes"] > config.ram_bytes
                estimate = replace(
                    calibration,
                    prefill_tokens_per_second=cost.prefill_tokens_per_second,
                ).estimate(
                    [(s, s if mapped else 0) for s in sizes],
                    [(key.length, min(suffix, self.prefill_chunk))],
                    ssd_bandwidth=config.ssd_bandwidth,
                    ranges=ranges,
                )
                if estimate["worth_streaming"]:
                    # Apply only the modeled hidden fraction to the configured
                    # transfer cost. Fixed admission and queue costs remain.
                    hidden = estimate["predicted_saving_seconds"] / (
                        estimate["bulk_seconds"] - estimate["compute_seconds"]
                    )
                    if tier == "ram" or mapped:
                        load -= (
                            hidden * size / cost.tiers[tier].bandwidth_bytes_per_second
                        )
        return saved - load

    def _backend_candidate(self, tokens, gpu_position=0):
        candidates = []
        for length, key in self.index.entries(
            tokens,
            accept=lambda candidate: (
                candidate in self.ram
                or (self.ssd is not None and candidate in self.ssd)
            ),
        ):
            if length <= gpu_position:
                continue
            if length == len(tokens) and not self.metadata[key]["predicted"]:
                continue
            tier = "ram" if key in self.ram else "ssd"
            cost = self._fetch_cost(key)
            benefit = float(length)
            if cost is not None:
                benefit = self._benefit(key, tier, len(tokens) - length, cost)
                if benefit <= 0:
                    self.stats["recomputes"] += 1
                    continue
                gpu_saved = cost.recompute_seconds(gpu_position)
                if self.config.streaming_cost is not None and self.has_kv:
                    gpu_saved += (
                        gpu_position
                        * (gpu_position + 1)
                        / 2
                        * self.config.streaming_cost.attention_seconds_per_pair
                    )
                if benefit <= gpu_saved:
                    continue
                if (
                    self.config.arrival_rate
                    and cost.queue_utilization(tier, length, self.config.arrival_rate)
                    >= 1.0
                ):
                    self.stats["recomputes"] += 1
                    continue
            candidates.append((benefit, length, tier == "ram", key.kind, key))
        for _, _, _, _, key in sorted(
            candidates, key=lambda row: row[:4], reverse=True
        ):
            checkpoint, actual = self.get(key)
            if checkpoint is None:
                continue
            if checkpoint.position == len(tokens) and checkpoint.next_token is None:
                continue
            return checkpoint, actual
        return None

    @timed("gpu_evict")
    def _evict_gpu(self, slot, entry, executor=None):
        executor = self.executor if executor is None else executor
        occupied = getattr(executor, "occupied", None)
        if occupied is None:
            occupied = executor.state.occupied
        locations = self.locations.get(entry.key, ())
        capture = "ram" not in locations and "ssd" not in locations
        layout = self.layout.for_prefix(entry.position) if capture else None
        if occupied[slot]:
            state = executor.export_state(slot, layout) if capture else None
            self._release(executor, slot)
        else:
            try:
                self._reclaim(executor, slot, entry.generation)
            except ValueError:
                self.gpu.pop(slot, None)
                self._drop_location(entry.key, "gpu")
                return
            try:
                state = executor.export_state(slot, layout) if capture else None
            finally:
                self._release(executor, slot)
        if capture:
            checkpoint = make_checkpoint(
                namespace=self.namespace,
                model=self.model,
                layout=layout,
                tokens=entry.tokens,
                position=entry.position,
                next_token=entry.next_token,
                kind=entry.key.kind,
                state=state,
                value=float(entry.position),
                created_at=time.time(),
                auxiliary=entry.auxiliary,
            )
            tiers = ("ram", "ssd") if self.config.write_through else ("ram",)
            self.put(checkpoint, tiers=tiers)
        self.gpu.pop(slot, None)
        self._drop_location(entry.key, "gpu")
        self.stats["evictions"] += 1

    def _make_room(self, executor, *, protect=None):
        if executor.has_free_slot():
            return
        while self.gpu:
            candidates = [
                (slot, entry) for slot, entry in self.gpu.items() if slot != protect
            ]
            if not candidates:
                break
            slot, entry = min(
                candidates, key=lambda item: self._score(item[1].key, None)
            )
            self._evict_gpu(slot, entry, executor)
            if executor.has_free_slot():
                return
        raise ValueError("request capacity exhausted")

    def _reclaim(self, executor, slot, generation):
        reclaim = getattr(self.owner, "reclaim", None)
        if reclaim is None:
            return executor.reclaim(slot, generation)
        return reclaim(slot, generation)

    def _retain(self, executor, slot):
        retain = getattr(self.owner, "retain", None)
        if retain is None:
            return executor.retain(slot)
        return retain(slot)

    @timed("gpu_clone")
    def _clone_gpu(self, executor, slot, entry):
        """Copy a retained GPU entry to a free slot, keeping the source warm."""
        if not executor.has_free_slot():
            try:
                self._make_room(executor, protect=slot)
            except ValueError:
                return None
        if not executor.has_free_slot():
            return None
        try:
            destination = self.owner.admit()
            from akas.cache.transfer import copy_slot

            copy_slot(
                executor, slot, destination, self.layout.for_prefix(entry.position)
            )
            self._restore_auxiliary(destination, entry.auxiliary)
        except (OSError, RuntimeError, ValueError, KeyError):
            try:
                self._release(executor, destination)
            except (UnboundLocalError, ValueError, RuntimeError):
                pass
            return None
        self.stats["gpu_copies"] += 1
        return destination

    def _release(self, executor, slot):
        release = getattr(self.owner, "release", None)
        if release is None:
            executor.release(slot)
        else:
            release(slot)

    def admit(self, executor, request):
        if self.layout is None and getattr(
            getattr(executor, "batches", None), "states", None
        ):
            self._ensure_layout()
        tokens = np.asarray(request.prompt, dtype=np.int32)
        gpu = self._gpu_candidate(tokens)
        backend = self._backend_candidate(tokens, gpu[1].position if gpu else 0)
        if gpu is not None and backend is None:
            slot, entry = gpu
            destination = self._clone_gpu(executor, slot, entry)
            if destination is not None:
                slot = destination
            else:
                try:
                    self._reclaim(executor, slot, entry.generation)
                except ValueError:
                    self.gpu.pop(slot, None)
                    self._drop_location(entry.key, "gpu")
                    destination = None
                else:
                    self.gpu.pop(slot, None)
                    self._drop_location(entry.key, "gpu")
                    self._restore_auxiliary(slot, entry.auxiliary)
                    destination = slot
            if destination is not None:
                request.offset = entry.position
                request.cached_tokens = entry.position
                request.cache_tier = "gpu"
                entry.last_used = time.time()
                self._reuse(entry.key)
                self._hit(entry.key, "gpu")
                request.cache_parent = entry.key
                self.stats["avoided_prefill_tokens"] += entry.position
                prompt_key = key_for(
                    self.namespace, self.model, self.layout, tokens, "prompt"
                )
                if prompt_key in self.locations:
                    request.cache_prompt_key = prompt_key
                return slot, (
                    entry.next_token if entry.position == len(tokens) else None
                )
        if backend is not None:
            checkpoint, tier = backend
            self._make_room(executor)
            admitted = None
            try:
                admitted = self.owner.admit()
                slot = admitted
                layout = checkpoint.transfer_layout(self.layout)
                streaming = (
                    self.config.layer_streaming
                    and self.owner is self.executor
                    and getattr(executor, "supports_layer_streaming", False)
                    and bool(self.layout.kv_layers())
                    and checkpoint.position < len(tokens)
                    and len(tokens) - checkpoint.position
                    >= self.config.streaming_min_suffix
                    and tier in self.config.streaming_tiers
                    and layout.stored_kv_bytes > 0
                )
                if streaming:
                    self._restore_small(executor, slot, checkpoint)
                    request.cache_stream = PendingRestore(
                        checkpoint,
                        layout,
                        group_layers=self.config.streaming_group_layers,
                        tier=tier,
                        config=self.config,
                        allocate=self._staging_for,
                    )
                else:
                    self._restore_checkpoint(executor, slot, checkpoint)
                self._restore_auxiliary(slot, checkpoint.auxiliary)
            except (OSError, RuntimeError, ValueError, KeyError):
                self.stats["restore_failures"] += 1
                if admitted is not None:
                    try:
                        self._release(executor, admitted)
                    except (ValueError, RuntimeError):
                        pass
                request.slot = None
                request.cache_stream = None
            else:
                request.offset = checkpoint.position
                request.cached_tokens = checkpoint.position
                request.cache_tier = tier
                request.restored_bytes = checkpoint.nbytes
                request.cache_parent = checkpoint.key
                self._hit(checkpoint.key, tier, checkpoint.nbytes)
                if checkpoint.key.kind == "chunk":
                    self.stats["chunk_hits"] += 1
                self.stats["avoided_prefill_tokens"] += checkpoint.position
                prompt_key = key_for(
                    self.namespace, self.model, self.layout, tokens, "prompt"
                )
                if prompt_key in self.locations:
                    request.cache_prompt_key = prompt_key
                if checkpoint.position == len(tokens):
                    return slot, checkpoint.next_token
                return slot, None
        self._make_room(executor)
        slot = self.owner.admit()
        request.offset = 0
        request.cached_tokens = 0
        self.stats["misses"] += 1
        return slot, None

    def admit_request(self, request):
        return self.admit(self.executor, request)

    def checkpoint_request(self, request, token):
        return self.capture_prompt(self.executor, request, token)

    def _gpu_capacity_available(self, nbytes):
        if self.config.gpu_slots <= 0:
            return False
        if len(self.gpu) >= self.config.gpu_slots:
            return False
        if (
            self.config.gpu_bytes is not None
            and sum(entry.nbytes for entry in self.gpu.values()) + nbytes
            > self.config.gpu_bytes
        ):
            return False
        return True

    def residency(self):
        """Current occupied checkpoint bytes, excluding scratch and active slots."""
        return dict(
            ram=self.ram.nbytes,
            ssd=self.ssd.nbytes if self.ssd is not None else 0,
            gpu=sum(entry.nbytes for entry in tuple(self.gpu.values())),
            small_gpu=self.small_gpu.nbytes if self.small_gpu is not None else 0,
        )

    def _ensure_gpu_capacity(self, executor, nbytes):
        while not self._gpu_capacity_available(nbytes):
            if not self.gpu:
                return False
            slot, entry = min(
                self.gpu.items(), key=lambda item: self._score(item[1].key, None)
            )
            self._evict_gpu(slot, entry, executor)
        return True

    def _gpu_has_key(self, key):
        return any(entry.key == key for entry in self.gpu.values())

    def _gpu_add(self, executor, slot, key, tokens, next_token, *, auxiliary=None):
        if self._gpu_has_key(key):
            return True
        if not self._ensure_gpu_capacity(executor, self.layout.nbytes):
            return False
        generation = self._retain(executor, slot)
        entry = GpuEntry(
            key=key,
            tokens=np.asarray(tokens, dtype=np.int32),
            position=len(tokens),
            next_token=next_token,
            generation=generation,
            nbytes=self.layout.nbytes,
            last_used=time.time(),
            auxiliary=dict(auxiliary or {}),
        )
        self.gpu[slot] = entry
        self._add_location(key, "gpu", tokens=tokens)
        self.metadata.setdefault(
            key,
            dict(
                value=float(len(tokens)),
                nbytes=self.layout.nbytes,
                last_used=entry.last_used,
                predicted=entry.next_token is not None,
                hits=0,
            ),
        )
        return True

    @timed("gpu_install")
    def _install_gpu_checkpoint(self, executor, key, checkpoint):
        if self._gpu_has_key(key):
            return True
        if not self._ensure_gpu_capacity(executor, self.layout.nbytes):
            return False
        try:
            self._make_room(executor)
            slot = self.owner.admit()
            executor.restore_state(slot, checkpoint)
            self._restore_auxiliary(slot, checkpoint.auxiliary)
        except (OSError, RuntimeError, ValueError, KeyError):
            self.stats["restore_failures"] += 1
            try:
                self._release(executor, slot)
            except (UnboundLocalError, ValueError, RuntimeError):
                pass
            return False
        if self.small_gpu is not None:
            self.small_gpu.put(key, checkpoint.payload)
        return self._gpu_add(
            executor,
            slot,
            key,
            checkpoint.tokens,
            checkpoint.next_token,
            auxiliary=checkpoint.auxiliary,
        )

    def warm_gpu(self, checkpoint):
        """Install an immutable checkpoint as a retained GPU cache entry."""
        self._ensure_layout()
        if self._gpu_has_key(checkpoint.key):
            return checkpoint.key
        self._make_room(self.executor)
        slot = self.owner.admit()
        try:
            self.executor.restore_state(slot, checkpoint)
            self._restore_auxiliary(slot, checkpoint.auxiliary)
            if self.small_gpu is not None:
                self.small_gpu.put(checkpoint.key, checkpoint.payload)
        except BaseException:
            self._release(self.executor, slot)
            raise
        if not self._gpu_add(
            self.executor,
            slot,
            checkpoint.key,
            checkpoint.tokens,
            checkpoint.next_token,
            auxiliary=checkpoint.auxiliary,
        ):
            self._release(self.executor, slot)
            raise ValueError("GPU cache cannot retain the checkpoint")
        return checkpoint.key

    def complete(self, executor, request, *, cancelled=False):
        slot = request.slot
        if slot is None:
            return
        if cancelled:
            self._release(executor, slot)
            request.slot = None
            return
        token = request.output[-1] if request.output else None
        if token is None:
            self._release(executor, slot)
            request.slot = None
            return
        self._ensure_layout()
        turn_tokens = np.asarray(
            list(request.prompt) + list(request.output[:-1]), dtype=np.int32
        )
        # With one generated token, decode has not advanced any state. Retain
        # the live slot under the existing boundary instead of a second export.
        if len(request.output) == 1:
            key = request.cache_prompt_key or request.cache_parent
            if key is not None and key.length == len(request.prompt):
                if self._gpu_has_key(key) or not self._gpu_add(
                    executor,
                    slot,
                    key,
                    turn_tokens,
                    token,
                    auxiliary=self._export_auxiliary(slot),
                ):
                    self._release(executor, slot)
                request.slot = None
                return
        turn_key = self._capture(executor, request, token, prompt=False)
        if turn_key is None:
            turn_key = key_for(
                self.namespace, self.model, self.layout, turn_tokens, "turn"
            )
        if self._gpu_has_key(turn_key):
            self._release(executor, slot)
            request.slot = None
            return

        prompt_key = request.cache_prompt_key
        prompt = request.cache_prompt_checkpoint
        if prompt is None and prompt_key is not None:
            prompt, _ = self.get(prompt_key)
        if self.config.gpu_slots == 1:
            # A prompt-boundary entry serves repeated prompts and the prompt
            # prefix of later turns. The completion state stays in RAM/SSD.
            if prompt_key is not None and self._gpu_has_key(prompt_key):
                self._release(executor, slot)
                request.slot = None
            elif prompt is not None:
                self._release(executor, slot)
                request.slot = None
                self._install_gpu_checkpoint(executor, prompt_key, prompt)
            elif self._gpu_add(
                executor,
                slot,
                turn_key,
                turn_tokens,
                token,
                auxiliary=self._export_auxiliary(slot),
            ):
                request.slot = None
        else:
            if self._gpu_capacity_available(self.layout.nbytes) and self._gpu_add(
                executor,
                slot,
                turn_key,
                turn_tokens,
                token,
                auxiliary=self._export_auxiliary(slot),
            ):
                request.slot = None
            if prompt is not None and not self._gpu_has_key(prompt_key):
                self._install_gpu_checkpoint(executor, prompt_key, prompt)
        if request.slot is not None:
            self._release(executor, slot)
            request.slot = None

    def finish_request(self, request, *, cancelled=False):
        try:
            return self.complete(self.executor, request, cancelled=cancelled)
        finally:
            self._last_checkpoint = None
            request.cache_prompt_checkpoint = None
            request.cache_stream = None
            request.cache_parent = None

    def close(self):
        if self.closed:
            return
        for slot, entry in list(self.gpu.items()):
            self._evict_gpu(slot, entry)
        self.gpu.clear()
        if self.small_gpu is not None:
            self.small_gpu.close()
        for staging in self.staging.values():
            if staging is not None:
                staging.close()
        self.staging.clear()
        super().close()
