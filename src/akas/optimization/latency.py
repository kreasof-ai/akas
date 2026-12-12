"""Cross-model operation latency winners, independent of model history."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

SCHEMA = "akas.operation-latency.v1"


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _device_name(device):
    if device is None:
        return ""
    if isinstance(device, str):
        return device
    return str(device.get("name") or device.get("arch") or "")


class OperationLatencyHistory:
    """Persistent best schedule per operation signature and hardware target.

    Entries are keyed by operation kind, semantic parameters, provider, target
    and device.  Model identity is deliberately absent: a later workload or
    model with the same operation signature can reuse the measured winner.
    """

    def __init__(self, root=None, *, device=None):
        if root is None:
            root = os.environ.get("AKAS_OPERATION_LATENCY", "build/operation-latency")
        self.root = Path(root)
        self.path = self.root / "winners.json"
        self.device = _device_name(device)
        self._entries = self._load()

    def _load(self):
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        if data.get("schema") != SCHEMA:
            return {}
        return {
            entry["key"]: entry
            for entry in data.get("entries", ())
            if isinstance(entry, dict) and "key" in entry
        }

    @staticmethod
    def _key(operation, parameters, provider, target, device):
        payload = dict(
            operation=str(operation),
            parameters=_canonical(parameters),
            provider=str(provider),
            target=str(target),
            device=_device_name(device),
        )
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def record(
        self,
        operation,
        parameters,
        schedule,
        seconds,
        *,
        provider,
        target,
        device=None,
        metadata=None,
    ):
        """Retain ``schedule`` when it is the fastest valid observation."""
        if not isinstance(schedule, dict) or not schedule:
            raise ValueError("operation latency schedule must be a mapping")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("operation latency must be positive and finite")
        device = self.device if device is None else _device_name(device)
        key = self._key(operation, parameters, provider, target, device)
        previous = self._entries.get(key)
        if previous is not None and previous["latency_seconds"] <= seconds:
            return False
        entry = dict(
            key=key,
            operation=str(operation),
            parameters=_canonical(parameters),
            provider=str(provider),
            target=str(target),
            device=device,
            schedule=_canonical(schedule),
            latency_seconds=float(seconds),
            metadata=_canonical(metadata or {}),
            updated_at=time.time(),
        )
        self._entries[key] = entry
        self._write()
        return True

    def best(self, operation, parameters, *, provider, target, device=None):
        """Return the winning observation for an exact operation signature."""
        device = self.device if device is None else _device_name(device)
        key = self._key(operation, parameters, provider, target, device)
        entry = self._entries.get(key)
        return None if entry is None else json.loads(json.dumps(entry))

    def profile(self, requirements, *, provider, target, device=None):
        """Export matching winners as a Tensor schedule profile."""
        from tensor.compiler.search import ScheduleProfile

        device = self.device if device is None else _device_name(device)
        if hasattr(requirements, "items"):
            items = []
            for key, value in requirements.items():
                # Accept Graph.requirements() (key -> (kind, parameters)) as
                # well as an explicit iterable/mapping of operation pairs.
                if (
                    isinstance(value, tuple)
                    and len(value) == 2
                    and isinstance(value[0], str)
                    and isinstance(value[1], dict)
                ):
                    items.append(value)
                else:
                    items.append((key, value))
        else:
            items = requirements
        entries = []
        for operation, parameters in items:
            best = self.best(
                operation,
                parameters,
                provider=provider,
                target=target,
                device=device,
            )
            if best is None:
                continue
            entries.append(
                dict(
                    operation=operation,
                    parameters=best["parameters"],
                    schedule=best["schedule"],
                )
            )
        return ScheduleProfile(
            dict(
                schema="tensor.schedule-profile.v1",
                provider=provider,
                target=target,
                entries=entries,
            )
        )

    def _write(self):
        self.root.mkdir(parents=True, exist_ok=True)
        payload = dict(
            schema=SCHEMA,
            entries=[self._entries[key] for key in sorted(self._entries)],
        )
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
        os.replace(temporary, self.path)
