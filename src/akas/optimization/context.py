"""User intent and identities; no inference schedules are user requirements."""

from dataclasses import dataclass, asdict
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import re

from akas.benchmarking.workload import load, VISION_PROTOCOL


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def duration(value):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(s|m|h|d)?", str(value))
    if not match:
        raise ValueError("budget must be a positive duration such as 30m or 4h")
    seconds = (
        float(match[1]) * {None: 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
    )
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("budget must be positive")
    return seconds


def measurement_limits():
    """Freeze measurement controls in both matrix and configuration identities."""
    import os

    return dict(
        shape_timeout_seconds=float(os.environ.get("AKAS_SHAPE_TIMEOUT", "0")),
        http_timeout_seconds=os.environ.get("AKAS_HTTP_TIMEOUT"),
    )


def symbol(name):
    module, separator, attribute = name.partition(":")
    if not separator:
        raise ValueError("custom definition must be module:class")
    return getattr(import_module(module), attribute)


def discover(checkpoint, definition=None):
    """Families declare their checkpoint types; the coordinator has no model table."""
    if definition:
        return (
            definition
            if isinstance(definition, str)
            else definition.__module__ + ":" + definition.__name__
        )
    from pkgutil import iter_modules
    import akas.models
    from akas.models.definition import Definition

    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        config = json.loads((checkpoint / "config.json").read_text())
        architecture = config.get("text_config", config).get("model_type")
    else:
        from akas.checkpoints.gguf import GGUF

        architecture = GGUF(checkpoint).architecture
    found = set()
    for entry in iter_modules(akas.models.__path__):
        if entry.ispkg and not entry.name.startswith("_"):
            family = import_module(f"akas.models.{entry.name}")
            for name in getattr(family, "__all__", ()):
                candidate = getattr(family, name)
                if isinstance(candidate, type) and issubclass(candidate, Definition):
                    if architecture in getattr(
                        candidate, "checkpoint_architectures", ()
                    ):
                        found.add(candidate)
    if len(found) != 1:
        raise ValueError(
            f"no unambiguous model declaration for {architecture!r}; supply --definition for a custom model"
        )
    candidate = found.pop()
    return candidate.__module__ + ":" + candidate.__name__


def workload(value="standard-v1"):
    data = dict(value) if isinstance(value, dict) else load(value)
    if data.get("protocol") == VISION_PROTOCOL:
        from akas.benchmarking.vision import validate

        return validate(data)
    for key in ("batches", "prefix_tokens"):
        values = data.get(key)
        if (
            not isinstance(values, list)
            or not values
            or any(type(v) is not int or v < 1 for v in values)
        ):
            raise ValueError(f"workload {key} must contain positive integers")
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate workload {key}")
    if data.get("decision"):
        if data.get("output_tokens") != 1:
            raise ValueError("decision workload needs one forward pass per request")
        return data
    if type(data.get("output_tokens")) is not int or data["output_tokens"] < 2:
        raise ValueError("workload needs at least two output tokens")
    for name in ("early_eos", "prefix_cache", "cpu_offload"):
        if data.get(name, False) is not False:
            raise ValueError(f"this workload requires {name}=false")
    if (
        data.get("cached_prefix_tokens", 0) != 0
        or data.get("sampling", {}).get("temperature", 0) != 0
    ):
        raise ValueError("optimization currently uses empty-cache greedy requests")
    return data


@dataclass(frozen=True)
class Context:
    checkpoint: str
    definition: str
    workload: dict
    backend: str = "auto"
    device: int = 0
    memory_bytes: int | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    kv_dtype: str | None = None
    mode: str = "auto"
    reference_factory: str | None = None
    reference_source: str | None = None
    cache_sources: tuple = ()
    operation_search_budget: int = 2
    forward_options: dict | None = None

    def __post_init__(self):
        workload(self.workload)
        if self.mode not in ("auto", "ar", "mtp", "vision") or self.kv_dtype not in (
            None,
            "float16",
            "bfloat16",
            "fp8",
            "nvfp4",
            "sealkv",
        ):
            raise ValueError("invalid generation mode or cache precision")
        if self.mode == "vision":
            if (
                self.workload.get("protocol") != VISION_PROTOCOL
                or not self.reference_factory
                or not self.reference_source
                or self.kv_dtype is not None
            ):
                raise ValueError(
                    "vision optimization requires the image workload, an independent reference factory and source"
                )
            if (
                type(self.operation_search_budget) is not int
                or self.operation_search_budget < 1
            ):
                raise ValueError(
                    "fixed-forward search requires a positive operation budget"
                )
            if self.forward_options is not None and not isinstance(
                self.forward_options, dict
            ):
                raise ValueError("fixed-forward options must be an object")
        elif self.workload.get("protocol") == VISION_PROTOCOL:
            raise ValueError("image workload requires vision mode")
        if (
            self.backend not in ("auto", "cuda", "webgpu", "hip")
            or type(self.device) is not int
            or self.device < 0
        ):
            raise ValueError("invalid backend or device")
        for name in ("memory_bytes", "ttft_ms", "tpot_ms"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_options(cls, args):
        checkpoint = args.model.resolve()
        return cls(
            str(checkpoint),
            discover(checkpoint, args.definition),
            workload(args.workload),
            args.backend,
            args.device,
            None if args.memory_gib is None else args.memory_gib * 1024**3,
            args.ttft_ms,
            args.tpot_ms,
            args.kv_cache,
            args.mode,
            getattr(args, "reference_factory", None),
            str(args.reference_source.resolve())
            if getattr(args, "reference_source", None)
            else None,
            tuple(str(path.resolve()) for path in getattr(args, "cache_source", ())),
            getattr(args, "operation_search_budget", 2),
            getattr(args, "forward_options", None),
        )

    def metadata(self):
        result = asdict(self)
        if self.mode != "vision":
            result.pop("reference_factory")
            result.pop("reference_source")
            result.pop("cache_sources")
            result.pop("operation_search_budget")
            result.pop("forward_options")
        else:
            result["cache_sources"] = list(self.cache_sources)
            result["forward_options"] = dict(self.forward_options or {})
        return result


def source_root():
    checkout = Path(__file__).resolve().parents[3]
    return (
        checkout
        if (checkout / "src/akas").is_dir()
        else Path(__file__).resolve().parents[1]
    )


def dependency_sources():
    """Snapshot Tensor when the worker uses the sibling source checkout."""
    import tensor

    checkout = (source_root().parent / "tensor").resolve()
    if Path(tensor.__file__).resolve().is_relative_to(checkout / "src" / "tensor"):
        return {"tensor": checkout}
    return {}
