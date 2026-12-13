"""Exact, device-local performance goals for qualified operation search."""

from dataclasses import dataclass
import math


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class EfficiencyTarget:
    operation: str
    parameters: dict
    contract: str
    phase: str
    provider: str
    target: str
    device: str
    flops: float | None = None
    peak_flops: float | None = None
    min_mfu: float | None = None
    logical_bytes: float | None = None
    peak_bytes: float | None = None
    min_mbu: float | None = None
    reference: str | None = None
    reference_seconds: float | None = None
    min_relative: float | None = None

    def __post_init__(self):
        if not isinstance(self.parameters, dict) or not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.operation,
                self.contract,
                self.phase,
                self.provider,
                self.target,
                self.device,
            )
        ):
            raise ValueError("efficiency targets require an exact operation and device")
        for work, peak, minimum in (
            (self.flops, self.peak_flops, self.min_mfu),
            (self.logical_bytes, self.peak_bytes, self.min_mbu),
        ):
            if (work, peak, minimum) != (None, None, None) and not (
                _positive(work)
                and _positive(peak)
                and _positive(minimum)
                and minimum <= 1
            ):
                raise ValueError(
                    "expected work, per-second peak and utilization in (0, 1]"
                )
        if (self.reference, self.reference_seconds, self.min_relative) != (
            None,
            None,
            None,
        ) and not (
            isinstance(self.reference, str)
            and self.reference.strip()
            and _positive(self.reference_seconds)
            and _positive(self.min_relative)
        ):
            raise ValueError("expected measured reference, seconds and relative target")
        if not self._metrics():
            raise ValueError("empty efficiency target")

    def _metrics(self):
        metrics = {}
        if self.min_mfu:
            metrics["mfu"] = (self.flops / self.peak_flops, self.min_mfu)
        if self.min_mbu:
            metrics["mbu"] = (self.logical_bytes / self.peak_bytes, self.min_mbu)
        if self.min_relative:
            metrics["relative"] = (self.reference_seconds, self.min_relative)
        return metrics

    def deadline(self):
        return min(ideal / minimum for ideal, minimum in self._metrics().values())

    def report(self, seconds):
        return dict(
            met=seconds <= self.deadline(),
            deadline_seconds=self.deadline(),
            **{name: ideal / seconds for name, (ideal, _) in self._metrics().items()},
        )


def match_target(targets, **signature):
    matches = [
        row
        for row in targets
        if all(getattr(row, key) == value for key, value in signature.items())
    ]
    if len(matches) > 1:
        raise ValueError("duplicate efficiency target")
    return matches[0] if matches else None


def with_reference(goal, signature, timing, minimum):
    from dataclasses import replace

    relative = dict(
        reference=timing["library"],
        reference_seconds=timing["median_seconds"],
        min_relative=minimum,
    )
    return (
        replace(goal, **relative) if goal else EfficiencyTarget(**signature, **relative)
    )
