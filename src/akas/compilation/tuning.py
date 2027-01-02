"""Correctness-qualified beam search over operation-owned spaces and workloads."""

import math
import statistics
from dataclasses import dataclass, field

from akas.kernels.registry import candidates, select
from akas.compilation.efficiency import EfficiencyTarget, match_target, with_reference
from akas.compilation import upstream
from akas.parallel import kernel_requirements


@dataclass(frozen=True)
class Workload:
    name: str
    parameters: dict = field(default_factory=dict)
    # Passed through to the measurer (e.g. ragged lengths or cache positions).
    inputs: object = None


@dataclass(frozen=True)
class Measurement:
    seconds: float
    correct: bool

    @property
    def valid(self):
        return self.correct is True and math.isfinite(self.seconds) and self.seconds > 0


@dataclass(frozen=True)
class Result:
    implementation: str
    schedule: dict
    score: float
    measurements: tuple[float, ...]
    trials: int

    def profile(self, kind, parameters, *, provider, target):
        from tensor.compiler.search import ScheduleProfile

        return ScheduleProfile(
            dict(
                schema="tensor.schedule-profile.v1",
                provider=provider,
                target=target,
                entries=[
                    dict(
                        operation=kind,
                        parameters=parameters,
                        schedule={
                            **self.schedule,
                            "implementation": self.implementation,
                        },
                    )
                ],
            )
        )


def _hint(history, kind, parameters, reuse, **hardware):
    if history is None:
        return None
    if reuse:
        return history.seed(kind, parameters, **hardware)
    exact = history.best(kind, parameters, **hardware)
    return exact["schedule"] if exact else None


def _variants(kind, parameters, baseline, hint, **options):
    """A bounded tile may be legal even if the full-chunk default is not."""
    variants = list(candidates(kind, parameters, **options))
    for schedule in (baseline, hint):
        if not schedule or not schedule.get("implementation"):
            continue
        preferred = schedule["implementation"]
        if any(item.identifier == preferred for item in variants):
            continue
        axes = {k: v for k, v in schedule.items() if k != "implementation"}
        for item in candidates(kind, {**parameters, **axes}, **options):
            if item.identifier != preferred:
                continue
            space = dict(item.space)
            if any(k not in space or v not in space[k] for k, v in axes.items()):
                continue
            protected = parameters if item.semantic_keys is None else item.semantic_keys
            if set(axes).intersection(protected):
                continue
            variants.append(item)
    return variants


def tune(
    kind,
    parameters,
    workloads,
    measure,
    *,
    contract,
    provider="cuda",
    phase="forward",
    target,
    budget=32,
    width=8,
    catalog=None,
    baseline=None,
    checkpoint=None,
    cover_implementations=False,
    on_skip=None,
    latency_history=None,
    device=None,
    reuse=True,
    deadline=None,
    complete_workloads=False,
):
    """Minimize the worst slowdown versus the default on representative workloads.

    The measurer compiles, checks against a reference, times, and releases each
    candidate. Failed correctness rejects the candidate across the entire set.
    The returned target-bound profile can be passed directly to forward.plan.
    When ``cover_implementations`` is true, the budget is raised to give every
    registered implementation family at least one measured attempt.
    """
    from tensor.compiler.search import ScheduleSearch

    workloads = tuple(workloads)
    if type(complete_workloads) is not bool:
        raise ValueError("complete_workloads must be boolean")
    if not workloads or type(budget) is not int or budget <= 0:
        raise ValueError("tuning requires workloads and a positive candidate budget")
    options = dict(
        contract=contract,
        provider=provider,
        phase=phase,
        target=target,
        catalog=catalog,
    )
    # Workload geometry can qualify a variant even when it is absent from the
    # common semantic selector (for example, every workload has a large batch).
    first_geometry = {**parameters, **workloads[0].parameters}
    winner = _hint(
        latency_history,
        kind,
        first_geometry,
        reuse,
        provider=provider,
        target=target,
        device=device,
    )
    variants = _variants(kind, first_geometry, baseline, winner, **options)
    if not variants:
        raise ValueError("no compatible tuning candidates")
    if len({item.identifier for item in variants}) != len(variants):
        raise ValueError("tuning implementation identifiers must be unique")
    if cover_implementations:
        budget = max(budget, len(variants))
    baselines, baseline_modules = [], []
    for workload in workloads:
        p = {**parameters, **workload.parameters}
        preset = {} if baseline is None else dict(baseline)
        preferred = preset.pop("implementation", None)
        protected = set(p) if baseline is None else set(parameters)
        if preferred is not None:
            candidate = select(kind, {**p, **preset}, preferred=preferred, **options)
            if candidate.semantic_keys is not None:
                protected = set(candidate.semantic_keys)
        if set(preset) & protected:
            raise ValueError("baseline schedule cannot override semantic parameters")
        base = select(kind, {**p, **preset}, preferred=preferred, **options)
        measured = measure(base, {**p, **preset}, workload)
        if not measured.valid:
            raise ValueError(f"invalid reference measurement: {workload.name}")
        baselines.append(measured.seconds)
        baseline_modules.append(base.identifier)
    # Automatic references need the qualified baseline's concrete buffer ABI.
    if callable(deadline):
        deadline = deadline()
    if deadline is not None and (not math.isfinite(deadline) or deadline <= 0):
        raise ValueError("expected a positive finite operation deadline")
    spaces, seeds, by_family = {}, [], {}
    for item in variants:
        fixed = set(parameters) | {
            name for workload in workloads for name in workload.parameters
        }
        axes = {
            name: values
            for name, values in dict(item.space).items()
            if name not in fixed
        } or {"_default": (True,)}
        protected = (
            set(parameters) if item.semantic_keys is None else set(item.semantic_keys)
        )
        protected |= {name for w in workloads for name in w.parameters}
        if set(axes) & protected:
            raise ValueError("schedule axes cannot replace semantic parameters")
        spaces[item.identifier] = axes
        seeds.append(
            dict(
                family=item.identifier,
                **{axis: values[0] for axis, values in axes.items()},
            )
        )
        by_family[item.identifier] = item
    # Continue from the qualified incumbent instead of restarting its family
    # at the first value of every axis. Other implementation families keep
    # their own seeds so a different algorithm can still win.
    if (
        baseline is not None
        and len(set(baseline_modules)) == 1
        and baseline_modules[0] in by_family
    ):
        family = baseline_modules[0]
        defaults = dict(by_family[family].defaults)
        axes = spaces[family]
        incumbent = {
            axis: baseline.get(axis, defaults.get(axis, values[0]))
            for axis, values in axes.items()
        }
        if all(value in axes[axis] for axis, value in incumbent.items()):
            seeds = [
                dict(family=family, **incumbent),
                *(seed for seed in seeds if seed["family"] != family),
            ]
    reused = False
    if winner is not None:
        from akas.optimization.latency import length_class

        family = winner.get("implementation")
        if family in spaces:
            axes = spaces[family]
            defaults = dict(by_family[family].defaults)
            candidate = {
                axis: winner.get(axis, defaults.get(axis, values[0]))
                for axis, values in axes.items()
            }
            if all(candidate[axis] in axes[axis] for axis in axes) and not set(
                winner
            ).difference(axes, {"implementation"}):
                # A different KV extent can change the optimal split and
                # pipeline even though the inner tile itself is reusable.
                reused = reuse and length_class(kind) in ("invariant", "stateful")
                seeds = [
                    dict(family=family, **candidate),
                    *(seed for seed in seeds if seed["family"] != family),
                ]
    search = ScheduleSearch(seeds, spaces=spaces, width=width)
    # Scalar progress events omit per-position output hashes, images and raw
    # samples. Only a complete operation trace may be reused in this mode.
    if complete_workloads:
        checkpoint = None
        reused = False
    events = []
    signature = None
    if checkpoint is not None:
        import hashlib
        import json
        from pathlib import Path
        from akas.benchmarking.provenance import write

        checkpoint = Path(checkpoint)
        signature = hashlib.sha256(
            json.dumps(
                dict(
                    kind=kind,
                    parameters=parameters,
                    spaces=spaces,
                    seeds=seeds,
                    width=width,
                    contract=contract,
                    provider=provider,
                    target=target,
                    phase=phase,
                    baseline=baseline,
                    workloads=[
                        dict(name=w.name, parameters=w.parameters) for w in workloads
                    ],
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if (
                saved.get("schema") != "akas.search-progress.v1"
                or saved.get("identity") != signature
            ):
                raise ValueError("search checkpoint identity mismatch")
            events = saved["events"]
            checksum = hashlib.sha256(
                json.dumps(events, sort_keys=True).encode()
            ).hexdigest()
            if saved.get("sha256") != checksum:
                raise ValueError("search checkpoint checksum mismatch")
    # Keep the established dispatch when search seeds are worse. A search space
    # need not contain the factory's default schedule as an explicit candidate.
    best = (
        Result(
            baseline_modules[0],
            {}
            if baseline is None
            else {k: v for k, v in baseline.items() if k != "implementation"},
            1.0,
            tuple(baselines),
            0,
        )
        if len(set(baseline_modules)) == 1
        else None
    )
    if len(variants) == 1 and not variants[0].space and best is not None:
        return best
    import os

    if (
        budget == 1
        and not cover_implementations
        and os.environ.get("AKAS_SKIP_AUTOTUNE") == "1"
        and best is not None
    ):
        return best
    resumed = bool(events)
    trials = 0
    while trials < budget:
        # A transferred schedule is only a hint. It must independently pass
        # and preserve every baseline on this geometry. Otherwise explore the
        # full beam. Coverage mode still visits all implementation families.
        if not resumed and trials >= (len(variants) if cover_implementations else 1):
            if deadline is None:
                if reused:
                    break
            elif best is not None and max(best.measurements) <= deadline:
                break
        try:
            config = search.next()
        except StopIteration:
            break
        trials += 1
        item = by_family[config["family"]]
        schedule = {k: v for k, v in config.items() if k not in ("family", "_default")}
        if (
            complete_workloads
            and all(candidate == item.identifier for candidate in baseline_modules)
            and schedule
            == {k: v for k, v in (baseline or {}).items() if k != "implementation"}
        ):
            # The control itself can be an explicit beam seed. Reuse its
            # single set of measurements instead of ranking a duplicate.
            times, recorded_score = baselines, 1.0
        elif trials <= len(events):
            event = events[trials - 1]
            if event["config"] != config:
                raise ValueError("search checkpoint frontier mismatch")
            times = event["times"]
            recorded_score = event["score"]
        else:
            times = []
            for workload in workloads:
                p = {**parameters, **workload.parameters, **schedule}
                if not item.compatible(
                    kind,
                    p,
                    contract=contract,
                    provider=provider,
                    phase=phase,
                    target=target,
                ):
                    if on_skip is not None:
                        on_skip(item)
                    break
                measured = measure(item, p, workload)
                if not measured.valid:
                    break
                times.append(measured.seconds)
                if (
                    not complete_workloads
                    and measured.seconds > baselines[len(times) - 1]
                ):
                    break
            recorded_score = (
                max(value / base for value, base in zip(times, baselines))
                if len(times) == len(workloads)
                else None
            )
            if checkpoint is not None:
                events.append(dict(config=config, times=times, score=recorded_score))
                checksum = hashlib.sha256(
                    json.dumps(events, sort_keys=True).encode()
                ).hexdigest()
                write(
                    checkpoint,
                    dict(
                        schema="akas.search-progress.v1",
                        identity=signature,
                        events=events,
                        sha256=checksum,
                    ),
                )
        if trials == 1 and (recorded_score is None or recorded_score > 1):
            reused = False
        if recorded_score is None:
            continue
        search.record(config, recorded_score)
        score = max(value / baseline for value, baseline in zip(times, baselines))
        if score <= 1 and (
            best is None or (score, sum(times)) < (best.score, sum(best.measurements))
        ):
            best = Result(item.identifier, schedule, score, tuple(times), trials)
    if best is None:
        raise ValueError(
            "no correctness-qualified candidate preserved every workload baseline"
        )
    from dataclasses import replace

    # Resumed timings steer exploration; the selected schedule must qualify and
    # time again before it can replace the current, freshly measured baseline.
    if resumed and best.trials:
        candidate = by_family[best.implementation]
        measurements = tuple(
            measure(candidate, {**parameters, **w.parameters, **best.schedule}, w)
            for w in workloads
        )
        if all(
            m.valid and m.seconds <= base for m, base in zip(measurements, baselines)
        ):
            best = replace(
                best,
                measurements=tuple(m.seconds for m in measurements),
                score=max(m.seconds / base for m, base in zip(measurements, baselines)),
            )
        elif len(set(baseline_modules)) == 1:
            best = Result(
                baseline_modules[0],
                {}
                if baseline is None
                else {k: v for k, v in baseline.items() if k != "implementation"},
                1.0,
                tuple(baselines),
                0,
            )
        else:
            raise ValueError("resumed winner failed fresh qualification")
    return replace(best, trials=trials)


@dataclass(frozen=True)
class SearchSettings:
    """Bounded compile-time search; no tuning hooks are required from a model."""

    budget: int = 8
    width: int = 4
    warmup: int = 1
    samples: int = 3
    repeats: int = 3
    cache_working_set_bytes: int = 0
    cover_implementations: bool = False
    reuse: bool = True
    only: tuple[str, ...] = ()
    efficiency: tuple[EfficiencyTarget, ...] = ()
    matmul_relative: float | None = None
    upstream_relative: dict[str, float] = field(default_factory=dict)
    hip_events: bool = False
    decode_positions: tuple[int, ...] = ()
    hip_sequence: bool = False

    def __post_init__(self):
        upstream.validate_operations(self.upstream_relative)
        if self.matmul_relative is not None and "matmul" in self.upstream_relative:
            raise ValueError("duplicate upstream matmul target")
        for minimum in self.references().values():
            if (
                type(minimum) not in (float, int)
                or not math.isfinite(minimum)
                or minimum <= 0
            ):
                raise ValueError("upstream relative target must be positive and finite")
        if isinstance(self.only, list):
            object.__setattr__(self, "only", tuple(self.only))
        if not isinstance(self.efficiency, (tuple, list)):
            raise ValueError("expected a sequence of efficiency targets")
        goals = tuple(
            EfficiencyTarget(**row) if isinstance(row, dict) else row
            for row in self.efficiency
        )
        if not all(isinstance(row, EfficiencyTarget) for row in goals):
            raise ValueError("invalid efficiency target")
        object.__setattr__(self, "efficiency", goals)
        for name in ("budget", "width", "samples", "repeats"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"search {name} must be a positive integer")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("search warmup must be nonnegative")
        if (
            type(self.cache_working_set_bytes) is not int
            or self.cache_working_set_bytes < 0
        ):
            raise ValueError("search cache working-set bytes must be nonnegative")
        if type(self.cover_implementations) is not bool:
            raise ValueError("search cover_implementations must be boolean")
        if isinstance(self.decode_positions, list):
            object.__setattr__(self, "decode_positions", tuple(self.decode_positions))
        positions = self.decode_positions
        if (
            not isinstance(positions, tuple)
            or len(positions) > 32
            or any(type(n) is not int or n < 0 for n in positions)
            or tuple(sorted(set(positions))) != positions
            or positions
            and (
                not self.cover_implementations
                or not self.cache_working_set_bytes
                or self.references()
                or self.efficiency
            )
        ):
            raise ValueError(
                "expected up to 32 increasing decode positions with conditioned coverage"
            )
        if type(self.hip_events) is not bool or (
            self.hip_events
            and (
                not self.cache_working_set_bytes or self.references() or self.efficiency
            )
        ):
            raise ValueError(
                "HIP event search requires conditioning and no external timing targets"
            )
        if type(self.hip_sequence) is not bool or (
            self.hip_sequence
            and (
                self.hip_events
                or positions
                or not self.cache_working_set_bytes
                or not self.cover_implementations
                or self.references()
                or self.efficiency
            )
        ):
            raise ValueError(
                "HIP sequences require conditioned coverage and isolated timing"
            )
        if (
            type(self.reuse) is not bool
            or not isinstance(self.only, tuple)
            or not all(isinstance(k, str) and k for k in self.only)
        ):
            raise ValueError("expected boolean reuse and a tuple of operation names")

    def references(self):
        requested = dict(self.upstream_relative)
        if self.matmul_relative is not None:
            requested["matmul"] = self.matmul_relative
        return requested

    def timer(self):
        from tensor.compiler import tuning

        return tuning.measure_hip if self.hip_events else tuning.measure


def regional_timing(timing):
    """Verify raw intervals and return the comparison protocol and counts."""

    def valid(seconds):
        return type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0

    metric = timing["metric"]
    counts = tuple(timing[k] for k in ("warmup", "samples", "repeats"))
    warmup, samples, repeats = counts
    if (
        any(type(n) is not int for n in counts)
        or warmup < 0
        or samples < 1
        or repeats < 1
    ):
        raise ValueError("invalid regional timing counts")
    if metric == "gpu_seconds" and timing.get("protocol") == "hip-stream-events-v1":
        raw = timing.get("intervals_seconds", ())
        if (
            not isinstance(raw, (list, tuple))
            or len(raw) != samples
            or any(
                not isinstance(row, (list, tuple))
                or len(row) != repeats
                or not all(map(valid, row))
                for row in raw
            )
            or [sum(row) / repeats for row in raw] != timing.get(metric)
            or not valid(timing.get("median_gpu_seconds"))
            or timing.get("median_gpu_seconds") != timing.get("median_seconds")
        ):
            raise ValueError("invalid regional HIP event intervals")
    elif (
        metric == "per_call_seconds"
        and timing.get("protocol") == "hip-graph-sequence-v1"
    ):
        from tensor.compiler.hip.working_set import sequence_length

        calls = sequence_length(
            timing.get("input_bytes"),
            timing.get("output_bytes"),
            timing.get("target_bytes"),
        )
        raw = timing.get("graph_seconds")
        intervals = timing.get("intervals_seconds")
        if (
            timing.get("execution") != "disjoint-graph"
            or type(timing.get("calls")) is not int
            or timing["calls"] != calls
            or type(timing.get("verified_outputs")) is not int
            or timing.get("verified_outputs") != 2 * calls
            or not isinstance(intervals, list)
            or len(intervals) != samples
            or any(
                not isinstance(row, list)
                or len(row) != repeats
                or not all(map(valid, row))
                for row in intervals
            )
            or [sum(row) / repeats for row in intervals] != raw
            or not isinstance(raw, list)
            or len(raw) != samples
            or not all(map(valid, raw))
            or [v / calls for v in raw] != timing.get(metric)
        ):
            raise ValueError("invalid regional HIP sequence intervals")
        counts += (
            calls,
            timing["input_bytes"],
            timing["output_bytes"],
            timing["target_bytes"],
        )
    elif metric != "completed_seconds" or "protocol" in timing:
        raise ValueError("invalid regional timing protocol")
    values = timing.get(metric, ())
    if (
        not isinstance(values, (list, tuple))
        or len(values) != samples
        or not all(map(valid, values))
        or not valid(timing.get("median_seconds"))
        or statistics.median(values) != timing["median_seconds"]
    ):
        raise ValueError("invalid regional timing samples")
    return metric, *counts


def _decode_case(base, position, cases, recipe):
    """Keep one large KV fixture and one independent output per position."""
    from dataclasses import replace

    import numpy as np

    if position not in cases:
        case = recipe()
        if (
            case.arguments.keys() != base.arguments.keys()
            or case.expected.keys() != case.arguments.keys()
            or case.arguments["positions"].size != 1
            or case.arguments["positions"].item() != position
            or {k for k, x in case.expected.items() if x is not case.arguments[k]}
            != {"out"}
        ):
            raise ValueError("invalid decode fixture")
        for name, host in base.arguments.items():
            if name == "positions":
                continue
            value = case.arguments[name]
            if (
                host.shape != value.shape
                or host.dtype != value.dtype
                or not np.array_equal(host.view("uint8"), value.view("uint8"))
            ):
                raise ValueError("decode fixture changed across positions")
        arguments = dict(base.arguments, positions=case.arguments["positions"])
        cases[position] = replace(
            case,
            arguments=arguments,
            expected=dict(arguments, out=case.expected["out"]),
        )
    return cases[position]


def coverage_gaps(tuning):
    """Return eligible implementation identifiers with no measured outcome."""
    gaps = {key: ["outside search scope"] for key in tuning.get("excluded", ())}
    for operation in tuning.get("operations", ()):
        eligible = set(operation.get("eligible_implementations", ()))
        if "eligible_implementations" not in operation:
            gaps[operation.get("key", operation.get("kind", "unknown"))] = [
                "coverage evidence missing"
            ]
            continue
        covered = {
            row.get("identifier")
            for row in operation.get("coverage", ())
            if row.get("status") in ("passed", "rejected", "incompatible")
        }
        missing = sorted(eligible - covered)
        if missing:
            gaps[operation.get("key", operation.get("kind", "unknown"))] = missing
    return gaps


@dataclass(frozen=True)
class ParallelReference:
    """Independent kernels whose positional arguments are concatenated."""

    records: tuple


@dataclass(frozen=True)
class StagedReference:
    """Original positional ABI followed by staged integer buffers."""

    record: dict
    names: tuple[str, ...]


def _check_bitwise(
    device,
    path,
    signature,
    case,
    buffers,
    evidence,
    *,
    staged=None,
    measure_ordered=None,
):
    """Compare the same inputs on an independently loaded, frozen binary."""
    from contextlib import ExitStack
    from hashlib import sha256

    outputs = [n for n, v in case.expected.items() if v is not case.arguments[n]]
    if not outputs:
        raise ValueError("bitwise reference requires explicit outputs")
    with ExitStack() as stack:
        pair = isinstance(path, tuple)
        parallel = isinstance(path, ParallelReference)
        if parallel:
            if staged is not None or not 2 <= len(path.records) <= 4:
                raise ValueError("invalid parallel reference")
            kernels = [stack.enter_context(device.load(p)) for p in path.records]
            args = []
            groups = []
            for kernel in kernels:
                group = []
                for arg in kernel.manifest["arguments"]:
                    name = f"arg{len(args)}"
                    group.append(name)
                    args.append(dict(arg, name=name))
                if (
                    not group
                    or [n for n in group if n in outputs] != [group[-1]]
                    or kernel.manifest["arguments"][-1]["name"] != "out"
                ):
                    raise ValueError("parallel reference output ABI mismatch")
                groups.append(group)
            if args != signature:
                raise ValueError("parallel reference ABI mismatch")
        else:
            original = stack.enter_context(device.load(path[0] if pair else path))
            args = original.manifest["arguments"]
        external = args
        if staged is not None:
            if pair or len(args) != len(staged) or len(signature) <= len(args):
                raise ValueError("invalid staged reference")
            external = [dict(a, name=n) for a, n in zip(args, staged, strict=True)]
            extra = signature[len(args) :]
            if (
                external != signature[: len(args)]
                or args[-1]["name"] != "out"
                or any(a["dtype"] != "uint32" for a in extra)
                or [n for n in outputs if n in staged] != [staged[-1]]
            ):
                raise ValueError("staged reference ABI mismatch")
            signature = signature[: len(args)]
        if pair:
            # The producer's out feeds the consumer's x. Tile forwarding
            # appends any other consumer inputs in the fused positional ABI.
            epilogue = stack.enter_context(device.load(path[1]))
            tail = epilogue.manifest["arguments"]
            intermediate = [a for a in args if a["name"] == "out"]
            by_name = {a["name"]: a for a in tail}
            tiled = len(tail) > 2
            if (
                len(intermediate) != 1
                or len(by_name) != len(tail)
                or not {"x", "out"} <= by_name.keys()
                or dict(intermediate[0], name="x") != by_name["x"]
            ):
                raise ValueError("bitwise epilogue ABI mismatch")
            if tiled:
                external = []
                groups = [[], []]
                for group, description, shared in zip(
                    groups, (args, tail), ("out", "x"), strict=True
                ):
                    for arg in description:
                        if arg["name"] == shared:
                            group.append("intermediate")
                        else:
                            name = f"arg{len(external)}"
                            external.append(dict(arg, name=name))
                            group.append(name)
                if outputs != [groups[1][tail.index(by_name["out"])]]:
                    raise ValueError("bitwise tile output ABI mismatch")
            else:
                if outputs != ["out"]:
                    raise ValueError("bitwise epilogue ABI mismatch")
                external = [by_name["out"] if a["name"] == "out" else a for a in args]
        if sorted(external, key=lambda a: a["name"]) != sorted(
            signature, key=lambda a: a["name"]
        ):
            raise ValueError("bitwise reference ABI mismatch")
        inputs = {}
        for arg in external:
            name = arg["name"]
            dtype = {"dtype": "bfloat16"} if arg["dtype"] == "bfloat16" else {}
            inputs[name] = device.from_numpy(case.arguments[name], **dtype)
            stack.callback(inputs[name].release)
        if parallel:
            for kernel, group in zip(kernels, groups, strict=True):
                kernel.launch(*(inputs[n] for n in group))
        elif pair:
            tmp = device.empty(by_name["x"]["shape"], by_name["x"]["dtype"])
            stack.callback(tmp.release)
            if tiled:
                bound = dict(inputs, intermediate=tmp)
                kernels = [original, epilogue]
                for kernel, group in zip(kernels, groups, strict=True):
                    kernel.launch(*(bound[n] for n in group))
            else:
                original.launch(*dict(inputs, out=tmp).values())
                bound = dict(x=tmp, out=inputs["out"])
                epilogue.launch(*(bound[a["name"]] for a in tail))
        else:
            original.launch(*inputs.values())
        evidence["bitwise_outputs"] = {}
        for name in outputs:
            host = staged is not None and name not in inputs
            before = (
                case.expected[name] if host else inputs[name].to_numpy()
            ).tobytes()
            after = buffers[name].to_numpy().tobytes()
            evidence["bitwise_outputs"][name] = {
                "reference_sha256": sha256(before).hexdigest(),
                "candidate_sha256": sha256(after).hexdigest(),
                "bitwise": before == after,
            }
            if staged is not None:
                evidence["bitwise_outputs"][name]["source"] = (
                    "original" if name in inputs else "host"
                )
            if before != after:
                raise ValueError(f"bitwise output mismatch for {name}")
        if parallel and measure_ordered is not None:
            measure_ordered(kernels, groups)
        if pair and tiled and measure_ordered is not None:
            measure_ordered(kernels, groups, dict(intermediate=tmp))


def _ordered_timings(device, kernels, groups, buffers, settings, reset):
    """Measure the source launches alone and together with identical conditioning."""
    from akas.execution.plan import ExecutionPlan

    measure = settings.timer()
    plan = ExecutionPlan(device)
    for kernel, group in zip(kernels, groups, strict=True):
        plan.bind(kernel, [buffers[n] for n in group])

    def time_graph(entries):
        with ExecutionPlan(device, entries).capture(resources=()) as graph:
            return measure(
                device,
                graph.launch,
                reset=reset,
                warmup=settings.warmup,
                samples=settings.samples,
                repeats=settings.repeats,
            )

    return dict(
        launches=[time_graph([entry]) for entry in plan], sequence=time_graph(plan)
    )


def qualify(
    bundle,
    out,
    *,
    settings=None,
    device=None,
    latency_history=None,
    bitwise_references=None,
):
    """Automatically qualify every graph operation and build a schedule profile.

    Operation-owned recipes supply finite inputs and independent output/state
    expectations. Tensor owns beam exploration and provider measurement. The
    inference compiler supplies workload geometry and retains a correct baseline.
    Winning operation configurations are also retained in a cross-model
    latency history when enabled.
    """
    import hashlib
    import json
    from contextlib import ExitStack
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    import tensor
    from tensor.compiler.search import ScheduleProfile

    from akas.artifacts.fingerprint import backbone_hashes
    from akas.benchmarking.provenance import source_hashes
    from akas.compilation.source import compiler_identity
    from akas.artifacts.read import artifact_path
    from akas.artifacts.schema import Kernel
    from akas.graph import identity
    from akas.artifacts.write import publish
    from akas.compilation.emit import compile_kernel
    from akas.compilation.selection import selected_source
    from akas.compilation.validate import check_argument, kernel_bindings
    from akas.graph import Graph
    from akas.memory.transfer import write
    from akas.ops.planning import validation
    from akas.optimization.latency import length_class

    settings = SearchSettings() if settings is None else settings
    if settings.hip_events and (
        bundle.provider != "hip" or latency_history is not False
    ):
        raise ValueError("HIP event search requires HIP with isolated regional history")
    if settings.decode_positions and (
        bundle.provider != "hip" or latency_history is not False
    ):
        raise ValueError("decode positions require HIP with isolated regional history")
    time_kernel = settings.timer()
    graph = Graph.from_metadata(bundle.manifest["forward"])
    out = Path(out)
    bitwise_references = bitwise_references or {}
    if settings.hip_sequence and (
        bundle.provider != "hip"
        or latency_history is not False
        or graph.phase not in ("decode", "prefill")
        or not graph.calls
        or any(
            (
                call.kind != "tree_rms"
                and (
                    graph.phase != "decode"
                    or call.kind
                    not in (
                        "packed_linear",
                        "packed_linear_add",
                        "packed_ffn",
                        "packed_vector",
                    )
                )
            )
            or call.key not in bitwise_references
            or not isinstance(bitwise_references[call.key], dict)
            or call.bindings
            for call in graph.calls
        )
    ):
        raise ValueError("HIP sequences require isolated frozen stateless operations")
    bitwise_paths = {}
    staged_names = {}
    reference_hashes = {}
    for key, record in bitwise_references.items():
        if isinstance(record, StagedReference):
            staged_names[key] = record.names
            record = record.record
        parallel = isinstance(record, ParallelReference)
        pair = isinstance(record, tuple)
        records = record.records if parallel else record if pair else (record,)
        if (
            key not in graph.requirements()
            or (settings.only and graph.requirements()[key][0] not in settings.only)
            or (pair and len(records) != 2)
            or (parallel and not 2 <= len(records) <= 4)
            or any("logical" in r for r in records)
        ):
            raise ValueError("invalid or excluded bitwise reference")
        paths = tuple(artifact_path(out, r) for r in records)
        bitwise_paths[key] = (
            ParallelReference(paths) if parallel else paths if pair else paths[0]
        )
        reference_hashes[key] = (
            [r["sha256"] for r in records] if pair or parallel else record["sha256"]
        )
    history = None
    if latency_history is not False:
        from akas.optimization.latency import OperationLatencyHistory

        history = (
            latency_history
            if isinstance(latency_history, OperationLatencyHistory)
            else OperationLatencyHistory(latency_history)
        )

    def remember(kind, parameters, schedule, measurements, phase):
        if history is None:
            return
        values = tuple(
            float(value) for value in measurements if math.isfinite(value) and value > 0
        )
        if not values:
            return
        history.record(
            kind,
            parameters,
            schedule,
            statistics.median(values),
            provider=bundle.provider,
            target=bundle.target,
            device=device.info.get("name"),
            metadata=dict(phase=phase),
        )

    trace, entries, excluded = [], [], []
    with ExitStack() as stack:
        if device is None:
            max_buffer_size = None
            if bundle.provider == "webgpu":
                needed = max(
                    (
                        math.prod(spec.shape)
                        * np.dtype(
                            "float32" if spec.dtype == "bfloat16" else spec.dtype
                        ).itemsize
                        for spec in graph.buffers.values()
                    ),
                    default=0,
                )
                if needed > 134_217_728:
                    max_buffer_size = needed
            device = stack.enter_context(
                tensor.Device(provider=bundle.provider, max_buffer_size=max_buffer_size)
            )
        if device.info["provider"] != bundle.provider:
            raise ValueError("search device/provider mismatch")
        cache_prepare, cache_description = None, None
        if settings.cache_working_set_bytes:
            if bundle.provider == "hip":
                from tensor.compiler.hip.working_set import (
                    hip_working_set as working_set,
                )
            else:
                from tensor.compiler.tuning import cuda_working_set as working_set

            cache_prepare, cache_description = stack.enter_context(
                working_set(
                    device,
                    settings.cache_working_set_bytes,
                    target=bundle.target,
                    out=out / "measurement-working-set",
                )
            )
        device_identity = {name: str(value) for name, value in device.info.items()}
        context = dict(
            graph=graph.metadata(),
            target=bundle.target,
            provider=bundle.provider,
            device=device_identity,
            settings=asdict(settings),
            cache_working_set=cache_description,
            sources=backbone_hashes(),
            compiler=compiler_identity(bundle.provider),
            qualification_sources=source_hashes(
                (
                    "akas.compilation.tuning",
                    "akas.compilation.efficiency",
                    "akas.compilation.upstream",
                    "akas.compilation.selection",
                    "akas.compilation.state",
                    "akas.compilation.validate",
                    "akas.optimization.latency",
                )
            ),
            tensor_search_sources=source_hashes(
                ("tensor.compiler.search", "tensor.compiler.tuning")
            ),
            baseline=[dict(key=k.key, schedule=k.schedule) for k in bundle.kernels],
            catalog=None
            if bundle.catalog is None
            else [repr(item) for item in bundle.catalog],
        )
        references = settings.references()
        if bitwise_paths:
            context["bitwise_references"] = reference_hashes
        context["upstream"] = {
            name: dict(**upstream.identity(name, bundle.provider), min_relative=minimum)
            for name, minimum in references.items()
            if (not settings.only or name in settings.only)
            and any(call.kind == name for call in graph.calls)
        }
        context = json.loads(json.dumps(context))
        digest = hashlib.sha256(
            json.dumps(context, sort_keys=True).encode()
        ).hexdigest()
        cache = out / "search-cache" / (digest + ".json")
        if cache.is_file():
            try:
                report = json.loads(cache.read_text())
                if report["identity"] == digest and report["context"] == context:
                    for operation in report.get("operations", ()):
                        selected = operation.get("selected", {})
                        remember(
                            operation["kind"],
                            operation["parameters"],
                            {
                                **selected.get("schedule", {}),
                                "implementation": selected.get("implementation", ""),
                            },
                            selected.get("measurements", ()),
                            report["context"].get("phase", graph.phase),
                        )
                    profile = ScheduleProfile(report["profile"])
                    return profile, {**report, "cache_hit": True}
            except (OSError, ValueError, KeyError, TypeError):
                pass

        for key, (kind, semantic) in kernel_requirements(graph).items():
            original = next(item for item in bundle.kernels if item.key == key)
            if settings.only and kind not in settings.only:
                # The build retains the original declaration. Never export an
                # unmeasured schedule as a qualified historical winner.
                excluded.append(key)
                continue
            hint = _hint(
                history,
                kind,
                semantic,
                settings.reuse,
                provider=bundle.provider,
                target=bundle.target,
                device=device.info.get("name"),
            )
            available_variants = [
                v.identifier
                for v in _variants(
                    kind,
                    semantic,
                    original.schedule,
                    hint,
                    contract=graph.contract,
                    provider=bundle.provider,
                    phase=graph.phase,
                    target=bundle.target,
                    catalog=bundle.catalog,
                )
            ]
            signature = dict(
                operation=kind,
                parameters=json.loads(json.dumps(semantic)),
                phase=graph.phase,
                contract=graph.contract,
                provider=bundle.provider,
                target=bundle.target,
                device=device.info.get("name"),
            )
            goal = match_target(settings.efficiency, **signature)
            op_context = json.loads(
                json.dumps(
                    {
                        **{
                            k: v
                            for k, v in context.items()
                            if k not in ("graph", "baseline", "upstream")
                        },
                        "settings": {
                            k: v
                            for k, v in context["settings"].items()
                            if k
                            not in (
                                "efficiency",
                                "matmul_relative",
                                "upstream_relative",
                            )
                        },
                        "upstream": context["upstream"].get(kind),
                        "efficiency": asdict(goal) if goal else None,
                        "phase": graph.phase,
                        "contract": graph.contract,
                        "variants": available_variants,
                        "kind": kind,
                        "length_class": length_class(kind),
                        "parameters": semantic,
                        "mapping": original.mapping,
                        "baseline": original.schedule,
                    }
                )
            )
            op_digest = hashlib.sha256(
                json.dumps(op_context, sort_keys=True).encode()
            ).hexdigest()
            op_cache = out / "search-cache" / (op_digest + ".op.json")
            if op_cache.is_file():
                try:
                    cached_op = json.loads(op_cache.read_text())
                    if (
                        cached_op["identity"] == op_digest
                        and cached_op["context"] == op_context
                    ):
                        if kind in references:
                            kernel_bindings(
                                graph,
                                key,
                                cached_op["trace"]["upstream_timing"]["arguments"],
                            )
                        entries.append(cached_op["entry"])
                        trace.append(
                            {**cached_op["trace"], "key": key, "cache_hit": True}
                        )
                        selected = cached_op["trace"].get("selected", {})
                        remember(
                            kind,
                            semantic,
                            cached_op["entry"]["schedule"],
                            selected.get("measurements", ()),
                            graph.phase,
                        )
                        continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            reference = None
            fixture = {}
            measurements = []
            coverage_events = []
            case_cache = {}
            positions = settings.decode_positions
            if positions and (
                kind != "pipelined_attention_partial"
                or semantic["r"] != 1
                or positions[-1] >= semantic["capacity"]
                or original.mapping is not None
                or key not in bitwise_paths
            ):
                raise ValueError("decode positions require frozen single-row attention")
            position_cases = {}
            ordered = {}

            def deadline():
                nonlocal reference, goal
                if kind in references:
                    if goal and goal.reference:
                        raise ValueError(
                            "choose either automatic or recorded upstream reference"
                        )
                    reference = upstream.calibrate(
                        device,
                        kind,
                        settings=settings,
                        condition=cache_prepare,
                        **fixture,
                    )
                    fixture.clear()
                    if reference["status"] == "passed":
                        goal = with_reference(
                            goal, signature, reference, references[kind]
                        )
                return goal.deadline() if goal else None

            def measure_candidate(implementation, parameters, workload):
                loaded = None
                resources = {}
                if positions:
                    resources["decode_position"] = workload.inputs
                candidate_key = identity(
                    kind,
                    dict(
                        parameters=parameters,
                        implementation=implementation.identifier,
                        contract=graph.contract,
                        phase=graph.phase,
                    ),
                )
                try:
                    declaration = Kernel(
                        candidate_key,
                        kind,
                        parameters,
                        selected_source(
                            dict(
                                kind=kind,
                                parameters=semantic,
                                contract=graph.contract,
                                phase=graph.phase,
                            ),
                            {
                                name: value
                                for name, value in parameters.items()
                                if name not in semantic or value != semantic[name]
                            },
                            dict(provider=bundle.provider, target=bundle.target),
                            implementation,
                        ),
                    )
                    if original.mapping is not None:
                        from dataclasses import replace

                        from akas.compilation.state import mapped_source

                        declaration = replace(
                            declaration,
                            source=mapped_source(declaration.source, original.mapping),
                        )
                    record = compile_kernel(
                        out,
                        declaration,
                        target=bundle.target,
                        provider=bundle.provider,
                        source_directory="search-kernels",
                        artifact_directory="search-kernels",
                    )
                    binary = artifact_path(out, record)
                    loaded = device.load(binary)
                    kernel_bindings(graph, key, loaded.manifest["arguments"])
                    if bundle.provider == "hip":
                        import subprocess

                        resources["sha256"] = record["sha256"]
                        launch = resources["launch"] = loaded.manifest["launch"]
                        try:
                            from tensor.compiler.hip.resources import inspect_launch

                            info, occupancy = inspect_launch(
                                binary,
                                bundle.target,
                                math.prod(launch["block"]),
                                launch["shared_memory_bytes"],
                            )
                        except (
                            ImportError,
                            OSError,
                            ValueError,
                            subprocess.SubprocessError,
                        ) as error:
                            resources["inspection_error"] = str(error)
                        else:
                            resources["hsaco"] = asdict(info)
                            if occupancy is not None:
                                resources["occupancy_bound"] = asdict(occupancy)
                            reason = info.rejection(
                                math.prod(launch["block"]),
                                launch["shared_memory_bytes"],
                                lds_limit=device.limits["shared_memory_bytes"],
                                allow_spills=True,
                            )
                            if reason:
                                raise ValueError(reason)
                    validation_parameters = {
                        **dict(implementation.defaults),
                        **parameters,
                    }
                    if positions:
                        validation_parameters["_decode_position"] = workload.inputs
                    signature_key = json.dumps(
                        [
                            loaded.manifest["arguments"],
                            {
                                name: validation_parameters[name]
                                for name, _ in implementation.defaults
                                if name not in dict(implementation.space)
                            },
                            {
                                name: validation_parameters.get(name)
                                for name in implementation.reference_keys
                            },
                            validation_parameters.get("bk")
                            if kind == "split_linear"
                            else None,
                            validation_parameters.get("parts")
                            if kind == "split_linear"
                            else None,
                        ],
                        sort_keys=True,
                    )
                    if signature_key not in case_cache:
                        # Same-ABI matrix tiles reuse their reference. Precision
                        # defaults and split-reduction boundaries need a new
                        # expectation. Keep only the current case: retaining
                        # every large weight/cache fixture makes search memory
                        # grow with its candidate budget. Same-ABI candidates
                        # still reuse their expensive reference computation.
                        for _, _, previous_buffers, _ in case_cache.values():
                            for value in reversed(tuple(previous_buffers.values())):
                                value.release()
                        case_cache.clear()
                        position_cases.clear()
                        if original.mapping is None:
                            case = validation(
                                kind,
                                validation_parameters,
                                loaded.manifest["arguments"],
                            )
                        else:
                            from akas.validation import mapped_validation

                            case = mapped_validation(
                                kind,
                                validation_parameters,
                                loaded.manifest["arguments"],
                                original.mapping,
                            )
                        dtypes = {
                            row["name"]: row["dtype"]
                            for row in loaded.manifest["arguments"]
                        }
                        buffers = {}
                        try:
                            for name, host in case.arguments.items():
                                buffers[name] = (
                                    device.from_numpy(host, dtype="bfloat16")
                                    if dtypes[name] == "bfloat16"
                                    else device.from_numpy(host)
                                )
                        except BaseException:
                            for value in reversed(tuple(buffers.values())):
                                value.release()
                            raise
                        written = [
                            name
                            for name in case.expected
                            if case.arguments[name] is not case.expected[name]
                            and not np.array_equal(
                                case.arguments[name], case.expected[name]
                            )
                        ]
                        case_cache[signature_key] = (case, written, buffers, False)
                    case, written, buffers, verified_readonly = case_cache[
                        signature_key
                    ]
                    base_case = case
                    if positions:
                        case = _decode_case(
                            base_case,
                            workload.inputs,
                            position_cases,
                            lambda: (
                                base_case
                                if not position_cases
                                else validation(
                                    kind,
                                    validation_parameters,
                                    loaded.manifest["arguments"],
                                )
                            ),
                        )
                        write(device, buffers["positions"], case.arguments["positions"])
                    arguments = tuple(
                        buffers[row["name"]] for row in loaded.manifest["arguments"]
                    )

                    def check(name):
                        check_argument(case, name, buffers[name].to_numpy())

                    def reset():
                        for name in written:
                            write(device, buffers[name], case.arguments[name])
                        if cache_prepare is not None:
                            cache_prepare()

                    if verified_readonly:
                        reset()
                    loaded.launch(*arguments)
                    if positions:
                        check("positions")
                    for name in case.expected if not verified_readonly else written:
                        if name in written or buffers[name].nbytes <= 16 * 1024 * 1024:
                            check(name)
                    if key in bitwise_paths:
                        if bundle.provider == "hip":
                            resources["image_sha256"] = loaded.manifest["files"][
                                "kernel.hsaco"
                            ]
                        resources["bitwise_reference_sha256"] = reference_hashes[key]

                        def compare_sequence(kernels, groups, extra=None):
                            if signature_key not in ordered:
                                ordered[signature_key] = _ordered_timings(
                                    device,
                                    kernels,
                                    groups,
                                    {**buffers, **(extra or {})},
                                    settings,
                                    reset,
                                )
                                for name in written:
                                    check(name)
                            resources["ordered_reference"] = ordered[signature_key]

                        _check_bitwise(
                            device,
                            bitwise_paths[key],
                            loaded.manifest["arguments"],
                            case,
                            buffers,
                            resources,
                            staged=staged_names.get(key),
                            measure_ordered=compare_sequence,
                        )
                    case_cache[signature_key] = (base_case, written, buffers, True)

                    # Match serving: resolve arguments once, then time a
                    # prepared plan rather than repeated Python ABI binding.
                    # Reset mutable buffers outside each timed invocation.
                    from akas.execution.plan import ExecutionPlan

                    plan = ExecutionPlan(device)
                    bound = plan.bind(loaded, arguments)
                    if bundle.provider == "hip" and hasattr(device, "active_blocks"):
                        from tensor.providers.hip.device import HipError

                        try:
                            active = device.active_blocks(bound)
                        except HipError as error:
                            resources["occupancy_error"] = str(error)
                        else:
                            resources["active_blocks_per_multiprocessor"] = active
                            if "occupancy_bound" in resources:
                                resources["occupancy_matches_query"] = (
                                    active
                                    == resources["occupancy_bound"][
                                        "active_blocks_per_multiprocessor"
                                    ]
                                )
                            if active < 1:
                                raise ValueError("HIP reports no resident workgroup")
                    if settings.hip_sequence:
                        from tensor.compiler.hip.working_set import measure_hip_sequence

                        if written != ["out"] or resources[
                            "bitwise_outputs"
                        ].keys() != {"out"}:
                            raise ValueError(
                                "expected a single overwritten projection output"
                            )
                        timing = measure_hip_sequence(
                            device,
                            loaded,
                            arguments,
                            output=next(
                                i
                                for i, a in enumerate(arguments)
                                if a is buffers["out"]
                            ),
                            reference_sha256=resources["bitwise_outputs"]["out"][
                                "reference_sha256"
                            ],
                            target_bytes=settings.cache_working_set_bytes,
                            condition=cache_prepare,
                            warmup=settings.warmup,
                            samples=settings.samples,
                            repeats=settings.repeats,
                        )
                    else:
                        prepared = plan.capture(resources=(loaded, *arguments))
                        try:
                            timing = time_kernel(
                                device,
                                prepared.launch,
                                reset=reset,
                                warmup=settings.warmup,
                                samples=settings.samples,
                                repeats=settings.repeats,
                            )
                        finally:
                            prepared.close()
                        timing["execution"] = "prepared-plan"
                    for name in written:
                        check(name)
                    if kind in references and not measurements:
                        fixture.update(
                            parameters=validation_parameters,
                            arguments=loaded.manifest["arguments"],
                            case=case,
                        )
                    measurements.append(
                        dict(
                            implementation=implementation.module,
                            identifier=implementation.identifier,
                            parameters=parameters,
                            status="passed",
                            timing=timing,
                            **resources,
                        )
                    )
                    coverage_events.append(
                        dict(identifier=implementation.identifier, status="passed")
                    )
                    return Measurement(timing["median_seconds"], True)
                except (AssertionError, ValueError, RuntimeError) as error:
                    measurements.append(
                        dict(
                            implementation=implementation.module,
                            identifier=implementation.identifier,
                            parameters=parameters,
                            status="rejected",
                            reason=str(error),
                            **resources,
                        )
                    )
                    coverage_events.append(
                        dict(identifier=implementation.identifier, status="rejected")
                    )
                    return Measurement(float("inf"), False)
                finally:
                    if loaded is not None:
                        loaded.release()

            try:
                resume_context = {
                    **op_context,
                    "hint": hint,
                    "settings": {
                        k: v for k, v in op_context["settings"].items() if k != "budget"
                    },
                }
                # Keep checkpoint paths below Windows' legacy 260-character limit.
                # The event checksum remains the full 256-bit identity.
                resume_identity = hashlib.sha256(
                    json.dumps(resume_context, sort_keys=True).encode()
                ).hexdigest()[:32]
                result = tune(
                    kind,
                    semantic,
                    [Workload(f"{key}@{n}", inputs=n) for n in positions]
                    or [Workload(key)],
                    measure_candidate,
                    contract=graph.contract,
                    provider=bundle.provider,
                    phase=graph.phase,
                    target=bundle.target,
                    catalog=bundle.catalog,
                    budget=settings.budget,
                    width=settings.width,
                    baseline=next(k.schedule for k in bundle.kernels if k.key == key),
                    checkpoint=out
                    / "search-cache"
                    / (resume_identity + ".progress.json"),
                    cover_implementations=settings.cover_implementations,
                    on_skip=lambda item: coverage_events.append(
                        dict(identifier=item.identifier, status="incompatible")
                    ),
                    latency_history=history,
                    device=device.info.get("name"),
                    reuse=settings.reuse,
                    deadline=deadline,
                    complete_workloads=bool(positions) or settings.hip_sequence,
                )
            except ValueError as error:
                rejected = [row for row in measurements if row["status"] == "rejected"]
                if rejected:
                    raise ValueError(
                        f"{kind} qualification failed: {rejected[-1]['reason']}"
                    ) from error
                raise
            finally:
                for _, _, buffers, _ in case_cache.values():
                    for value in reversed(tuple(buffers.values())):
                        value.release()
                case_cache.clear()
                position_cases.clear()
                import gc

                gc.collect()
            entry = dict(
                operation=kind,
                parameters=semantic,
                schedule={**result.schedule, "implementation": result.implementation},
            )
            remember(
                kind,
                semantic,
                {**result.schedule, "implementation": result.implementation},
                result.measurements,
                graph.phase,
            )
            trace_row = dict(
                key=key,
                cache_hit=False,
                kind=kind,
                length_class=length_class(kind),
                schedule_hint=hint,
                parameters=semantic,
                selected=asdict(result),
                candidates=measurements,
                eligible_implementations=available_variants,
                coverage=coverage_events,
            )
            if goal:
                trace_row["efficiency"] = goal.report(result.measurements[0])
            if reference:
                trace_row["upstream_timing"] = reference
            entries.append(entry)
            trace.append(trace_row)
            publish(
                op_cache,
                dict(
                    identity=op_digest, context=op_context, entry=entry, trace=trace_row
                ),
            )

        profile_data = dict(
            schema="tensor.schedule-profile.v1",
            provider=bundle.provider,
            target=bundle.target,
            entries=entries,
        )
        report = dict(
            identity=digest,
            context=context,
            profile=profile_data,
            operations=trace,
            excluded=excluded,
            cache_hit=False,
        )
        gaps = coverage_gaps(report)
        report["coverage"] = dict(complete=not gaps, missing=gaps)
        publish(cache, report)
        return ScheduleProfile(profile_data), report
