# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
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
        axes = dict(item.space) or {"_default": (True,)}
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
        if trials <= len(events):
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
                if measured.seconds > baselines[len(times) - 1]:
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


# DSPARK-EXPERIMENTAL
def qualify(bundle, out, *, settings=None, device=None, latency_history=None):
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
    from tensor.compiler.tuning import measure as time_kernel
    from tensor.compiler.tuning import measure_webgpu_cold

    from akas.artifacts.fingerprint import backbone_hashes
    from akas.benchmarking.provenance import source_hashes
    from akas.compilation.source import compiler_identity
    from akas.artifacts.read import artifact_path
    from akas.artifacts.schema import Kernel
    from akas.graph import identity
    from akas.artifacts.write import publish
    from akas.compilation.emit import compile_kernel
    from akas.compilation.selection import selected_source
    from akas.compilation.validate import kernel_bindings
    from akas.graph import Graph
    from akas.memory.transfer import write
    from akas.ops.planning import validation
    from akas.optimization.latency import length_class

    settings = SearchSettings() if settings is None else settings
    graph = Graph.from_metadata(bundle.manifest["forward"])
    out = Path(out)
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
                if settings.cache_working_set_bytes:
                    needed = max(needed, settings.cache_working_set_bytes)
                if needed > 134_217_728:
                    max_buffer_size = needed
            device = stack.enter_context(
                tensor.Device(provider=bundle.provider, max_buffer_size=max_buffer_size)
            )
        if device.info["provider"] != bundle.provider:
            raise ValueError("search device/provider mismatch")
        cache_prepare, cache_description = None, None
        cache_conditioner = None
        if settings.cache_working_set_bytes:
            if device.info["provider"] == "cuda":
                from tensor.compiler.tuning import cuda_working_set as working_set
            elif device.info["provider"] == "webgpu":
                from tensor.compiler.tuning import webgpu_working_set as working_set
            else:
                raise ValueError("working-set conditioning requires CUDA or WebGPU")

            conditioner = stack.enter_context(
                working_set(
                    device,
                    settings.cache_working_set_bytes,
                    target=bundle.target,
                    out=out / "measurement-working-set",
                )
            )
            cache_prepare, cache_description = conditioner
            if device.info["provider"] == "webgpu":
                cache_conditioner = conditioner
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
                    loaded = device.load(artifact_path(out, record))
                    kernel_bindings(graph, key, loaded.manifest["arguments"])
                    validation_parameters = {
                        **dict(implementation.defaults),
                        **parameters,
                    }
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
                    arguments = tuple(
                        buffers[row["name"]] for row in loaded.manifest["arguments"]
                    )

                    def check(name):
                        expected = case.expected[name]
                        actual = buffers[name].to_numpy()
                        if name in case.comparators:
                            case.comparators[name](actual, expected)
                        elif actual.dtype.kind in "biu" or (
                            case.arguments[name] is expected
                            or np.array_equal(case.arguments[name], expected)
                        ):
                            np.testing.assert_array_equal(actual, expected)
                        elif actual.size > 4_194_304:
                            flat_a = actual.reshape(-1)
                            flat_e = expected.reshape(-1)
                            for start in range(0, flat_a.size, 4_194_304):
                                np.testing.assert_allclose(
                                    flat_a[start : start + 4_194_304],
                                    flat_e[start : start + 4_194_304],
                                    rtol=case.rtol,
                                    atol=case.atol,
                                    equal_nan=False,
                                )
                        else:
                            np.testing.assert_allclose(
                                actual,
                                expected,
                                rtol=case.rtol,
                                atol=case.atol,
                                equal_nan=False,
                            )

                    def reset():
                        for name in written:
                            write(device, buffers[name], case.arguments[name])
                        if cache_prepare is not None:
                            cache_prepare()

                    if verified_readonly:
                        reset()
                    loaded.launch(*arguments)
                    for name in case.expected if not verified_readonly else written:
                        if name in written or buffers[name].nbytes <= 16 * 1024 * 1024:
                            check(name)
                    case_cache[signature_key] = (case, written, buffers, True)

                    # Match serving: resolve arguments once, then time a
                    # prepared plan rather than repeated Python ABI binding.
                    # Reset mutable buffers outside each timed invocation.
                    from akas.execution.plan import ExecutionPlan

                    plan = ExecutionPlan(device)
                    plan.bind(loaded, arguments)
                    prepared = plan.capture(resources=(loaded, *arguments))
                    try:
                        if cache_conditioner is not None:
                            from akas.execution.plan import bind

                            candidate = (loaded, bind(device, loaded, arguments))
                            timing = measure_webgpu_cold(
                                device,
                                cache_conditioner,
                                candidate,
                                reset=reset,
                                warmup=settings.warmup,
                                samples=settings.samples,
                                repeats=settings.repeats,
                                plan_repeats=(
                                    8
                                    if kind
                                    in ("linear", "ffn", "linear_add", "embedding")
                                    else 1
                                ),
                            )
                        else:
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
                resume_identity = hashlib.sha256(
                    json.dumps(resume_context, sort_keys=True).encode()
                ).hexdigest()
                result = tune(
                    kind,
                    semantic,
                    [Workload(key)],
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
