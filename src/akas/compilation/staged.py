"""Compare short staged decode chains with their frozen ordered graphs."""

from contextlib import ExitStack
from hashlib import sha256

from akas.artifacts.read import artifact_path
from akas.compilation.tuning import regional_timing
from akas.execution.plan import ExecutionPlan
from akas.graph import Graph
from akas.ops.planning import graph_outputs, validation

_ORDERS = (("ordered", "staged"), ("staged", "ordered"))


def _select(timings, candidates):
    """Require a gain in both measurement orders and confirmed residency."""
    if tuple(tuple(pair) for pair in timings) != _ORDERS:
        raise ValueError("missing staged comparison")
    settings = set()
    for pair in timings:
        for t in pair.values():
            settings.add(regional_timing(t))
            if t["samples"] < 3:
                raise ValueError("invalid staged timing")
    if len(settings) != 1 or not candidates:
        raise ValueError("inconsistent staged comparison")
    for c in candidates:
        if (
            c.get("occupancy_matches_query") is not True
            or c.get("active_blocks_per_multiprocessor", 0) < 1
            or c.get("occupancy_bound", {}).get("active_blocks_per_multiprocessor")
            != c["active_blocks_per_multiprocessor"]
        ):
            return "unverified residency"
        if c["hsaco"]["vgpr_spill_count"] or c["hsaco"]["sgpr_spill_count"]:
            return "register spills"
    if any(
        t["staged"]["median_seconds"] >= t["ordered"]["median_seconds"] for t in timings
    ):
        return "ordered graph retained"
    return "staged"


def _compare(device, folder, old, new, original, additions, settings, condition):
    """Use the same physical inputs, including the first activation as residual."""
    import numpy as np
    from akas.memory.transfer import write_many

    measure = settings.timer()
    outputs = [c.arguments[-1] for c in old]
    values = {}
    scratch = {}
    with ExitStack() as stack:
        kernels = {}
        for calls, records in ((old, original), (new, additions)):
            for c in calls:
                kernel = stack.enter_context(
                    device.load(artifact_path(folder, records[c.key]))
                )
                kernels[c.key] = kernel
                if records is additions:
                    args = kernel.manifest["arguments"]
                    case = validation(c.kind, c.parameters, args)
                    for name, desc in zip(c.arguments, args, strict=True):
                        # The first producer supplies the activation, scratch
                        # sentinels and the exact weight bytes used by both graphs.
                        values.setdefault(name, case.arguments[desc["name"]])
                        if name not in outputs and name in graph_outputs(
                            c, contract="reference"
                        ):
                            scratch[name] = sha256(
                                case.expected[desc["name"]].tobytes()
                            ).hexdigest()
        buffers = {}
        for name, value in values.items():
            buffers[name] = device.from_numpy(value)
            stack.callback(buffers[name].release)
        writes = {n for c in new for n in graph_outputs(c, contract="reference")}
        expected_scratch = 3 if len(old) == 3 else 1
        if (set(outputs) | scratch.keys()) != writes or len(
            scratch
        ) != expected_scratch:
            raise ValueError("staged chain dropped an output")
        graphs = {}
        for mode, calls in (("ordered", old), ("staged", new)):
            plan = ExecutionPlan(device)
            for call in calls:
                plan.bind(kernels[call.key], [buffers[n] for n in call.arguments])
            graphs[mode] = stack.enter_context(plan.capture(resources=()))

        updates = [(buffers[name], values[name]) for name in sorted(writes)]

        def reset():
            write_many(device, updates)
            condition()

        def snapshot(mode):
            for name, expected in inputs.items():
                if sha256(buffers[name].to_numpy().tobytes()).hexdigest() != expected:
                    raise ValueError("decode chain mutated an input")
            if mode == "staged":
                for name, expected in scratch.items():
                    if (
                        sha256(buffers[name].to_numpy().tobytes()).hexdigest()
                        != expected
                    ):
                        raise ValueError("staged decode chain changed scratch values")
            result = {}
            for name in outputs:
                array = buffers[name].to_numpy()
                if not np.isfinite(array).all():
                    raise ValueError("nonfinite decode chain output")
                result[name] = sha256(array.tobytes()).hexdigest()
            return result

        inputs = {
            n: sha256(v.tobytes()).hexdigest()
            for n, v in values.items()
            if n not in writes
        }
        reset()
        graphs["ordered"].launch()
        reference = snapshot("ordered")
        reset()
        graphs["staged"].launch()
        if snapshot("staged") != reference:
            raise ValueError("staged decode chain changed an intermediate")
        pairs = []
        for order in _ORDERS:
            pair = {}
            for mode in order:
                pair[mode] = measure(
                    device,
                    graphs[mode].launch,
                    reset=reset,
                    warmup=settings.warmup,
                    samples=settings.samples,
                    repeats=settings.repeats,
                )
                if snapshot(mode) != reference:
                    raise ValueError("decode chain changed during timing")
            pairs.append(pair)
        return dict(
            orders=_ORDERS,
            timings=pairs,
            inputs=inputs,
            outputs=reference,
            scratch=scratch,
        )


def _collect(original, graph, staged, compare):
    evidence = {}
    for i, call in enumerate(graph.calls):
        if call.kind != "overlap_rms" or call.key not in staged:
            continue
        source = staged[call.key]
        old = original.calls[i : i + len(source)]
        new = graph.calls[i : i + len(source)]
        keys = tuple(c.key for c in new)
        if (
            tuple(c.key for c in old) != tuple(source)
            or len(source) not in (2, 3)
            or any(staged[k] != source for k in keys)
            or any(graph.storage_owner(n) != n for c in new for n in c.arguments)
        ):
            raise ValueError("invalid staged chain binding")
        # Reuse costs only when repeated arguments have identical storage
        # relationships. In particular the residual may also be the RMS input.
        names = {}
        pattern = tuple(
            tuple(names.setdefault(n, len(names)) for n in c.arguments) for c in new
        )
        if call.key not in evidence:
            row = compare(old, new)
            row.update(
                keys=keys,
                sources=source,
                pattern=pattern,
                positions=[],
                blocks=call.parameters["stage_blocks"],
            )
            evidence[call.key] = row
        row = evidence[call.key]
        if row["keys"] != keys or row["pattern"] != pattern:
            raise ValueError("ambiguous staged chain")
        row["positions"].append(i)
    return evidence.values()


def _choose(rows):
    """Minimize the worse of the two paired ratios, preferring less scratch."""
    protocols = set()
    controls = [
        min(row["timings"][i]["ordered"]["median_seconds"] for row in rows)
        for i in range(len(_ORDERS))
    ]
    for row in rows:
        if any(
            row[k] != rows[0][k]
            for k in (
                "sources",
                "pattern",
                "positions",
                "inputs",
                "outputs",
                "working_set",
            )
        ):
            raise ValueError("inconsistent staged depth comparison")
        protocols.update(
            regional_timing(t) for pair in row["timings"] for t in pair.values()
        )
        row["worst_ratio"] = max(
            pair["staged"]["median_seconds"] / control
            for pair, control in zip(row["timings"], controls, strict=True)
        )
        if row["decision"] == "staged" and row["worst_ratio"] >= 1.0:
            row["decision"] = "faster ordered control"
    if len(protocols) != 1:
        raise ValueError("mixed staged timing protocols")
    return min(
        rows,
        key=lambda r: (
            r["worst_ratio"] if r["decision"] == "staged" else 1.0,
            r["blocks"],
        ),
    )


def _apply(data, graph, additions, compare, *, alternatives=()):
    """Apply only whole-chain choices, retaining rejected search evidence."""
    original = Graph.from_metadata(data["forward"])
    operations = {o["key"]: o for o in additions["tuning"]["operations"]}
    staged = data["overlap_sources"]
    by_start = {}
    records = {}
    for candidate in (graph, *alternatives):
        for row in _collect(original, candidate, staged, compare):
            by_start.setdefault(row["positions"][0], []).append(row)
            for key in row["keys"]:
                if key in records:
                    raise ValueError("duplicate staged depth")
                records[key] = candidate
    if records.keys() != staged.keys():
        raise ValueError("incomplete staged chain comparison")
    calls = list(original.calls)
    evidence = {}
    occupied = set()
    for rows in by_start.values():
        winner = _choose(rows) if alternatives else rows[0]
        selected = winner["keys"][0]
        evidence[selected] = winner
        if alternatives:
            winner["alternatives"] = [row for row in rows if row is not winner]
        for i in winner["positions"]:
            end = i + len(winner["keys"])
            if occupied.intersection(range(i, end)):
                raise ValueError("overlapping staged choices")
            occupied.update(range(i, end))
            if winner["decision"] == "staged":
                calls[i:end] = records[selected].calls[i:end]
        for row in rows:
            if row is winner and row["decision"] == "staged":
                continue
            row["rejected_kernels"] = {k: additions["kernels"][k] for k in row["keys"]}
            row["rejected_search"] = [operations[k] for k in row["keys"]]
            for key in row["keys"]:
                del staged[key]
    graph.replace_calls(calls)
    if records.keys() & graph.requirements().keys() != staged.keys():
        raise ValueError("partially retained staged chain")
    graph.retain_buffers(
        original.buffers.keys() | {n for c in calls for n in c.arguments}
    )
    data["staged_partitions"] = evidence


def compare_chains(data, variants, additions, folder, device, settings, qualified):
    """Apply only whole-chain choices, retaining rejected search evidence."""
    from tensor.compiler.hip.working_set import hip_working_set

    with hip_working_set(
        device,
        settings.cache_working_set_bytes,
        target=data["target"],
        out=folder / "measurement-working-set",
    ) as (condition, description):

        def compare(old, new):
            row = _compare(
                device,
                folder,
                old,
                new,
                data["kernels"],
                additions["kernels"],
                settings,
                condition,
            )
            row["decision"] = _select(row["timings"], [qualified[c.key] for c in new])
            row["working_set"] = description
            return row

        _apply(data, variants[0], additions, compare, alternatives=variants[1:])
