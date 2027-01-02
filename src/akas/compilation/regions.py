"""Compile local projection rewrites against a frozen, searched HIP program."""

from pathlib import Path

from akas.artifacts.read import artifact_path, read_program
from akas.artifacts.write import copy, publish
from akas.benchmarking.provenance import digest
from akas.compilation.buffers import scratch_slots
from akas.compilation.compile import build, plan
from akas.compilation.liveness import prune_buffers
from akas.compilation.policy import dispatch_queues, lower
from akas.compilation.tuning import (
    ParallelReference,
    StagedReference,
    coverage_gaps,
    regional_timing,
)
from akas.graph import Graph


def _launch_plan(inputs):
    """Recover portable computations and frontend bindings from verified images."""
    import tilelang  # noqa: F401 - register the portable TIRx dialect
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.fusion import plan as launch_plan

    kernels, bindings = [], []
    for path, sha, arguments in inputs:
        if Path(path).suffix != ".tbin" or digest(path) != sha:
            raise ValueError("invalid region input artifact")
        kernel = export_spec(path)["kernel"]
        names = [kernel.buffer_map[p].name for p in kernel.params]
        bindings.append(dict(zip(names, arguments, strict=True)))
        kernels.append(kernel)
    return launch_plan(kernels, bindings)


def staged_kernel(inputs, prefixes, part, interleave=False):
    """Export one side of a staged pair with the frozen argument order."""
    if len(inputs) != 2 or type(part) is not int or part not in (0, 1):
        raise ValueError("expected a producer and consumer")
    schedule = _launch_plan(inputs)
    first, second = schedule.stage_inputs(
        {key: (scratch, n) for key, scratch, n in prefixes},
        interleave=interleave,
    )
    producer = (
        *inputs[0][2],
        *(name for key, scratch, _ in prefixes for name in (key, scratch)),
    )
    consumer = (*inputs[1][2], *(scratch for _, scratch, _ in prefixes))
    if (
        first.launches != (0, 1)
        or second.launches != (1,)
        or tuple(b for _, b in first.bindings) != producer
        or tuple(b for _, b in second.bindings) != consumer
    ):
        raise ValueError("incompatible staged region")
    return (first, second)[part].kernel


def staged_expressions_kernel(
    inputs, stages, part, specialize=False, compact_scales=False, contractions=None
):
    """Export one dispatch in a short chain of staged immutable expressions."""
    from tensor.compiler.fusion import plan as launch_plan

    if (
        not 2 <= len(inputs) <= 4
        or len(stages) != len(inputs) - 1
        or type(part) is not int
        or not 0 <= part < len(inputs)
    ):
        raise ValueError("expected a bounded staging chain")
    original = _launch_plan(inputs)
    kernels = list(original.kernels)
    bindings = list(original.bindings)
    if specialize and contractions:
        from tensor.compiler.hip.accumulation import pin_products

        kernels[part] = pin_products(kernels[part], contractions)
    for i, (prefixes, blocks) in enumerate(stages):
        sources = {key: scratch for key, scratch, _ in prefixes}
        if len(sources) != len(prefixes):
            raise ValueError("duplicate source")
        pair = launch_plan(kernels[i : i + 2], [dict(b) for b in bindings[i : i + 2]])
        early, late = pair.stage_expressions(
            sources,
            blocks=blocks,
            max_bytes=sum(count * 4 for _, _, count in prefixes),
            specialize=specialize and part == i + 1,
            lanes_per_value=4 if compact_scales and len(sources) == 1 else 1,
        )
        expected = (
            (*(value for _, value in bindings[i]), *sources, *sources.values()),
            (*inputs[i + 1][2], *sources.values()),
        )
        if early.launches != (0, 1) or late.launches != (1,):
            raise ValueError("unsupported staged expressions")
        for j, dispatch in enumerate((early, late)):
            if tuple(v for _, v in dispatch.bindings) != expected[j]:
                raise ValueError("unexpected expression bindings")
            kernel = dispatch.kernel
            for p, (_, _, count) in zip(
                list(kernel.params)[-len(prefixes) :], prefixes, strict=True
            ):
                buf = kernel.buffer_map[p]
                if buf.dtype != "uint32" or tuple(map(int, buf.shape)) != (count,):
                    raise ValueError("unexpected packed expression layout")
            kernels[i + j] = kernel
            bindings[i + j] = dispatch.bindings
    return kernels[part]


def horizontal_kernel(inputs, members, *, interleave=True, cycles=None, tail_cycles=1):
    """Recompose a region from the exact portable kernels of a phase.

    The caller supplies the complete interval and checks the bound buffers
    against the physical dependency graph before replacing any calls.
    """
    schedule = _launch_plan(inputs)
    result = schedule.horizontal(
        members=members,
        interleave=interleave,
        cycles=cycles,
        tail_cycles=tail_cycles,
        retile=True,
    )
    first = result[members[0]]
    if first.launches != tuple(members) or len(members) < 2:
        raise ValueError("incompatible horizontal region")
    if tuple(b for _, b in first.bindings) != tuple(
        arg for i in members for arg in inputs[i][2]
    ):
        raise ValueError("unexpected binding order")
    return first.kernel


def _compose_search(graph, kernels, original, additions, parent):
    """Preserve each live winner's original search across successive rewrites."""
    previous = list(original.get("prior_regions", ()))
    if "region_search" in original:
        previous.append(
            {
                k: original[k]
                for k in (
                    "parent_phase_sha256",
                    "region_search",
                    "region_context",
                    "verified_rewrite_inputs",
                )
            }
        )
    frozen = original.get("frozen_search", original.get("identity"))
    if not frozen:
        raise ValueError("missing original search identity")
    known = {frozen, *(region["region_search"] for region in previous)}
    operations, entries = {}, []
    for report in (original, additions):
        if report.get("excluded") or coverage_gaps(report):
            raise ValueError("incomplete region search")
        for op in report["operations"]:
            key = op["key"]
            if key not in kernels:
                continue
            kernel = kernels[key]
            selected = op["selected"]
            schedule = dict(
                selected["schedule"], implementation=selected["implementation"]
            )
            if (
                key in operations
                or op["kind"] != kernel["kind"]
                or op["parameters"] != kernel["parameters"]
                or schedule != kernel["schedule"]
                or not selected["measurements"]
                or selected["implementation"] not in op["eligible_implementations"]
            ):
                raise ValueError("region winner differs from its search evidence")
            identity = op.get("search_identity", report.get("identity"))
            if identity not in (
                known if report is original else {additions["identity"]}
            ):
                raise ValueError("unknown region search identity")
            operations[key] = dict(op, search_identity=identity)
            entries.append(
                dict(
                    operation=op["kind"],
                    parameters=op["parameters"],
                    schedule=schedule,
                )
            )
    if (
        operations.keys() != kernels.keys()
        or kernels.keys() != graph.requirements().keys()
    ):
        raise ValueError("incomplete region kernel inventory")
    return dict(
        profile=dict(original["profile"], entries=entries),
        operations=list(operations.values()),
        excluded=[],
        coverage=dict(complete=True, missing={}),
        parent_phase_sha256=parent,
        frozen_search=frozen,
        prior_regions=previous,
        region_search=additions["identity"],
        region_context=additions["context"],
    )


def _physical_profile(
    data,
    directory,
    graph,
    *,
    include_norm,
    pipeline=False,
    tiles=False,
    prefetch=False,
    wave=False,
    packed_decode=False,
    norm_only=False,
    packed=False,
    q4_half=False,
):
    """Recover the actual reduction from the portable IR of a frozen binary.

    Older bundles can retain the tuning winner even after an implementation
    was replaced. Do not use that label to select arithmetic for a rewrite.
    """
    import tilelang  # noqa: F401 - register the portable TIRx dialect
    import tvm
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.search import ScheduleProfile
    from akas.kernels.definition import define

    original = data["tuning"]
    operations = {o["key"]: o for o in original["operations"]}
    verified, entries = {}, []
    capabilities = dict(provider=data["provider"], target=data["target"])
    for key, record in data["kernels"].items():
        kind = record["kind"]
        if norm_only and kind != "rms":
            continue
        if wave and not (include_norm and kind == "rms"):
            if kind not in ("linear", "linear_add", "ffn") or (
                record["parameters"].get("type") != 2
                and not (
                    packed_decode
                    and kind == "linear"
                    and record["parameters"].get("type") == 14
                )
            ):
                continue
        elif prefetch or q4_half:
            if (
                kind not in ("linear", "ffn")
                or record["schedule"].get("implementation")
                != "linear.webgpu.short_half"
                or record["parameters"].get("type") != (2 if q4_half else 1)
            ):
                continue
        elif tiles:
            if kind not in tiles:
                continue
        elif pipeline:
            if kind != "ffn" or graph.phase != "decode":
                continue
        elif packed and (
            kind == "linear_half_input"
            or (kind == "ffn" and record["parameters"].get("type") == 2)
        ):
            pass
        elif kind != "linear" and not (include_norm and kind == "rms"):
            continue
        parameters = record["parameters"]
        spec = dict(
            kind=kind, parameters=parameters, contract=graph.contract, phase=graph.phase
        )
        expected = export_spec(artifact_path(directory, record))["kernel"]
        choices = [record["schedule"]]
        for candidate in operations[key]["candidates"]:
            if candidate["status"] != "passed":
                continue
            values = candidate["parameters"]
            if any(values.get(k) != v for k, v in parameters.items()):
                continue
            choice = {k: v for k, v in values.items() if k not in parameters}
            choice["implementation"] = candidate["identifier"]
            if choice not in choices:
                choices.append(choice)
        for schedule in choices:
            try:
                actual = define(spec, schedule, capabilities)
            except ValueError:
                continue
            if tvm.ir.structural_equal(actual, expected):
                break
        else:
            raise ValueError(f"no schedule reproduces the published IR for {key}")
        entries.append(dict(operation=kind, parameters=parameters, schedule=schedule))
        verified[key] = dict(
            sha256=record["sha256"], recorded=record["schedule"], physical=schedule
        )
    return ScheduleProfile(dict(original["profile"], entries=entries)), verified


def _unpack_indices(kind):
    return (0, 1, 2) if kind == "cast_unpack" else (0, 3, 4)


def _partition_unpack(inputs, call, kernel, measured):
    """Compare the exact search winner to its three original graph launches.

    The sources are adjacent conversions or a projection and two conversions
    proven independent across add and RMSNorm. Exclude partial fusions
    without their own qualification evidence.
    """
    members = _unpack_indices(call.kind)
    sources = [inputs[i] for i in members]
    schedule = _launch_plan(sources)
    if (
        schedule.dependencies
        or tuple(n for _, _, args in sources for n in args) != call.arguments
    ):
        raise ValueError("invalid unpack partition")
    return _partition_measured(schedule, sources, members, call, kernel, measured)


def _partition_measured(
    schedule, sources, members, call, kernel, measured, *, private=()
):
    """Accept only qualified images faster than both ordered controls."""
    import tvm
    from math import prod
    from tensor.artifacts.format import read_artifact
    from tensor.compiler.hip.resources import inspect_launch
    from tensor.compiler.hip.target_profile import HipTargetProfile
    from tensor.compiler.megakernel.cost_model import KernelCost

    original = measured["ordered_reference"]
    protocol = regional_timing(measured["timing"])

    def latency(timing):
        if regional_timing(timing) != protocol:
            raise ValueError("inconsistent partition measurement")
        return timing["median_seconds"] * 1e6

    costs = []
    for (path, _, _), sample in zip(sources, original["launches"], strict=True):
        launch = read_artifact(path)[0]["launch"]
        resource, occupancy = inspect_launch(
            path, "gfx1031", prod(launch["block"]), launch["shared_memory_bytes"]
        )
        if (
            not occupancy
            or not occupancy.workgroup_processor_mode
            or resource.wavefront_size != 32
        ):
            raise ValueError("unsupported partition reference occupancy")
        costs.append(
            KernelCost(latency(sample), occupancy.lds_bytes, resource.vgpr_count)
        )
    profile = HipTargetProfile(
        "gfx1031", wavefront_size=32, workgroup_processor_mode=True, launch_us=0
    )
    ordered = latency(original["sequence"])
    fused = latency(measured["timing"])
    info = measured.get("hsaco", {})
    occupancy = measured.get("occupancy_bound", {})
    resident = (
        measured.get("occupancy_matches_query") is True
        and occupancy.get("workgroup_processor_mode") is True
        and info.get("wavefront_size") == 32
        and measured.get("active_blocks_per_multiprocessor", 0) > 0
        and occupancy.get("active_blocks_per_multiprocessor")
        == measured["active_blocks_per_multiprocessor"]
    )
    proposals = []

    def qualify(dispatch):
        entry = dict(launches=dispatch.launches)
        proposals.append(entry)
        candidate = dispatch.kernel
        if private and measured["parameters"].get("table"):
            candidate = candidate.with_attr("tensor.hip.constant_lookup", "table")
        if private and measured["parameters"].get("permute"):
            candidate = candidate.with_attr("tensor.hip.shuffle_xor", "permute")
        if (
            dispatch.launches != tuple(range(len(sources)))
            or tuple(n for _, n in dispatch.bindings) != call.arguments
            or not tvm.ir.structural_equal(candidate, kernel)
        ):
            entry["status"] = "no matching qualified image"
            return None
        entry["image_sha256"] = measured["image_sha256"]
        if not resident:
            entry["status"] = (
                "unverified unpack residency"
                if not private
                else "unverified tile residency"
            )
            return None
        if info["vgpr_spill_count"] or info["sgpr_spill_count"]:
            entry["status"] = "register spills"
            return None
        if fused >= min(ordered, sum(c.isolated_us for c in costs)):
            entry["status"] = "ordered graph retained"
            return None
        entry["status"] = "qualified"
        return KernelCost(fused, occupancy["lds_bytes"], info["vgpr_count"])

    counts = measured["parameters"].get("cycles", "full")
    tail = measured["parameters"].get("tail_cycles", 1)
    layouts = ((None, tail),) if tail > 1 else () if counts == "full" else (counts,)
    proposal = schedule.partition(
        costs,
        profile,
        qualify=qualify,
        identical_views=private,
        private=private,
        retile=True,
        interleave_cycles=layouts,
    )
    if not any("image_sha256" in p for p in proposals):
        raise ValueError("partition could not reproduce measured image")
    return dict(
        source_indices=members,
        launches=[d.launches for d in proposal],
        ordered_us=ordered,
        isolated_us=[c.isolated_us for c in costs],
        fused_us=fused,
        proposals=proposals,
    )


def _apply_partitions(data, graph, additions):
    """Restore the complete original interval when a three-way fusion loses."""
    decisions = data.get("region_partitions", {})
    original = Graph.from_metadata(data["forward"]).calls
    operations = {op["key"]: op for op in additions["tuning"]["operations"]}
    calls = []
    retained = set()
    index = 0
    proposed = iter(graph.calls)
    for call in proposed:
        if (
            call.kind not in ("interleaved_unpack", "cast_unpack")
            or call.key not in additions["kernels"]
        ):
            calls.append(call)
            index += 1
            continue
        decision = decisions.get(call.key, {})
        size = _unpack_indices(call.kind)[-1] + 1
        group = original[index : index + size]
        middle = [next(proposed, None) for _ in range(size - 3)]
        if (
            len(group) != size
            or middle != group[1:-2]
            or tuple(c.key for c in group)
            != tuple(data["horizontal_sources"][call.key])
        ):
            raise ValueError("invalid unpack source interval")
        if decision.get("launches") == [(0, 1, 2)]:
            calls.extend((call, *middle))
        elif decision.get("launches") == [(0,), (1,), (2,)]:
            calls.extend(group)
            retained.add(call.key)
        else:
            raise ValueError("missing or partial unpack partition")
        index += size
    if index != len(original):
        raise ValueError("incomplete unpack partition")
    for key in retained:
        decisions[key].update(
            sources=data["horizontal_sources"].pop(key),
            rejected_kernel=additions["kernels"][key],
            rejected_search=operations[key],
        )
    graph.replace_calls(calls)


def _verify_prefix(data, directory, graph, before, after, checked, additions, tuning):
    from tensor.compiler.frontend.portable import export_spec
    import tvm

    if len(before) != 2 or after[1] is None:
        raise ValueError("incomplete packed prefix pair")
    producer, consumer = before
    early, late = after
    params = early.parameters
    scratch = late.arguments[-2:]
    words = params["prefix_words"]
    if (
        late.kind != "prefix_ffn"
        or params != late.parameters
        or consumer.kind != "ffn"
        or producer.kind
        != ("linear_half_input" if params["producer"] == "cast" else "rms")
        or producer.arguments[-1] != consumer.arguments[0]
        or len(set(scratch)) != 2
        or late.arguments[:-2] != consumer.arguments
        or early.arguments
        != (
            *producer.arguments,
            consumer.arguments[1],
            scratch[0],
            consumer.arguments[2],
            scratch[1],
        )
    ):
        raise ValueError("packed prefix changed original arguments")
    for s in scratch:
        b = graph.buffers[s]
        if (
            b.role != "scratch"
            or b.shape != (words,)
            or b.dtype != "uint32"
            or graph.storage_owner(s) != s
            or sum(s in c.arguments for c in graph.calls) != 2
        ):
            raise ValueError("packed prefixes require two private buffers")
    keys = tuple(c.key for c in before)
    inputs = [
        (
            str(artifact_path(directory, data["kernels"][c.key])),
            data["kernels"][c.key]["sha256"],
            c.arguments,
        )
        for c in before
    ]
    prefixes = [
        (n, s, words) for n, s in zip(consumer.arguments[1:3], scratch, strict=True)
    ]
    for pos, c in enumerate(after):
        if c.key in checked:
            if checked[c.key] != keys:
                raise ValueError("inconsistent packed prefix sources")
            continue
        checked[c.key] = keys
        if additions is None:
            continue
        record = additions[c.key]
        interleave = record["schedule"].get("interleave", True)
        expected = staged_kernel(inputs, prefixes, pos, interleave)
        path = artifact_path(directory, record)
        if not tvm.ir.structural_equal(expected, export_spec(path)["kernel"]):
            raise ValueError("packed prefix differs from frozen pair")
        index = len(producer.arguments) - 1
        outputs = (
            ("out",) if pos else tuple(f"arg{n}" for n in (index, index + 2, index + 4))
        )
        _verify_image(path, tuning, c, inputs[pos][1], outputs=outputs)


def _verify_horizontal(data, directory, graph, additions, tuning=None):
    """Reproduce each new launch directly from the original portable kernels."""
    import tvm
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.fusion import plan as launch_plan

    original = Graph.from_metadata(data["forward"]).calls
    checked = {}
    index = 0
    rewritten = iter(graph.calls)
    new_keys = (
        graph.requirements().keys() - data["kernels"].keys()
        if additions is None
        else additions.keys()
    )
    for call in rewritten:
        if call.key not in new_keys:
            if original[index : index + 1] != [call]:
                raise ValueError("unrelated call changed during horizontal fusion")
            index += 1
            continue
        if call.kind == "prefix_prepare":
            _verify_prefix(
                data,
                directory,
                graph,
                original[index : index + 2],
                (call, next(rewritten, None)),
                checked,
                additions,
                tuning,
            )
            index += 2
            continue
        if call.kind in ("parallel_unpack", "interleaved_unpack", "cast_unpack"):
            members = _unpack_indices(call.kind)
            kinds = (
                ["dequantize_ggml", "dequantize_ggml", "linear_half_input"]
                if call.kind == "cast_unpack"
                else ["linear", "add", "rms", "dequantize_ggml", "dequantize_ggml"]
            )
            group = original[index : index + len(kinds)]
            if (
                [c.kind for c in group] != kinds
                or [next(rewritten, None) for _ in group[1:-2]] != group[1:-2]
                or call.arguments
                != tuple(n for i in members for n in group[i].arguments)
            ):
                raise ValueError("weight motion changed the source bindings")
            index += len(kinds)
            keys = tuple(c.key for c in group)
            if call.key in checked:
                if checked[call.key] != keys:
                    raise ValueError(
                        "one unpack region replaced different computations"
                    )
                continue
            if additions is None:
                checked[call.key] = keys
                continue
            inputs = []
            for source in group:
                source_record = data["kernels"][source.key]
                inputs.append(
                    (
                        artifact_path(directory, source_record),
                        source_record["sha256"],
                        source.arguments,
                    )
                )
            record = additions[call.key]
            interleaved = call.kind != "parallel_unpack"
            cycles = record["schedule"].get("cycles", "full")
            expected = horizontal_kernel(
                inputs,
                members,
                interleave=interleaved or record["schedule"].get("interleave", False),
                cycles=None if cycles == "full" else cycles,
                tail_cycles=record["schedule"].get("tail_cycles", 1),
            )
            actual = export_spec(artifact_path(directory, record))["kernel"]
            if not tvm.ir.structural_equal(expected, actual):
                raise ValueError(
                    "unpack region differs from the published source kernels"
                )
            if interleaved:
                measured = _verify_image(
                    artifact_path(directory, record),
                    tuning,
                    call,
                    [inputs[n][1] for n in members],
                    outputs=("arg1", "arg3", "arg5")
                    if call.kind == "cast_unpack"
                    else ("arg4", "arg6", "arg8"),
                )
                data.setdefault("region_partitions", {})[call.key] = _partition_unpack(
                    inputs, call, actual, measured
                )
            checked[call.key] = keys
            continue
        count = len(call.parameters["widths"])
        group = original[index : index + count]
        index += count
        keys = tuple(c.key for c in group)
        shared = call.arguments[: -2 * count]
        if len(group) != count or any(
            c.kind != "linear" or c.arguments != (*shared, *call.arguments[i : i + 2])
            for i, c in zip(
                range(len(shared), len(call.arguments), 2), group, strict=True
            )
        ):
            raise ValueError("horizontal fusion changed the source bindings")
        if call.key in checked:
            if checked[call.key] != keys:
                raise ValueError("one fused kernel replaced different computations")
            continue
        inputs = [
            export_spec(artifact_path(directory, data["kernels"][key]))["kernel"]
            for key in keys
        ]
        bindings = [
            dict(
                zip((f.buffer_map[p].name for p in f.params), c.arguments, strict=True)
            )
            for f, c in zip(inputs, group, strict=True)
        ]
        record = additions[call.key]
        expected = launch_plan(inputs, bindings).horizontal(
            identical_views=shared,
            interleave=record["schedule"].get("interleave", False),
        )
        actual = export_spec(artifact_path(directory, record))["kernel"]
        if (
            len(expected) != 1
            or tuple(n for _, n in expected[0].bindings) != call.arguments
            or not tvm.ir.structural_equal(expected[0].kernel, actual)
        ):
            raise ValueError("fused kernel differs from the published source kernels")
        checked[call.key] = keys
    if index != len(original) or checked.keys() != new_keys:
        raise ValueError("incomplete horizontal fusion verification")
    return checked


def _position_evidence(operation, matches, settings):
    """Check every selected measurement against its fresh per-position control."""
    positions = settings["decode_positions"]
    selected = operation["selected"]
    times = selected["measurements"]
    controls = operation["candidates"][: len(positions)]
    protocol = (
        "gpu_seconds" if settings["hip_events"] else "completed_seconds",
        settings["warmup"],
        settings["samples"],
        settings["repeats"],
    )
    if not len(positions) == len(times) == len(controls) == len(matches):
        return False
    ratios = []
    for position, seconds, row, control in zip(
        positions, times, matches, controls, strict=True
    ):
        if any(
            type(record.get("decode_position")) is not int
            or record["decode_position"] != position
            or record["status"] != "passed"
            or regional_timing(record["timing"]) != protocol
            for record in (row, control)
        ):
            return False
        expected = control["bitwise_outputs"]["out"]["reference_sha256"]
        if (
            control["identifier"] != controls[0]["identifier"]
            or control["parameters"] != controls[0]["parameters"]
            or control["image_sha256"] != controls[0]["image_sha256"]
            or control["bitwise_reference_sha256"] != row["bitwise_reference_sha256"]
            or any(
                not result["bitwise"]
                or result["reference_sha256"] != expected
                or result["candidate_sha256"] != expected
                for result in (
                    record["bitwise_outputs"]["out"] for record in (row, control)
                )
            )
            or type(seconds) not in (int, float)
            or row["timing"]["median_seconds"] != seconds
        ):
            return False
        ratios.append(seconds / control["timing"]["median_seconds"])
    return max(ratios) == selected["score"] <= 1


def _sequence_evidence(operation, matches, settings, signature):
    """Check the physical replica count, every qualified interval and the ranking."""
    from math import prod
    from tensor.compiler.hip.working_set import sequence_length

    if len(matches) != 1 or operation["candidates"][0]["status"] != "passed":
        return False
    row = matches[0]
    expected = row["bitwise_outputs"]["out"]["reference_sha256"]
    sizes = {
        arg["name"]: 4 * prod(arg["shape"])
        for arg in signature
        if arg["dtype"] in ("uint32", "float32")
    }
    if len(sizes) != len(signature) or "out" not in sizes:
        return False
    output = sizes.pop("out")
    inputs, target = sum(sizes.values()), settings["cache_working_set_bytes"]
    protocol = (
        "per_call_seconds",
        settings["warmup"],
        settings["samples"],
        settings["repeats"],
        sequence_length(inputs, output, target),
        inputs,
        output,
        target,
    )
    times = []
    for candidate in operation["candidates"]:
        if candidate["status"] != "passed":
            if candidate["status"] != "rejected" or "timing" in candidate:
                return False
            continue
        actual = candidate["bitwise_outputs"]["out"]
        timing = candidate["timing"]
        if (
            regional_timing(timing) != protocol
            or timing.get("reference_sha256") != expected
            or actual.get("bitwise") is not True
            or actual.get("reference_sha256") != expected
            or actual.get("candidate_sha256") != expected
            or candidate["bitwise_reference_sha256"] != row["bitwise_reference_sha256"]
        ):
            return False
        times.append(timing["median_seconds"])
    selected = operation["selected"]
    return (
        row["timing"]["median_seconds"] == min(times)
        and tuple(selected["measurements"]) == (min(times),)
        and selected["score"] == min(times) / times[0]
    )


def _verify_image(path, tuning, call, reference, *, outputs=("out",), schedule=None):
    """Require the binary that actually passed the frozen output comparison."""
    from tensor.artifacts.format import read_artifact

    manifest = read_artifact(path)[0]
    image = manifest["files"]["kernel.hsaco"]
    operation = next(o for o in tuning["operations"] if o["key"] == call.key)
    selected = operation["selected"]
    if schedule is not None and schedule != {
        **selected["schedule"],
        "implementation": selected["implementation"],
    }:
        raise ValueError("published schedule differs from qualified selection")
    matches = [
        c
        for c in operation["candidates"]
        if c["status"] == "passed"
        and c["identifier"] == selected["implementation"]
        and c["parameters"] == {**call.parameters, **selected["schedule"]}
        and c["bitwise_reference_sha256"] == reference
        and outputs
        and set(outputs) == c["bitwise_outputs"].keys()
        and all(
            value["bitwise"] is True
            and value.get("reference_sha256")
            and value["reference_sha256"] == value.get("candidate_sha256")
            for value in c["bitwise_outputs"].values()
        )
        and c["image_sha256"] == image
    ]
    settings = tuning.get("context", {}).get("settings", {})
    if settings.get("hip_sequence") and not _sequence_evidence(
        operation, matches, settings, manifest["arguments"]
    ):
        raise ValueError("published image lacks qualified HIP sequence evidence")
    if settings.get("decode_positions") and not _position_evidence(
        operation, matches, settings
    ):
        raise ValueError("published image lacks qualified decode positions")
    if not matches:
        raise ValueError("published image lacks bitwise qualification")
    return matches[0]


def _rotary_sources(data, graph):
    """Check the paired independent rotations against the full parent trace."""
    original = Graph.from_metadata(data["forward"])
    sources, sites = {}, []
    rewritten = iter(graph.calls)
    index = 0
    for call in rewritten:
        if call.kind != "rms_rope":
            if index >= len(original.calls) or original.calls[index] != call:
                raise ValueError("unrelated call changed during rotary fusion")
            index += 1
            continue
        size = (
            2
            if index + 1 < len(original.calls)
            and original.calls[index + 1].kind == "rms"
            else 1
        )
        group = original.calls[index : index + 2 * size]
        pair = (call, next(rewritten, None)) if size == 2 else (call,)
        if [c.kind for c in group] != ["rms"] * size + ["rope"] * size:
            raise ValueError("invalid rotary source interval")
        for j, replacement in enumerate(pair):
            norm, rope = group[j], group[j + size]
            keys = (norm.key, rope.key)
            if (
                not replacement
                or replacement.kind != "rms_rope"
                or norm.arguments[-1] != rope.arguments[0]
                or norm.arguments[-1] in graph.buffers
                or replacement.arguments != (*norm.arguments[:-1], *rope.arguments[1:])
                or sources.setdefault(replacement.key, keys) != keys
            ):
                raise ValueError("invalid rotary bindings")
        sites.append((index, pair))
        index += 2 * size
    if index != len(original.calls):
        raise ValueError("incomplete rotary source trace")
    return sources, sites


def _select_rotary(data, directory, graph, additions, references):
    """Replay the exact measured tile lowering before dropping either buffer."""
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.pdl import Trigger, plan as launch_plan
    from tensor.compiler.transforms import plan as transform_plan

    sources, sites = _rotary_sources(data, graph)
    calls = {c.key: c for _, pair in sites for c in pair}
    operations = {op["key"]: op for op in additions["tuning"]["operations"]}
    decisions = {}
    if calls.keys() != references.keys() or calls.keys() != additions["kernels"].keys():
        raise ValueError("incomplete rotary references")
    for key, call in calls.items():
        record = additions["kernels"][key]
        path = artifact_path(directory, record)
        pair = references[key]
        measured = _verify_image(
            path,
            additions["tuning"],
            call,
            [r["sha256"] for r in pair],
            outputs=("arg2",),
        )
        mid = "normalized"
        x, w, out, positions = call.arguments
        while mid in call.arguments:
            mid += "_"
        inputs = [
            (artifact_path(directory, r), r["sha256"], args)
            for r, args in zip(pair, ((x, w, mid), (mid, out, positions)), strict=True)
        ]
        region = _launch_plan(inputs)
        io = region.region_io(0, 2, private={mid}, identical_views={mid})
        if (
            io.opaque
            or io.state
            or io.live_in != {x, w, positions}
            or io.live_out != {out}
            or io.internal != {mid}
        ):
            raise ValueError("rotary tile has an unproven storage boundary")
        if measured["parameters"].get("permute"):
            norm, rope = region.kernels
            bindings = [dict(b) for b in region.bindings]
            if call.parameters["norm_algorithm"] != "subgroup":
                (tree,) = transform_plan([norm], bindings[:1]).wave_tree(
                    subgroup_size=32
                )
                if tree.kernel.same_as(norm):
                    raise ValueError("unsupported rotary tree")
                norm = tree.kernel
            region = launch_plan([norm, rope], bindings)
        if measured["parameters"].get("placement") == "early":
            _, wait = region.operations
            region = launch_plan(
                region.kernels,
                [dict(b) for b in region.bindings],
                operations=(Trigger(0, 2), wait),
            )
        decision = _partition_measured(
            region,
            inputs,
            (0, 1),
            call,
            export_spec(path)["kernel"],
            measured,
            private={mid},
        )
        decision["sources"] = sources[key]
        decision["storage"] = dict(
            live_in=sorted(io.live_in),
            live_out=sorted(io.live_out),
            internal=sorted(io.internal),
        )
        if decision["launches"] == [(0,), (1,)]:
            decision.update(rejected_kernel=record, rejected_search=operations[key])
        elif decision["launches"] != [(0, 1)]:
            raise ValueError("invalid rotary partition")
        decisions[key] = decision
    result = Graph.from_metadata(data["forward"])
    calls = list(result.calls)
    removed = set()
    for start, pair in sites:
        for j, replacement in enumerate(pair):
            if "rejected_kernel" not in decisions[replacement.key]:
                removed.add(calls[start + j].arguments[-1])
                calls[start + j] = replacement
                calls[start + j + len(pair)] = None
    result.replace_calls(c for c in calls if c is not None)
    result.retain_buffers(result.buffers.keys() - removed)
    data["rotary_partitions"] = decisions
    return result


def _epilogue_sources(data, graph):
    """Check every removed call and retain the exact pair for each new ABI."""
    original = iter(Graph.from_metadata(data["forward"]).calls)
    rewritten = iter(graph.calls)
    sources = {}
    for call in rewritten:
        norm = next(original, None)
        if call.kind != "rms_half_input":
            if norm != call:
                raise ValueError("unrelated call changed during epilogue fusion")
            continue
        cast = next(original, None)
        while cast and cast.kind == "dequantize_ggml":
            if cast != next(rewritten, None):
                raise ValueError("epilogue fusion changed weight unpacking")
            cast = next(original, None)
        if (
            not norm
            or norm.kind != "rms"
            or not cast
            or cast.kind != "linear_half_input"
            or norm.arguments[-1] != cast.arguments[0]
            or norm.arguments[-1] in graph.buffers
            or call.arguments != (*norm.arguments[:-1], cast.arguments[-1])
            or sources.setdefault(call.key, (norm.key, cast.key))
            != (norm.key, cast.key)
        ):
            raise ValueError("epilogue fusion changed the source bindings")
    if next(original, None) is not None:
        raise ValueError("incomplete epilogue fusion")
    return sources


def _verify_epilogues(directory, graph, references, additions):
    import tvm
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.fusion import plan as launch_plan

    calls = {c.key: c for c in graph.calls}
    for key, pair in references.items():
        record = additions["kernels"][key]
        path = artifact_path(directory, record)
        kernels = [export_spec(artifact_path(directory, r))["kernel"] for r in pair]
        region = launch_plan(
            kernels, (dict(x="x", w="w", out="tmp"), dict(x="tmp", out="out"))
        ).fuse(
            identical_views={"tmp"},
            private={"tmp"},
            unroll_epilogue=record["schedule"].get("unroll_epilogue", False),
        )
        if (
            len(region) != 1
            or tuple(v for _, v in region[0].bindings) != ("x", "w", "out")
            or not tvm.ir.structural_equal(
                region[0].kernel, export_spec(path)["kernel"]
            )
        ):
            raise ValueError("epilogue differs from the published source kernels")
        _verify_image(
            path, additions["tuning"], calls[key], [r["sha256"] for r in pair]
        )


def _verify_pipeline(data, directory, graph, additions, tuning):
    """Reproduce the selected load grouping from the historical reduction."""
    import tvm
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.transforms import plan as transform_plan

    original = Graph.from_metadata(data["forward"])
    checked = {}
    for before, after in zip(original.calls, graph.calls, strict=True):
        if after.key not in additions:
            if before != after:
                raise ValueError("unrelated call changed during pipelining")
            continue
        if (
            (before.kind, after.kind)
            not in (
                ("ffn", "pipeline_ffn"),
                ("ffn", "packed_ffn"),
                ("linear", "packed_linear"),
                ("linear_add", "packed_linear_add"),
                ("linear", "packed_vector"),
                ("ffn", "wave_ffn"),
                ("linear", "wave_linear"),
                ("linear_add", "wave_linear_add"),
                ("linear", "pipeline_linear"),
                ("linear_add", "pipeline_linear_add"),
                ("ffn", "tree_ffn"),
                ("rms", "tree_rms"),
                ("ffn", "prefetch_ffn"),
                ("linear", "prefetch_linear"),
                ("ffn", "q4_half_ffn"),
                ("linear", "q4_half_linear"),
                ("attention_partial", "tile_attention_partial"),
                ("window_attention", "tile_window_attention"),
                ("tile_attention_partial", "grouped_attention_partial"),
                ("tile_window_attention", "grouped_window_attention"),
                ("grouped_attention_partial", "pipelined_attention_partial"),
                ("grouped_window_attention", "pipelined_window_attention"),
            )
            or before.arguments != after.arguments
            or before.bindings
            or after.bindings
            or checked.get(after.key, before.key) != before.key
        ):
            raise ValueError("pipeline changed the source bindings")
        if after.key in checked:
            continue
        source = export_spec(artifact_path(directory, data["kernels"][before.key]))[
            "kernel"
        ]
        record = additions[after.key]
        if after.kind.startswith("q4_half_"):
            from akas.kernels.definition import define

            spec = dict(
                kind=before.kind,
                parameters=before.parameters,
                contract=graph.contract,
                phase=graph.phase,
            )
            caps = dict(provider=data["provider"], target=data["target"])
            frozen_schedule = dict(
                implementation="linear.webgpu.short_half",
                half_layout=after.parameters["half_layout"],
                half_native=True,
                half_pad=1,
                half_k=16,
            )
            if after.parameters != dict(
                before.parameters, half_layout=frozen_schedule["half_layout"]
            ) or not tvm.ir.structural_equal(
                source, define(spec, frozen_schedule, caps)
            ):
                raise ValueError("Q4 half tiles differ from the frozen projection")
            physical = dict(
                frozen_schedule,
                half_k=record["schedule"].get("half_k", 16),
                half_pad=record["schedule"].get("half_pad", 1),
            )
            source = define(spec, physical, caps)
        stages = record["schedule"].get("load_stages", 1)
        tree = record["schedule"].get("tree", "shared")
        if (stages > 1 or tree != "shared") and after.parameters.get("contractions"):
            from tensor.compiler.hip.accumulation import pin_products

            source = pin_products(source, after.parameters["contractions"])
        names = dict(
            zip(
                (source.buffer_map[p].name for p in source.params),
                before.arguments,
                strict=True,
            )
        )
        schedule = transform_plan([source], [names])
        mode = record["schedule"].get("tile_loads", "masked")
        tile_pipeline = record["schedule"].get("tile_pipeline", "original")
        steps = tile_pipeline.split("+")
        layout, _, rows = steps[0].partition("-")
        current = source
        if layout in ("keys", "values", "kv"):
            stride = 17 if before.kind == "grouped_attention_partial" else 33
            for name in ("keys", "values") if layout == "kv" else (layout,):
                (expected,) = transform_plan([current], [names]).interleave_rows(
                    name,
                    stride=stride if name == "keys" else before.parameters["d"],
                    rows=int(rows),
                )
                if expected.kernel.same_as(current):
                    raise ValueError("layout left the shared tile unchanged")
                current = expected.kernel
        if "broadcast" in steps or "readlane" in steps:
            from tensor.compiler.hip.subgroup import fold_subgroup_guards

            decode = before.kind == "grouped_attention_partial"
            folded = current if decode else fold_subgroup_guards(current)
            (expected,) = transform_plan([folded], [names]).broadcast_rows(
                "probabilities" if decode else "probs", subgroup_size=32
            )
            if expected.kernel.same_as(folded):
                raise ValueError("broadcast left the probability tile unchanged")
            if steps[-1] == "stagger-raw":
                forwarded = expected.kernel
                (expected,) = transform_plan([forwarded], [names]).pipeline_tiles(
                    mode="stagger-raw", max_shared_bytes=65536
                )
                if expected.kernel.same_as(forwarded):
                    raise ValueError("staggered copy left the broadcast loop unchanged")
        elif layout in ("keys", "values", "kv"):
            if len(steps) != 1:
                raise ValueError("unknown attention layout combination")
        elif tile_pipeline != "original":
            (expected,) = schedule.pipeline_tiles(
                mode=tile_pipeline, max_shared_bytes=65536
            )
            if expected.kernel.same_as(source):
                raise ValueError("tile pipeline left the original loop unchanged")
        elif after.kind in ("grouped_attention_partial", "grouped_window_attention"):
            (expected,) = schedule.group_tile_loads(
                elements=record["schedule"].get("copy_elements", 1)
            )
        elif record["schedule"].get("prefetch"):
            (expected,) = schedule.prefetch_tiles()
            if expected.kernel.same_as(source):
                raise ValueError("prefetch left the original loop unchanged")
        elif mode != "masked":
            (expected,) = schedule.specialize_tiles(bound_indices=mode == "bounded")
        else:
            (expected,) = schedule.pipeline(stages=stages)
        kernel = expected.kernel
        if "readlane" in steps:
            kernel = kernel.with_attr("tensor.hip.broadcast", "readlane")
        if tree != "shared":
            (forwarded,) = transform_plan([kernel], [names]).wave_tree(subgroup_size=32)
            if forwarded.kernel.same_as(kernel):
                raise ValueError("tree rewrite left the original reduction unchanged")
            kernel = forwarded.kernel
        reads = record["schedule"].get("row_reads", "original")
        if reads != "original":
            if after.kind != "tree_rms" or reads not in ("retain", "prefetch"):
                raise ValueError("unexpected row read schedule")
            (retained,) = transform_plan([kernel], [names]).retain_inputs(
                prefetch=reads == "prefetch"
            )
            if retained.kernel.same_as(kernel):
                raise ValueError("row retention left the original traversal unchanged")
            kernel = retained.kernel
        if record["schedule"].get("packed_fma"):
            kernel = kernel.with_attr("tensor.hip.half_fma", "packed")
        threads = record["schedule"].get("regroup_threads", 0)
        blocks = record["schedule"].get("coarsen_blocks", 1)
        packed = after.kind.startswith("packed_")
        if packed:
            chosen = record["schedule"]
            coarsened = chosen["implementation"].endswith(":coarsened")
            if (
                coarsened != ("coarsen_blocks" in chosen)
                or coarsened
                and ("regroup_threads" in chosen or blocks not in (2, 4))
            ):
                raise ValueError("packed schedule disagrees with implementation")
        if threads or blocks != 1:
            from tensor.compiler.hip.subgroup import fold_subgroup_guards

            if not packed:
                raise ValueError("unexpected workgroup size schedule")
            folded = fold_subgroup_guards(kernel)
            launch = transform_plan([folded], [names])
            (regrouped,) = (
                launch.regroup(subgroup_size=32, threads=threads)
                if threads
                else launch.coarsen(subgroup_size=32, blocks=blocks)
            )
            if regrouped.kernel.same_as(folded):
                raise ValueError("regrouping left the original workgroup unchanged")
            kernel = regrouped.kernel
        packed_mode = record["schedule"].get(
            "packed_mode", "native" if after.kind == "packed_ffn" else "portable"
        )
        if packed_mode not in ("portable", "native"):
            kernel = kernel.with_attr(
                "tensor.hip.packed", packed_mode.removeprefix("native-")
            )
        if record["schedule"].get("native_align") or packed_mode.startswith("native"):
            kernel = kernel.with_attr("tensor.hip.byte_align", "native")
        if record["schedule"].get("permute") or tree == "permute":
            kernel = kernel.with_attr("tensor.hip.shuffle_xor", "permute")
        path = artifact_path(directory, record)
        actual = export_spec(path)["kernel"]
        if not tvm.ir.structural_equal(kernel, actual):
            raise ValueError("pipeline differs from the published reduction")
        # Window validation retains a separate expected copy of the immutable
        # query. Require its comparison as well as the declared result.
        outputs = ("q", "out") if after.kind.endswith("_window_attention") else ("out",)
        _verify_image(
            path,
            tuning,
            after,
            data["kernels"][before.key]["sha256"],
            outputs=outputs,
            schedule=record["schedule"] if packed else None,
        )
        checked[after.key] = before.key
    if checked.keys() != additions.keys():
        raise ValueError("incomplete reduction verification")
    return checked


def _overlap_sources(data, directory, graph, additions=None, *, qualified=None):
    """Check scratch ownership, argument order and the full producer chain."""
    from tensor.compiler.frontend.portable import export_spec
    import tvm
    from akas.ops.planning import graph_outputs

    before = Graph.from_metadata(data["forward"])
    if len(before.calls) != len(graph.calls):
        raise ValueError("staging changed the number of launches")
    references, verified = {}, {}
    seen = set(before.buffers)
    i = 0
    while i < len(graph.calls):
        if graph.calls[i] == before.calls[i]:
            i += 1
            continue
        params = graph.calls[i].parameters
        size = 3 if params["paired"] else 2
        old = before.calls[i : i + size]
        new = graph.calls[i : i + size]
        if [c.kind for c in old] != (
            ["rms", "ffn", "linear_add"] if size == 3 else ["rms", "linear"]
        ):
            raise ValueError("unexpected projection chain")
        expected = [list(c.arguments) for c in old]
        stages = []
        for j, consumer in enumerate(old[1:]):
            weights = consumer.arguments[1 : 3 if consumer.kind == "ffn" else 2]
            scratch = new[j].arguments[-len(weights) :]
            specs = []
            for name, s in zip(weights, scratch, strict=True):
                buf = graph.buffers[s]
                if (
                    s in seen
                    or graph.storage_owner(s) != s
                    or buf.role != "scratch"
                    or buf.dtype != "uint32"
                    or len(buf.shape) != 1
                ):
                    raise ValueError("staged expressions need fresh scratch")
                seen.add(s)
                specs.append((name, s, buf.shape[0]))
            expected[j].extend((*weights, *scratch))
            expected[j + 1].extend(scratch)
            stages.append((specs, params["stage_blocks"]))
        inputs = []
        for c in old:
            record = data["kernels"][c.key]
            inputs.append(
                (str(artifact_path(directory, record)), record["sha256"], c.arguments)
            )
        for j, (c, replacement) in enumerate(zip(old, new, strict=True)):
            if (
                replacement.kind != "overlap_" + c.kind
                or replacement.parameters != params
                or replacement.arguments != tuple(expected[j])
            ):
                raise ValueError("staged expressions changed their source bindings")
            key = replacement.key
            keys = tuple(call.key for call in old)
            if key in verified:
                if verified[key] != keys:
                    raise ValueError("inconsistent staged projection sources")
                continue
            verified[key] = keys
            if additions is None:
                names = (
                    tuple(f"arg{n}" for n in range(len(c.arguments)))
                    if j < size - 1
                    else ("x", "w", "residual", "out")
                    if c.kind == "linear_add"
                    else ("x", "w", "out")
                )
                references[key] = StagedReference(data["kernels"][c.key], names)
                continue
            candidate = additions["kernels"][key]
            kernel = staged_expressions_kernel(
                inputs,
                stages,
                j,
                candidate["schedule"].get("specialize", False),
                params.get("compact_scales", False),
                params.get("contractions") if c.kind == "ffn" else None,
            )
            if candidate["schedule"].get("native_align"):
                kernel = kernel.with_attr("tensor.hip.byte_align", "native")
            path = artifact_path(directory, candidate)
            actual = export_spec(path)["kernel"]
            if not tvm.ir.structural_equal(kernel, actual):
                raise ValueError("staged kernel differs from the frozen chain")
            outputs = graph_outputs(replacement, contract=graph.contract)
            names = tuple(
                kernel.buffer_map[arg].name
                for arg, n in zip(kernel.params, replacement.arguments, strict=True)
                if n in outputs
            )
            checked = _verify_image(
                path, additions["tuning"], replacement, inputs[j][1], outputs=names
            )
            if qualified is not None:
                qualified[key] = checked
        i += size
    return references if additions is None else verified


def _reuse_pipeline(replay, out, region, references, verified, device):
    """Reuse a complete searched region only on the identical physical inputs."""
    from akas.artifacts.write import copy

    source, donor = replay
    tuning = donor["tuning"]
    context = tuning["region_context"]
    keys = references.keys()
    operations = [
        op
        for op in tuning["operations"]
        if op.get("search_identity") == tuning["region_search"]
    ]
    recorded = Graph.from_metadata(context["graph"])
    if (
        not keys
        or len(operations) != len(keys)
        or any(not op.get("eligible_implementations") for op in operations)
        or {op["key"] for op in operations} != keys
        or recorded.calls != region.calls
        or recorded.buffers != region.buffers
        or recorded.phase != region.phase
        or recorded.contract != region.contract
        or context["bitwise_references"]
        != {k: v["sha256"] for k, v in references.items()}
        or tuning["verified_rewrite_inputs"] != verified
        or context["device"]["name"] != device.info["name"]
        or context["target"] != device.info["arch"]
        or context["provider"] != "hip"
        or context["settings"].get("hip_events")
        or not context["settings"]["cover_implementations"]
        or not context["settings"]["cache_working_set_bytes"]
        or not tuning["coverage"]["complete"]
        or coverage_gaps(tuning)
    ):
        raise ValueError("incompatible decode pipeline search")
    kernels = {key: donor["kernels"][key] for key in sorted(keys)}
    copy(source, out, kernels=kernels)
    return dict(
        kernels=kernels,
        tuning=dict(
            identity=tuning["region_search"],
            context=context,
            operations=operations,
            coverage=tuning["coverage"],
            excluded=[],
        ),
    )


def _compile_region(
    data,
    out,
    name,
    settings,
    *,
    device,
    search_settings,
    schedules,
    parent,
    compare_staged=False,
    replay=None,
):
    target = data["target"]
    original = data["tuning"]
    graph = Graph.from_metadata(data["forward"])
    interleave = settings.get("interleave_unpack") and graph.phase == "prefill"
    packed = bool(interleave and settings.get("packed_prefix_words"))
    overlap = settings.get("overlap_blocks") if not interleave else None
    if settings.get("interleave_unpack") and not (interleave or overlap):
        return
    norm = settings.get("wave_tree", False)
    wave = (
        settings.get("wave_decode", False)
        or settings.get("pipeline_decode", False)
        or settings.get("packed_decode", False)
    )
    pipeline = (
        settings.get("pipeline_ffn", False) or settings.get("packed_ffn", False) or wave
    )
    prefetch = settings.get("prefetch_half", False)
    q4_half = settings.get("q4_half", False)
    if (prefetch or q4_half) and graph.phase != "prefill":
        return
    tiles = ()
    rotary = settings.get("fuse_rotary", False)
    if rotary:
        tiles = ("rms", "rope")
    elif settings.get("pipeline_tiles"):
        tiles = ("grouped_attention_partial", "grouped_window_attention")
    elif settings.get("group_tile_loads"):
        tiles = ("tile_attention_partial", "tile_window_attention")
    elif settings.get("specialize_tiles"):
        tiles = ("attention_partial", "window_attention")
    if tiles and not any(c.kind in tiles for c in graph.calls):
        return
    half = settings.get("fuse_half_input", False)
    if half and not any(c.kind == "linear_half_input" for c in graph.calls):
        return
    if (pipeline or overlap) and graph.phase != "decode":
        return
    profile, verified = _physical_profile(
        data,
        out,
        graph,
        norm_only=norm,
        packed=packed,
        include_norm=norm
        or packed
        or half
        or bool(settings.get("projection_prefix_words"))
        or bool(overlap),
        pipeline=pipeline,
        wave=wave or bool(overlap),
        packed_decode=settings.get("packed_decode", False),
        tiles=tiles,
        prefetch=prefetch,
        q4_half=q4_half,
    )
    family = "normalization" if norm else "attention" if tiles else "linear"
    choices = [settings]
    if overlap and compare_staged:
        choices = [
            dict(settings, overlap_blocks=n) for n in (1, 2, 4, 8) if n <= overlap
        ]
    variants = [
        lower(
            Graph.from_metadata(data["forward"]),
            provider="hip",
            target=target,
            policy={family: choice},
            schedules=profile,
        )[0]
        for choice in choices
    ]
    graph = variants[0]
    # The original graph already has request mappings. Only compile the
    # replacements, without remapping old kernels or their state.
    # Each depth owns different scratch. Search their kernels together,
    # then publish only the calls and storage used by the chosen depths.
    for variant in variants[1:]:
        for buffer_name, buf in variant.buffers.items():
            if buffer_name not in graph.buffers:
                if buf.role != "scratch" or buf.alias_of is not None:
                    raise ValueError("unexpected staging allocation")
                graph.buffer(buffer_name, buf.shape, buf.dtype)
            elif buf != graph.buffer_at(buffer_name):
                raise ValueError("inconsistent staging allocation")
    region = graph.record_pass()
    region.replace_calls(
        c for variant in variants for c in variant.calls if c.key not in data["kernels"]
    )
    if not region.calls:
        return
    bundle = plan(
        prune_buffers(region),
        provider="hip",
        target=target,
        filename=f"{name}/region.json",
        schedules=schedules,
    )
    bundle.source_directory = f"{name}/sources"
    bundle.artifact_directory = f"{name}/kernels"
    references = {}
    if interleave:
        sources = _verify_horizontal(data, out, graph, None)
        if sources.keys() != region.requirements().keys():
            raise ValueError("missing unpack reference")
        for key, group in sources.items():
            kind, params = region.requirements()[key]
            if kind == "prefix_prepare":
                names = tuple(
                    f"arg{i}" for i in range(2 if params["producer"] == "cast" else 3)
                )
                references[key] = StagedReference(data["kernels"][group[0]], names)
            elif kind == "prefix_ffn":
                references[key] = StagedReference(
                    data["kernels"][group[1]], ("x", "w", "w2", "out")
                )
            else:
                references[key] = ParallelReference(
                    tuple(data["kernels"][group[n]] for n in _unpack_indices(kind))
                )
    if half or rotary:
        sources = (
            _rotary_sources(data, graph)[0]
            if rotary
            else _epilogue_sources(data, graph)
        )
        if sources.keys() != region.requirements().keys():
            raise ValueError("missing epilogue reference")
        references = {
            key: tuple(data["kernels"][k] for k in pair)
            for key, pair in sources.items()
        }
    if overlap:
        for variant in variants:
            references.update(_overlap_sources(data, out, variant))
        if references.keys() != region.requirements().keys():
            raise ValueError("missing overlap reference")
    if (pipeline or tiles or prefetch or q4_half or norm) and not rotary:
        before = Graph.from_metadata(data["forward"])
        for source, replacement in zip(before.calls, graph.calls, strict=True):
            if source != replacement:
                record = data["kernels"][source.key]
                if references.setdefault(replacement.key, record) != record:
                    raise ValueError("ambiguous pipeline reference")
        if references.keys() != region.requirements().keys():
            raise ValueError("missing pipeline reference")
    additions = (
        _reuse_pipeline(
            replay, out, prune_buffers(region), references, verified, device
        )
        if replay is not None
        else build(
            bundle,
            out,
            device=device,
            search_settings=search_settings,
            latency_history=False,
            bitwise_references=references,
        )
    )
    if rotary:
        graph = _select_rotary(data, out, graph, additions, references)
    elif half:
        _verify_epilogues(out, graph, references, additions)
        data["epilogue_sources"] = sources
    elif overlap:
        qualified = {}
        data["overlap_sources"] = {}
        for variant in variants:
            data["overlap_sources"].update(
                _overlap_sources(data, out, variant, additions, qualified=qualified)
            )
        if compare_staged:
            from akas.compilation.staged import compare_chains

            compare_chains(
                data, variants, additions, out, device, search_settings, qualified
            )
    elif pipeline or tiles or prefetch or q4_half or norm:
        sources = _verify_pipeline(
            data, out, graph, additions["kernels"], additions["tuning"]
        )
        data["pipeline_sources"] = {**data.get("pipeline_sources", {}), **sources}
    elif not settings.get("projection_prefix_words"):
        data["horizontal_sources"] = _verify_horizontal(
            data, out, graph, additions["kernels"], additions["tuning"]
        )
        if interleave:
            _apply_partitions(data, graph, additions)
    live = graph.requirements()
    kernels = {k: v for k, v in data["kernels"].items() if k in live}
    kernels.update({k: v for k, v in additions["kernels"].items() if k in live})
    data.update(
        forward=graph.metadata(),
        allocations=scratch_slots(graph),
        kernels=kernels,
        tuning=_compose_search(graph, kernels, original, additions["tuning"], parent),
    )
    data["tuning"]["verified_rewrite_inputs"] = verified


def _phase_search(settings, program, attention):
    """Use the same position split as Executor.decode_phase for batch one."""
    from dataclasses import replace

    if not settings.decode_positions:
        return {}
    config = program.get("decode_phases")
    if not config or not attention.get("pipeline_tiles"):
        raise ValueError("position search requires phased attention")
    short, long, threshold = (config[k] for k in ("short", "long", "threshold"))
    if short == long or type(threshold) is not int or threshold <= 0:
        raise ValueError("invalid decode phase split")
    result = {}
    for name, use_long in ((short, False), (long, True)):
        positions = tuple(
            n for n in settings.decode_positions if (n >= threshold) == use_long
        )
        rows = [p for p in program["phases"] if p["phase"] == name]
        if (
            not positions
            or len(rows) != 1
            or rows[0]["rows"] != 1
            or rows[0]["chunk"] != 1
        ):
            raise ValueError(
                "expected position coverage in both single-row decode phases"
            )
        result[name] = replace(settings, decode_positions=positions)
    return result


_DECODE_POLICIES = (
    "pipeline_ffn",
    "wave_decode",
    "pipeline_decode",
    "packed_ffn",
    "packed_decode",
)


def _decode_pipelines(program, choices):
    """Resolve per-phase search policies against the executable split."""
    from akas.artifacts.read import read_forward

    config = program.get("decode_phases") or {}
    names = {config.get("short"), config.get("long")}
    if len(names) != 2 or None in names or choices.keys() != names:
        raise ValueError("expected both decode phase choices")
    result = {}
    for name, choice in choices.items():
        if isinstance(choice, str):
            if choice not in _DECODE_POLICIES:
                raise ValueError("invalid decode pipeline policy")
            result[name] = (choice, None, None)
            continue
        directory, identity, option = choice
        directory = Path(directory).resolve()
        if option not in _DECODE_POLICIES:
            raise ValueError("invalid decode pipeline policy")
        if digest(directory / "program.json") != identity:
            raise ValueError("decode pipeline program changed")
        donor = read_program(directory)
        for key in (
            "decode_phases",
            "provider",
            "target",
            "config",
            "max_requests",
            "max_context",
            "model_options",
            "upload_options",
            "reset",
        ):
            if donor.get(key) != program.get(key):
                raise ValueError(f"decode pipeline mismatch: {key}")
        (current,) = [p for p in program["phases"] if p["phase"] == name]
        (prior,) = [p for p in donor["phases"] if p["phase"] == name]
        if (
            prior["chunk"] != 1
            or prior["rows"] != 1
            or dict(prior, sha256=current["sha256"]) != current
            or donor["policy"]["linear"].get(option) is not True
        ):
            raise ValueError("decode pipeline geometry or policy mismatch")
        data = read_forward(artifact_path(directory, prior))
        result[name] = (
            option,
            (directory, data),
            dict(
                program_sha256=identity,
                phase_sha256=prior["sha256"],
                option=option,
            ),
        )
    return result


def compile_regions(
    source,
    out,
    *,
    policy,
    device,
    search_settings,
    schedules=None,
    compare_staged=False,
    decode_pipelines=None,
):
    """Keep every unchanged kernel byte-identical within its original phase.

    Use only for matched experiments. The caller must qualify the resulting
    program, including the retained binaries, before measuring throughput.
    With an empty policy, decode_pipelines maps each decode phase name to a
    policy option for fresh search, or a (qualified bundle, program SHA-256,
    linear policy option) tuple for exact reuse. Rebuild
    the rewrite from the parent and require the full previous search to match.
    With compare_staged, overlap_blocks bounds the search. Each decode
    chain can keep its original ordered launches or choose a smaller prefix.
    """
    source, out = Path(source).resolve(), Path(out).resolve()
    program = read_program(source)
    if (
        program["provider"] != "hip"
        or device.info["provider"] != "hip"
        or program.get("rounds")
        or program.get("parallelism")
        or any(p.get("commit") or p.get("journal") for p in program["phases"])
        or not search_settings.cover_implementations
        or search_settings.only
    ):
        raise ValueError("expected a searched, single-device HIP token program")
    replays = {}
    if decode_pipelines is not None:
        if (
            policy
            or schedules is not None
            or search_settings.decode_positions
            or search_settings.hip_events
        ):
            raise ValueError(
                "prior decode searches require an empty policy and no overrides"
            )
        replays = _decode_pipelines(program, decode_pipelines)
    queues = dispatch_queues(policy.get("dispatch", {}), "hip")
    linear = policy.get("linear", {})
    attention = policy.get("attention", {})
    normalization = policy.get("normalization", {})
    projections = (
        not linear.keys() - {"parallel_projections", "projection_prefix_words"}
        and linear.get("parallel_projections") is True
    )
    unpack = linear.keys() == {"parallel_unpack"} and linear["parallel_unpack"] is True
    interleave = linear.get("interleave_unpack") is True or linear.get(
        "interleave_unpack"
    ) in ("nested", "cast")
    packed = linear.get("packed_prefix_words")
    if "packed_prefix_words" in linear and (
        not interleave or type(packed) is not int or packed not in (256, 512, 1024)
    ):
        raise ValueError(
            "expected interleaved unpack with 256, 512 or 1024 prefix words"
        )
    if "compact_scales" in linear and (
        type(linear["compact_scales"]) is not bool or "overlap_blocks" not in linear
    ):
        raise ValueError("compact_scales requires staged decode blocks")
    options = linear.keys() - {"packed_prefix_words", "compact_scales"}
    if interleave and options == {"interleave_unpack"}:
        unpack = True
    overlap = (
        (
            options == {"overlap_blocks"}
            or (interleave and options == {"interleave_unpack", "overlap_blocks"})
        )
        and type(linear["overlap_blocks"]) is int
        and linear["overlap_blocks"] in (1, 2, 4, 8)
    )
    pipeline = (
        len(linear) == 1
        and next(iter(linear)) in _DECODE_POLICIES
        and next(iter(linear.values())) is True
    )
    prefetch = linear.keys() == {"prefetch_half"} and linear["prefetch_half"] is True
    q4_half = linear.keys() == {"q4_half"} and linear["q4_half"] is True
    half = linear.keys() == {"fuse_half_input"} and linear["fuse_half_input"] is True
    if (
        policy.keys() - {"linear", "attention", "normalization", "dispatch"}
        or (
            normalization
            and (
                linear
                or attention
                or normalization.keys() != {"wave_tree"}
                or normalization["wave_tree"] is not True
            )
        )
        or (
            attention
            and (
                linear
                or attention.keys()
                not in (
                    {"specialize_tiles"},
                    {"group_tile_loads"},
                    {"pipeline_tiles"},
                    {"fuse_rotary"},
                )
                or next(iter(attention.values())) is not True
            )
        )
        or (
            linear
            and not (
                projections
                or unpack
                or pipeline
                or half
                or prefetch
                or q4_half
                or overlap
            )
        )
        or (
            not linear
            and not attention
            and not normalization
            and queues == 1
            and not replays
        )
    ):
        raise ValueError("expected a supported region or queue policy")
    if type(compare_staged) is not bool or (
        compare_staged
        and (
            not overlap
            or search_settings.samples < 3
            or search_settings.cache_working_set_bytes <= 0
        )
    ):
        raise ValueError("chain comparison requires conditioned staged decode search")
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("region build requires a separate output directory")
    phase_search = _phase_search(search_settings, program, attention)
    if phase_search:
        from dataclasses import replace

        search_settings = replace(search_settings, decode_positions=())
    out.mkdir(parents=True, exist_ok=False)
    program["parent_program_sha256"] = digest(source / "program.json")
    phases = list(program["phases"])
    if program.get("reset"):
        phases.append(program["reset"])
    for index, phase in enumerate(phases):
        data = copy(source, out, phase["path"])
        if digest(source / phase["path"]) != phase["sha256"]:
            raise ValueError("parent phase changed during region compilation")
        if phase is program.get("reset"):
            # Keep reset byte-identical, including its original serialization.
            (out / phase["path"]).write_bytes((source / phase["path"]).read_bytes())
            continue
        tuning = data.get("tuning", {})
        if (
            data.get("dispatch")
            or not tuning.get("profile")
            or not tuning.get("operations")
            or coverage_gaps(tuning)
            or not tuning.get("coverage", {}).get("complete")
        ):
            raise ValueError(
                "region compilation requires a fully searched ordered parent"
            )
        if replays and phase["phase"] not in replays:
            (out / phase["path"]).write_bytes((source / phase["path"]).read_bytes())
            continue
        if linear or attention or normalization or replays:
            settings = linear or attention or normalization
            replay = None
            if replays:
                option, replay, origin = replays[phase["phase"]]
                settings = {option: True}
                if origin is not None:
                    phase["pipeline_origin"] = origin
                else:
                    phase.pop("pipeline_origin", None)
                phase["policy"] = dict(
                    program["policy"],
                    linear={
                        **program["policy"]["linear"],
                        **settings,
                    },
                )
            _compile_region(
                data,
                out,
                f"regions/{index}",
                settings,
                device=device,
                search_settings=phase_search.get(phase["phase"], search_settings),
                schedules=schedules,
                parent=phase["sha256"],
                compare_staged=compare_staged,
                replay=replay,
            )
            if replays and (
                (
                    replay is not None
                    and data["tuning"].get("region_search")
                    != replay[1]["tuning"]["region_search"]
                )
                or data["tuning"].get("parent_phase_sha256") != phase["sha256"]
            ):
                raise ValueError("missing requested decode region")
            if phase["phase"] in phase_search:
                requested = phase_search[phase["phase"]].decode_positions
                recorded = data["tuning"]["region_context"]["settings"][
                    "decode_positions"
                ]
                if tuple(recorded) != requested:
                    raise ValueError("missing position search for decode phase")
        if queues > 1:
            data["dispatch"] = dict(version=1, queues=queues)
            if policy["dispatch"].get("concurrent_scratch"):
                data["allocations"] = scratch_slots(
                    Graph.from_metadata(data["forward"]), queues=queues
                )
        if "policy" in phase:
            for family, settings in policy.items():
                phase["policy"].setdefault(family, {}).update(settings)
        path = out / phase["path"]
        publish(path, data)
        phase["sha256"] = digest(path)
    for family, settings in policy.items():
        program["policy"].setdefault(family, {}).update(settings)
    read_program(out, manifest=program)
    publish(out / "program.json", program)
    return program
