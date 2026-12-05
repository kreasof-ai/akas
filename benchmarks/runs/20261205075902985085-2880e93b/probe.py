"""Run AKAS qualification and its stock streaming benchmark on Modal."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path("/workspace/akas")
incumbent = Path("/data/qwen4-program-final")
candidate = Path("/data/qwen4-program-continuation-v2")
prefill_only = Path("/data/qwen4-program-prefill-schedule")
fast = Path("/data/qwen4-program-chunked-fused-v2")
fuse_hyper = os.environ.get("QWEN4_FUSE_HYPER") == "1"
if fuse_hyper:
    prefill_only = fast.with_name(fast.name + "-bf16-kv")
    fast = Path("/data/qwen4-program-fused-hyper-v1")
history = Path("/data/qwen4-history")
work = Path("/tmp/qwen4-continuation")
script = "/workspace/qwen4_optimize_continuation.py"
geometry_seed_file = Path("/workspace/qwen4-geometry-seeds.json")


def tune_phase(phase, rows):
    from dataclasses import replace

    from akas.artifacts.schema import Bundle
    from akas.artifacts.write import publish
    from akas.compilation.emit import compile_kernel
    from akas.compilation.selection import kernels
    from akas.compilation.state import mapped_source
    from akas.compilation.tuning import SearchSettings, qualify
    from akas.graph import Graph
    from tensor.compiler.search import ScheduleProfile

    program = json.loads((incumbent / "program.json").read_text())
    record = next(
        record
        for record in program["phases"]
        if record["phase"] == phase and record["rows"] == rows
    )
    manifest = json.loads((incumbent / record["path"]).read_text())
    graph = Graph.from_metadata(manifest["forward"])
    target = manifest["target"]
    provider = manifest["provider"]
    updated = {}
    all_calls = graph.calls
    for key, (kind, params) in graph.requirements().items():
        if phase == "prefill":
            if kind not in ("gdn_conv", "qwen4_gdn_scan", "ple_gate", "expert_partial"):
                continue
        elif kind not in ("ple_gate", "bf16_linear") or (
            kind == "bf16_linear" and (params["k"] % 256 or params["o"] < 128)
        ):
            continue
        graph.calls = [call for call in all_calls if call.key == key]
        old = manifest["kernels"][key]
        old_profile = ScheduleProfile(
            dict(
                schema="tensor.schedule-profile.v1",
                provider=provider,
                target=target,
                entries=[dict(operation=kind, parameters=params, schedule=old["schedule"])],
            )
        )
        opts = dict(contract=graph.contract, provider=provider, target=target, phase=phase)
        req = graph.requirements()
        original = kernels(req, schedules=old_profile, record_implementation=True, **opts)[0]
        if kind == "gdn_conv":
            mapping = ((3,), rows, program["max_requests"])
            original = replace(original, source=mapped_source(original.source, mapping), mapping=mapping)
        bundle = Bundle({**manifest, "forward": graph.metadata()}, "phase.json", [original])
        try:
            selected, report = qualify(
                bundle,
                work,
                settings=SearchSettings(
                    budget=5 if kind == "expert_partial" else 4,
                    samples=3,
                    repeats=2,
                    cache_working_set_bytes=128 * 1024 * 1024,
                ),
            )
            result = report["operations"][0]["selected"]
            print("QUALIFIED", phase, rows, key, kind, params, result, flush=True)
            publish(work / f"{phase}-{rows}-{key}.json", report["operations"][0])
        except (RuntimeError, ValueError) as exc:
            print("KEEP INCUMBENT", phase, rows, key, kind, str(exc)[-2000:], flush=True)
            continue
        if result["score"] >= 0.99:
            continue
        declaration = kernels(req, schedules=selected, record_implementation=True, **opts)[0]
        if original.mapping is not None:
            declaration = replace(declaration, source=mapped_source(declaration.source, original.mapping))
        subdir = f"continuation/{phase}-{rows}"
        updated[key] = compile_kernel(
            candidate,
            declaration,
            target=target,
            source_directory=subdir + "/sources",
            artifact_directory=subdir + "/kernels",
        )
    publish(work / f"updated-{phase}-{rows}.json", updated)


def prepare_prefill_only():
    from akas.artifacts.read import read_program
    from akas.artifacts.write import publish
    from akas.benchmarking.provenance import digest

    if (prefill_only / "program.json").is_file():
        read_program(prefill_only)
        return
    shutil.copytree(incumbent / "programs", prefill_only / "programs")
    shutil.copytree(candidate / "continuation", prefill_only / "continuation")
    program = json.loads((incumbent / "program.json").read_text())
    for record in program["phases"]:
        if record["phase"] not in ("prefill", "prefill_state"):
            continue
        path = prefill_only / record["path"]
        manifest = json.loads(path.read_text())
        tuned = json.loads((candidate / record["path"]).read_text())
        for key, kernel in manifest["kernels"].items():
            if kernel["kind"] in ("gdn_conv", "expert_partial"):
                manifest["kernels"][key] = tuned["kernels"][key]
        publish(path, manifest)
        record["sha256"] = digest(path)
    publish(prefill_only / "program.json", program)
    read_program(prefill_only)


def profile(bundle, *, high_concurrency=True, prefill_only=False):
    from akas.artifacts.read import read_program
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    program = read_program(bundle)
    metadata = {
        "protocol": "cuda-captured-profile",
        "program": str(bundle),
        "program_sha256": digest(bundle / "program.json"),
    }
    recorder = Recorder(
        history,
        metadata,
        source_root=root,
        kind="diagnostic",
        dependency_sources={"tensor": Path("/workspace/tensor")},
    )
    recorder.artifact(script, "probe.py")
    cases = recorder.directory / "cases.json"
    cases.write_text(json.dumps([
        {
            "batch": phase["rows"], "chunk": phase["chunk"],
            "position": program["max_context"] - 1 if phase["phase"] == "decode" else 0,
        }
        for phase in program["phases"]
        if phase["phase"] == "prefill"
        or (not prefill_only and phase["phase"] == "decode"
            and (high_concurrency or phase["rows"] <= 16))
    ]))
    result = recorder.directory / "profile.json"
    try:
        subprocess.run(
            [sys.executable, "-u", "-m", "tools.cuda_profile", "--checkpoint", "/data/qwen4-35b-a3b-fp8",
             "--program", str(bundle), "--cases", str(cases), "--samples", "1", "--captured", "--out", str(result)],
            check=True, timeout=415,
        )
    finally:
        recorder.update(
            {"metadata": metadata, "results": []},
            final=True, status="passed" if result.exists() else "failed",
        )
        volume.commit()
        print("PROFILE", recorder.id, flush=True)


def fast_phase(phase, rows, chunk, destination):
    """Qualify new calls and retain matching binaries from the same phase."""
    from dataclasses import replace

    from akas.artifacts.schema import Bundle
    from akas.artifacts.write import publish
    from akas.benchmarking.provenance import digest
    from akas.compilation.buffers import scratch_slots
    from akas.compilation.compile import plan
    from akas.compilation.emit import compile_kernel
    from akas.compilation.liveness import state_prefill
    from akas.compilation.policy import lower
    from akas.compilation.rewrites import token_feedback
    from akas.compilation.selection import kernels
    from akas.compilation.state import mapped_source
    from akas.compilation.tuning import SearchSettings, qualify
    from akas.graph import Graph
    from akas.models.qwen4.model import compose
    from akas.models.qwen4.weights import Qwen4Checkpoint
    from tensor.compiler.search import ScheduleProfile

    mode = f"{phase}-b{rows}-t{chunk}"
    path_prefix = f"{'hyper' if fuse_hyper else 'fast'}/{mode}"
    previous = json.loads((prefill_only / "program.json").read_text())
    old_record = next(r for r in previous["phases"]
                      if (r["phase"], r["rows"], r["chunk"]) == (phase, rows, chunk))
    old = json.loads((prefill_only / old_record["path"]).read_text())
    target, provider = old["target"], old["provider"]
    checkpoint = Qwen4Checkpoint("/data/qwen4-35b-a3b-fp8", tokenizer=False)
    model_options = {"fused_experts": True, "sparse_prefill": False}
    if fuse_hyper:
        model_options["fused_hyper_mix"] = True
    graph = compose(
        checkpoint, rows=rows, chunk=chunk, max_requests=previous["max_requests"],
        max_context=previous["max_context"], **model_options,
    ).graph
    if phase == "prefill":
        graph, _ = lower(
            graph, policy={"gdn": {"chunk_size": 32}}, provider=provider, target=target,
        )
    else:
        assert token_feedback(graph, graph.request["inputs"], graph.request["prediction"], rows)
    options = dict(contract=graph.contract, provider=provider, target=target, phase=phase)
    built = plan(graph, provider=provider, target=target, filename=f"{path_prefix}/phase.json")
    graph = Graph.from_metadata(built.manifest["forward"])
    calls = {call.key: call for call in graph.calls}
    operations, records = [], {}
    for kernel in built.kernels:
        key = kernel.key
        previous_kernel = old["kernels"].get(key)
        p = kernel.parameters
        tune_existing = not fuse_hyper and (kernel.kind == "ple_gate" or (
            kernel.kind == "bf16_linear"
            and ((phase == "prefill" and p["r"] >= 2048 and p["o"] >= 256)
                 or (phase == "decode" and p["o"] in (1, 32, 288)))
        ))
        if (
            not tune_existing and previous_kernel is not None
            and previous_kernel["parameters"] == p
        ):
            records[key] = previous_kernel
            continue
        mini = graph.record_pass()
        mini.calls = [calls[key]]
        req = mini.requirements()
        preset = {}
        if kernel.kind == "expert_partial":
            preset = {"activation_vector": 16, "stages": 2 if rows > 1 else 1}
        elif kernel.kind == "fp8_expert_swiglu":
            if phase == "decode":
                preset = {"stages": 2, "threads": 128, "reuse_partial": True}
            elif rows > 1:
                preset = {"stages": 2, "reuse_partial": True}
        elif kernel.kind == "gdn_chunk_recurrent" and rows > 1:
            preset = {"value_tile": 64}
        elif kernel.kind == "ple_gate":
            preset = {"implementation": "qwen4.ple_gate:parallel"}
        elif kernel.kind == "hyper_project_mix":
            preset = {"tile": [32, 32, 64] if phase == "prefill" else [16, 16, 64]}
        elif kernel.kind == "bf16_linear":
            if phase == "prefill":
                preset = {"implementation": "linear.cuda.block_fp8:streamed", "tile": [64, 128, 64] if p["o"] >= 512 else [128, 64, 64]}
            elif p["o"] <= 32:
                preset = {"implementation": "linear.cuda.decode:skinny-bf16"}
            elif p["r"] >= 16:
                preset = {"implementation": "linear.cuda.block_fp8:streamed", "tile": [16, 32, 128]}
            else:
                preset = {"implementation": "linear.cuda.decode:vector-bf16", "vector": 4}
        if preset:
            preset = {**kernel.schedule, **preset}
            seed = ScheduleProfile(dict(
                schema="tensor.schedule-profile.v1", provider=provider, target=target,
                entries=[dict(operation=kernel.kind, parameters=kernel.parameters, schedule=preset)],
            ))
            kernel = kernels(req, schedules=seed, record_implementation=True, **options)[0]
            if built.kernels and previous_kernel is not None:
                mapped = next(item.mapping for item in built.kernels if item.key == key)
                if mapped is not None:
                    kernel = replace(kernel, source=mapped_source(kernel.source, mapped), mapping=mapped)
        try:
            selected, report = qualify(
                Bundle({**built.manifest, "forward": mini.metadata()}, "operation.json", [kernel]),
                fast / "tuning",
                settings=SearchSettings(
                    budget=4 if kernel.kind == "hyper_project_mix" else 1,
                    samples=2, repeats=2, cache_working_set_bytes=128 << 20,
                ),
            )
        except (RuntimeError, ValueError) as exc:
            if previous_kernel is None:
                raise
            print("KEEP OP", mode, kernel.kind, p, str(exc)[-900:], flush=True)
            records[key] = previous_kernel
            continue
        result = report["operations"][0]
        operations.append(result)
        print("FAST OP", mode, kernel.kind, p, result["selected"], flush=True)
        publish(destination / f"{mode}-{key}.json", result)
        winner = kernels(req, schedules=selected, record_implementation=True, **options)[0]
        if kernel.mapping is not None:
            winner = replace(winner, source=mapped_source(winner.source, kernel.mapping))
        records[key] = compile_kernel(
            fast, winner, target=target, provider=provider,
            source_directory=path_prefix + "/sources",
            artifact_directory=path_prefix + "/kernels",
        )
    manifest = {**built.manifest, "kernels": records, "tuning": {
        "operations": operations, "reused_program_sha256": digest(prefill_only / "program.json"),
    }}
    publish(fast / built.filename, manifest)
    entries = [{**old_record, "path": built.filename, "sha256": digest(fast / built.filename)}]
    if phase == "prefill":
        state_graph = state_prefill(graph)
        if state_graph is not None:
            state_path = f"{path_prefix}/state.json"
            publish(fast / state_path, {
                **manifest, "forward": state_graph.metadata(), "allocations": scratch_slots(state_graph),
                "kernels": {key: records[key] for key in state_graph.requirements()},
            })
            state_record = next(r for r in previous["phases"]
                                if (r["phase"], r["rows"], r["chunk"]) == ("prefill_state", rows, chunk))
            entries.append({**state_record, "path": state_path, "sha256": digest(fast / state_path)})
    publish(destination / (mode + "-records.json"), entries)


def rebuild_fast():
    from akas.artifacts.read import read_program
    from akas.artifacts.write import publish
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    if (fast / "program.json").is_file():
        read_program(fast)
        return
    original = read_program(prefill_only)
    directories = ["programs", "continuation"]
    if fuse_hyper:
        directories.append("fast")
    for name in directories:
        if not (fast / name).is_dir():
            shutil.copytree(prefill_only / name, fast / name)
    metadata = {
        "protocol": "operation-search",
        "program": str(prefill_only),
        "seed_sha256": digest(prefill_only / "program.json"),
    }
    recorder = Recorder(
        history,
        metadata,
        source_root=root, kind="diagnostic", dependency_sources={"tensor": Path("/workspace/tensor")},
    )
    recorder.artifact(script, "probe.py")
    phases = recorder.directory / "phase-build"
    phases.mkdir()
    source = recorder.record["source"]["tree_sha256"]
    tensor_source = recorder.record["dependency_sources"]["tensor"]["tree_sha256"]
    resumable = []
    for path in sorted((history / "runs").glob("*/phase-build"), reverse=True):
        if path == phases:
            continue
        saved = json.loads((path.parent / "run.json").read_text())
        if (
            saved["source"]["tree_sha256"] == source
            and saved["dependency_sources"]["tensor"]["tree_sha256"] == tensor_source
            and (path.parent / "probe.py").is_file()
            and not fuse_hyper
        ):
            resumable.append(path)
    try:
        records = []
        for record in original["phases"]:
            phase, rows, chunk = (record[name] for name in ("phase", "rows", "chunk"))
            if phase == "prefill_state":
                continue
            mode = f"{phase}-b{rows}-t{chunk}"
            phase_path = phases / f"{mode}-records.json"
            for prior in resumable:
                saved_records = prior / phase_path.name
                if saved_records.is_file():
                    entries = json.loads(saved_records.read_text())
                    if all(
                        (fast / entry["path"]).is_file()
                        and digest(fast / entry["path"]) == entry["sha256"]
                        and json.loads((fast / entry["path"]).read_text())["tuning"][
                            "reused_program_sha256"
                        ] == metadata["seed_sha256"]
                        for entry in entries
                    ):
                        for item in prior.glob(mode + "-*.json"):
                            shutil.copyfile(item, phases / item.name)
                        print("REUSE CHECKED PHASE", mode, prior.parent.name, flush=True)
                        break
            if not phase_path.is_file():
                subprocess.run(
                    [sys.executable, "-u", script, "--fast-phase", phase, str(rows), str(chunk), str(phases)],
                    check=True,
                    timeout=680 if phase == "prefill" else 350,
                    env=dict(os.environ, OPENBLAS_NUM_THREADS="6", AKAS_SKIP_AUTOTUNE="1"),
                )
            records.extend(json.loads(phase_path.read_text()))
            volume.commit()
        model_options = {
            **original["model_options"], "fused_experts": True, "sparse_prefill": False,
        }
        if fuse_hyper:
            model_options["fused_hyper_mix"] = True
        publish(fast / "program.json", {
            **original, "phases": records,
            "model_options": model_options,
            "policy": {"gdn": {"chunk_size": 32}},
        })
        read_program(fast)
        recorder.update(
            {"metadata": {**metadata, "program_sha256": digest(fast / "program.json")}, "results": []},
            final=True, status="passed",
        )
    except BaseException:
        recorder.update(
            {"metadata": metadata, "results": []},
            final=True, status="failed",
        )
        raise
    finally:
        volume.commit()
        print("FAST BUILD", recorder.id, flush=True)


def run(
    conservative, profile_only, fast_build, repeats, quality, benchmark_only,
    reference_id, canonical_reference_id,
):
    os.chdir(root)
    if fast_build:
        rebuild_fast()
        try:
            benchmark(fast, repeats=repeats)
        finally:
            if quality:
                quality_check(reference_id, canonical_reference_id)
            if profile_only:
                profile(fast)
        return
    if benchmark_only:
        bundle = declare_cache(fast)
        try:
            benchmark(bundle, repeats=repeats)
        finally:
            if quality:
                quality_check(reference_id, canonical_reference_id, bundle)
        return
    if quality:
        quality_check(reference_id, canonical_reference_id)
        return
    if profile_only:
        profile(prefill_only)
        return
    if conservative:
        prepare_prefill_only()
        volume.commit()
        benchmark(prefill_only)
        return

    from akas.artifacts.read import read_program
    from akas.artifacts.write import publish
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    work.mkdir(parents=True, exist_ok=True)
    if candidate.exists():
        raise FileExistsError(candidate)
    shutil.copytree(incumbent / "programs", candidate / "programs")
    program = json.loads((incumbent / "program.json").read_text())
    recorder = Recorder(
        history,
        {"protocol": "operation-search", "program": str(incumbent)},
        source_root=root,
        kind="diagnostic",
        dependency_sources={"tensor": Path("/workspace/tensor")},
    )
    recorder.artifact(script, "probe.py")
    updates = {}
    try:
        for phase, rows in (("prefill", 1), ("decode", 1), ("decode", 4), ("prefill", 4)):
            try:
                subprocess.run(
                    [sys.executable, "-u", script, "--tune-phase", phase, str(rows)],
                    check=True,
                    timeout=390 if phase == "prefill" else 200,
                )
                updates[phase, rows] = json.loads(
                    (work / f"updated-{phase}-{rows}.json").read_text()
                )
            except (subprocess.SubprocessError, FileNotFoundError) as exc:
                print("KEEP PHASE", phase, rows, exc, flush=True)
        for record in program["phases"]:
            phase = record["phase"]
            changed = updates.get(("prefill" if phase == "prefill_state" else phase, record["rows"]))
            if not changed:
                continue
            path = candidate / record["path"]
            manifest = json.loads(path.read_text())
            for key in manifest["kernels"].keys() & changed.keys():
                manifest["kernels"][key] = changed[key]
            publish(path, manifest)
            record["sha256"] = digest(path)
        if not any(updates.values()):
            raise RuntimeError("No operation met the qualification and selection criteria")
        publish(candidate / "program.json", program)
        read_program(candidate)
    finally:
        for path in work.glob("*.json"):
            recorder.artifact(path, "search/" + path.name)
        passed = (candidate / "program.json").exists()
        recorder.update(
            {"metadata": {"protocol": "operation-search"}, "results": []},
            final=True,
            status="passed" if passed else "failed",
        )
        volume.commit()
    print("CANDIDATE", recorder.id, candidate, flush=True)
    benchmark(candidate)


def quality_check(reference_id, canonical_reference_id, bundle=None):
    try:
        from qwen4_reference import compare

        compare(
            "/data/qwen4-35b-a3b-fp8", bundle or fast, history, reference_id or None,
            canonical_reference_id or None,
        )
    finally:
        volume.commit()


def declare_cache(bundle):
    """Recover the BF16 cache declaration omitted from the first merged manifest."""
    from akas.artifacts.read import read_program, validate_program
    from akas.artifacts.write import publish

    data = read_program(bundle)
    if data["model_options"].get("kv_dtype") is not None:
        return bundle
    destination = bundle.with_name(bundle.name + "-bf16-kv")
    for name in ("programs", "continuation", "fast"):
        if not (destination / name).is_dir():
            shutil.copytree(bundle / name, destination / name)
    data["model_options"]["kv_dtype"] = read_program(prefill_only)["model_options"]["kv_dtype"]
    validate_program(destination, data)
    publish(destination / "program.json", data)
    volume.commit()
    return destination


def benchmark(bundle, *, repeats=1, prefill_priority=False):
    bundle = declare_cache(bundle)
    checkpoint = root / "build/checkpoints/qwen4-35b-a3b-fp8"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        checkpoint.symlink_to("/data/qwen4-35b-a3b-fp8")
    try:
        subprocess.run(
            [
                sys.executable, "-u", "-m", "tools.baselines", "akas", "qwen4-35b-a3b-fp8",
                "--format", "fp8", "--bundle", str(bundle), "--optimized", "--streaming",
                "--workload", "concurrent-prefill-v1", "--seconds", "540", "--repeats", str(repeats),
                "--history", str(history),
            ],
            check=True,
            timeout=570,
            env=dict(
                os.environ,
                AKAS_PREFILL_PRIORITY="1" if prefill_priority else "0",
            ),
        )
    finally:
        volume.commit()


def retune_phase(seed, destination, phase, rows, chunk, evidence, *, variant):
    """Search the expensive operations and reuse matching, verified phase artifacts."""
    from dataclasses import replace
    from akas.artifacts.read import artifact_path
    from akas.artifacts.schema import Bundle
    from akas.artifacts.write import publish
    from akas.benchmarking.provenance import digest
    from akas.compilation.compile import plan
    from akas.compilation.emit import compile_kernel
    from akas.compilation.policy import lower
    from akas.compilation.selection import kernels
    from akas.compilation.state import mapped_source
    from akas.compilation.tuning import SearchSettings, qualify
    from akas.compilation.validate import kernel_bindings
    from akas.graph import Graph
    from tensor.artifacts.format import read_artifact
    from tensor.compiler.search import ScheduleProfile

    parent = json.loads((seed / "program.json").read_text())
    source_rows = rows
    if variant == "geometry":
        source_rows = 4 if phase == "prefill" else 256
    original = parent["reset"] if phase == "reset" else next(
        r for r in parent["phases"] if (r["phase"], r["rows"], r["chunk"]) == (phase, source_rows, chunk)
    )
    prior = json.loads(artifact_path(seed, original).read_text())
    graph = Graph.from_metadata(prior["forward"])
    target, provider = prior["target"], prior["provider"]
    if variant in ("packed", "geometry", "fp4", "gdn-int8"):
        from akas.compilation.rewrites import token_feedback
        from akas.models.qwen4.model import compose
        from akas.models.qwen4.weights import Qwen4Checkpoint

        checkpoint = Qwen4Checkpoint("/data/qwen4-35b-a3b-fp8", tokenizer=False)
        model_options = dict(parent["model_options"])
        if variant == "packed":
            model_options["packed_experts"] = True
        if variant == "fp4":
            model_options["kv_dtype"] = "nvfp4"
        if variant == "gdn-int8":
            model_options["gdn_state_dtype"] = "int8"
        graph = compose(
            checkpoint, rows=rows, chunk=chunk, max_requests=parent["max_requests"],
            max_context=parent["max_context"], **model_options,
        ).graph
        lower(graph, policy=parent["policy"], provider=provider, target=target)
        if phase == "decode":
            assert token_feedback(graph, graph.request["inputs"], graph.request["prediction"], rows)
        if phase == "reset" and variant == "gdn-int8":
            from math import prod
            from akas.graph import Graph
            reset_graph = Graph(contract="state", phase="reset")
            reset_mapping = reset_graph.buffer("mapping", (1,), "int32", role="input")
            state_specs = {
                name: spec for name, spec in graph.buffers.items()
                if spec.role == "state"
            }
            for name in graph.request["reset"]:
                spec = state_specs[name]
                state = reset_graph.buffer(name, spec.shape, spec.dtype, role="state")
                width = prod(spec.shape[1:])
                rows_view = reset_graph.view(
                    name + ".rows", state, (parent["max_requests"], width)
                )
                reset_graph(
                    "clear_rows",
                    dict(
                        rows=1,
                        pool=parent["max_requests"],
                        width=width,
                        dtype=spec.dtype,
                    ),
                    reset_mapping,
                    rows_view,
                )
            graph = reset_graph
    elif variant == "recurrent":
        states = {
            f"state.{layer}.0"
            for layer, kind in enumerate(parent["config"]["layers"])
            if kind == "linear_attention"
        }
        for row in prior["forward"]["buffers"]:
            if row["name"] in states or row.get("alias_of") in states:
                graph.replace_buffer(row["name"], dtype="bfloat16")
        if phase == "reset":
            graph.replace_calls(
                replace(call, parameters={**call.parameters, "dtype": "bfloat16"})
                if graph.storage_owner(call.arguments[-1]) in states else call
                for call in graph.calls
            )
        else:
            graph.replace_calls(
                replace(call, parameters={**call.parameters, "state_dtype": "bfloat16"})
                if call.kind in ("gdn_mapped_recurrent", "gdn_chunk_recurrent")
                else call for call in graph.calls
            )
    elif variant == "dense" and phase in ("prefill", "decode"):
        lower(graph, policy={"qwen4": {"fuse_hyper": True}}, provider=provider, target=target)

    phase_name = f"{phase}-b{rows}-t{chunk}"
    directory = f"retuned-{phase_name}"
    built = plan(graph, provider=provider, target=target, filename=f"{directory}/phase.json")
    graph = Graph.from_metadata(built.manifest["forward"])
    calls = {call.key: call for call in graph.calls}
    records, operations = {}, []
    options = dict(contract=graph.contract, provider=provider, target=target, phase=graph.phase)
    prior_by_kind = {row["kind"]: row for row in prior["kernels"].values()}
    prior_linear = {
        (r["parameters"]["k"], r["parameters"]["o"]): r["schedule"]
        for r in prior["kernels"].values() if r["kind"] == "bf16_linear"
    }
    prior_geometry_schedules = (
        json.loads(geometry_seed_file.read_bytes())["phases"][phase_name]
        if variant == "geometry" else {}
    )

    for original_kernel in built.kernels:
        key = original_kernel.key
        p, kind = original_kernel.parameters, original_kernel.kind
        existing = prior["kernels"].get(key)
        tune = variant == "dense" and (
            (kind == "bf16_linear" and p["o"] < 100_000 and (
                (phase == "prefill" and p["o"] >= 288) or
                (phase == "decode" and p["o"] >= 128)
            )) or kind in ("fp8_expert_swiglu", "expert_partial")
        )
        if variant == "decode-attention":
            tune = kind in ("qsa_attention", "qsa_partial")
        if variant == "fp4":
            tune = kind in ("attention_kv", "attention", "qsa_attention", "qsa_partial")
        if variant == "gdn-int8":
            tune = kind in (
                "gdn_mapped_recurrent_int8",
                "qwen4_gdn_scan_int8",
                "hyper_mix",
                "hyper_update",
                "hyper_project_mix",
                "hyper_update_norm",
                "gdn_prepare",
                "qwen4_gdn_norm",
                "moe_combine",
            )
        if variant == "beta-probe":
            tune = kind in ("gdn_prepare", "qwen4_gdn_norm", "moe_combine")
        if existing is not None:
            if existing["kind"] != kind or existing["parameters"] != p:
                raise ValueError(f"reused kernel contract differs at {phase_name}: {key}")
            archived = artifact_path(destination, existing)
            signature, _ = read_artifact(archived)
            kernel_bindings(graph, key, signature["arguments"])
            if not tune:
                records[key] = existing
                continue
        mini = graph.record_pass()
        mini.replace_calls([calls[key]])
        req = mini.requirements()
        if kind == "gdn_prepare":
            from akas.kernels.registry import implementations
            print(
                "CHILD GDN PREPARE",
                [item for item in implementations() if item.kind == "gdn_prepare"],
                "REQ",
                req,
                flush=True,
            )
        preset = existing["schedule"] if existing is not None else {}
        if variant == "decode-attention" and kind == "qsa_attention":
            preset = {"tile_tokens": 64, "threads": 256, **preset}
        elif kind == "hyper_project_mix" and p["r"] > 4:
            preset = {"tile": [32, 32, 64] if phase == "prefill" else [16, 32, 64], "stages": 2}
        elif variant == "recurrent" and kind in ("gdn_chunk_recurrent", "gdn_mapped_recurrent"):
            preset = prior_by_kind[kind].get("schedule", {})
        elif kind == "hyper_update_norm":
            preset = {"threads": 256 if phase == "prefill" else 128}
        elif variant == "packed" and kind in ("fp8_expert_swiglu", "expert_partial"):
            preset = prior_by_kind[kind]["schedule"]
        elif variant == "geometry":
            if kind == "bf16_linear":
                preset = prior_linear.get((p["k"], p["o"]), {})
            elif kind in ("fp8_expert_swiglu", "expert_partial", "gdn_chunk_recurrent", "gdn_mapped_recurrent", "qsa_attention", "ple_gate"):
                preset = prior_by_kind[kind]["schedule"]
        saved_schedule = prior_geometry_schedules.get(key)
        if saved_schedule is not None:
            if (saved_schedule["kind"], saved_schedule["parameters"]) != (kind, p):
                raise ValueError(f"geometry seed contract differs at {phase_name}: {key}")
            preset = saved_schedule["schedule"]
        start = ScheduleProfile(dict(
            schema="tensor.schedule-profile.v1", provider=provider, target=target,
            entries=[dict(operation=kind, parameters=p, schedule=preset)],
        ))
        kernel = kernels(req, schedules=start, record_implementation=True, **options)[0]
        if original_kernel.mapping is not None:
            kernel = replace(kernel, source=mapped_source(kernel.source, original_kernel.mapping),
                             mapping=original_kernel.mapping)
        budget = 1
        if kind == "bf16_linear":
            budget = 6 if phase == "prefill" or rows >= 16 else 4
        if kind in ("fp8_expert_swiglu", "expert_partial", "hyper_project_mix", "hyper_update_norm"):
            budget = 5
        if kind == "gdn_mapped_recurrent":
            budget = 4
        if variant == "decode-attention" and tune:
            budget = 6 if kind == "qsa_attention" else 3
        if variant in ("fp4", "gdn-int8") and tune:
            budget = 4
        if saved_schedule is not None:
            budget = 1
        try:
            selected, report = qualify(
                Bundle({**built.manifest, "forward": mini.metadata()}, "operation.json", [kernel]),
                destination / "tuning",
                settings=SearchSettings(budget=budget, samples=3, repeats=2,
                                        cache_working_set_bytes=128 << 20),
            )
        except (RuntimeError, ValueError) as exc:
            if existing is None:
                raise
            print("RETAIN", phase_name, kind, p, str(exc)[-600:], flush=True)
            records[key] = existing
            continue
        operation = report["operations"][0]
        winner = operation["selected"]
        operations.append(operation)
        print("RETUNE", phase_name, kind, p, winner, flush=True)
        publish(evidence / f"{phase_name}-{key}.json", operation)
        changed_semantics = (
            variant == "gdn-int8"
            and kind in (
                "hyper_mix",
                "hyper_update",
                "hyper_project_mix",
                "hyper_update_norm",
                "gdn_prepare",
                "qwen4_gdn_norm",
                "moe_combine",
            )
        ) or (
            variant == "beta-probe"
            and kind in ("gdn_prepare", "qwen4_gdn_norm", "moe_combine")
        )
        if (
            existing is not None
            and winner["score"] >= 0.975
            and not changed_semantics
        ):
            records[key] = existing
            continue
        chosen = kernels(req, schedules=selected, record_implementation=True, **options)[0]
        if kernel.mapping is not None:
            chosen = replace(chosen, source=mapped_source(chosen.source, kernel.mapping))
        records[key] = compile_kernel(
            destination, chosen, target=target, provider=provider,
            source_directory=directory + "/sources", artifact_directory=directory + "/kernels",
        )
    path = destination / built.filename
    profile = dict(
        schema="tensor.schedule-profile.v1", provider=provider, target=target,
        entries=[
            dict(operation=kernel["kind"], parameters=kernel["parameters"],
                 schedule=kernel.get("schedule") or {})
            for kernel in records.values()
        ],
    )
    publish(path, {
        **built.manifest,
        "kernels": records,
        "tuning": {"operations": operations, "profile": profile},
    })
    record = dict(original, path=built.filename, sha256=digest(path))
    if variant == "geometry":
        record.update(rows=rows, chunk=chunk)
    publish(evidence / (phase_name + "-record.json"), record)


def bundle_files(directory, program):
    """Resolve only the checksum-verified members of a compiled AR bundle."""
    from akas.artifacts.read import artifact_path, artifacts

    stored = set()
    for phase in [*program["phases"], program["reset"]]:
        path = artifact_path(directory, phase)
        stored.add(path)
        manifest = json.loads(path.read_text())
        stored.update(artifact_path(directory, item) for item in artifacts(manifest["kernels"]))
    return sorted(stored)


def combine_prefill(seed, donor, destination, parent, phase):
    """Bind the qualified packed experts and BF16 recurrent kernel in one phase."""
    from dataclasses import replace

    from akas.artifacts.read import artifact_path, read_program
    from akas.artifacts.write import publish
    from akas.benchmarking.provenance import digest
    from akas.compilation.validate import kernel_bindings
    from akas.graph import Graph
    from tensor.artifacts.format import read_artifact

    rows, chunk = phase["rows"], phase["chunk"]
    packed = next(row for row in read_program(donor)["phases"]
                  if (row["phase"], row["rows"], row["chunk"]) == ("prefill", rows, chunk))
    prior = [
        (directory, json.loads(artifact_path(directory, entry).read_text()))
        for directory, entry in ((seed, phase), (donor, packed))
    ]
    provider, target = parent["provider"], parent["target"]
    manifest = prior[1][1]
    graph = Graph.from_metadata(manifest["forward"])
    recurrent = Graph.from_metadata(prior[0][1]["forward"])
    for name, spec in tuple(graph.buffers.items()):
        if spec.role == "state":
            expected = recurrent.buffers[name]
            if (spec.shape, spec.alias_of) != (expected.shape, expected.alias_of):
                raise ValueError(f"combined prefill state layout differs: {name}")
            if spec.dtype != expected.dtype:
                graph.replace_buffer(name, dtype=expected.dtype)
    graph.replace_calls(
        replace(call, parameters={**call.parameters, "state_dtype": parent["model_options"]["gdn_state_dtype"]})
        if call.kind == "gdn_chunk_recurrent" else call for call in graph.calls
    )
    kernels = {}
    for key, (kind, parameters) in graph.requirements().items():
        matches = [(directory, manifest["kernels"][key]) for directory, manifest in prior
                   if key in manifest["kernels"]]
        if not matches:
            raise ValueError(f"unqualified combined prefill operation: {kind} {parameters}")
        directory, entry = matches[0]
        if (entry["kind"], entry["parameters"]) != (kind, parameters):
            raise ValueError(f"combined prefill operation contract differs: {key}")
        binary = artifact_path(directory, entry)
        signature, _ = read_artifact(binary)
        kernel_bindings(graph, key, signature["arguments"])
        if directory == donor:
            relative = Path("packed-prefill") / binary.relative_to(donor.resolve())
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(binary, path)
            entry = {**entry, "path": relative.as_posix()}
        kernels[key] = entry
    profile = dict(
        schema="tensor.schedule-profile.v1", provider=provider, target=target,
        entries=[
            dict(operation=row["kind"], parameters=row["parameters"], schedule=row.get("schedule") or {})
            for row in kernels.values()
        ],
    )
    operation_checks = {
        item["key"]: item
        for _, manifest in prior
        for item in manifest.get("tuning", {}).get("operations", ())
        if item["key"] in kernels
    }
    filename = f"combined-prefill-b{rows}-t{chunk}/phase.json"
    path = destination / filename
    publish(path, {
        **manifest, "forward": graph.metadata(), "kernels": kernels,
        "tuning": dict(operations=list(operation_checks.values()), profile=profile),
    })
    return {**phase, "path": filename, "sha256": digest(path)}


def run_expert_precision_probe():
    import numpy as np
    import torch
    from qwen4_reference import (
        Fp64Experts,
        Qwen4Checkpoint,
        eager_logits,
        load_checkpoint_tensor,
        probe_prompts,
    )
    from akas.checkpoints.safetensors import read_tensor

    class Variant(Fp64Experts):
        mode = "fp64"

        def project(self, activation, expert, projection):
            key = f"{self.prefix}{expert}.{projection}.weight"
            checkpoint = self.checkpoint
            bits = torch.from_numpy(
                read_tensor(checkpoint.tensors[key]).copy()
            ).to(activation.device)
            scales = load_checkpoint_tensor(
                checkpoint, key + "_scale_inv", activation.device
            )
            weights = bits.view(torch.float8_e4m3fn).to(torch.float64)
            scales = scales.to(torch.bfloat16).to(torch.float64)
            weights *= scales.repeat_interleave(128, dim=0).repeat_interleave(
                128, dim=1
            )
            if self.mode == "fp32":
                return (activation.float() @ weights.float().T).to(torch.bfloat16)
            if self.mode == "bf16":
                return (activation.to(torch.bfloat16) @ weights.to(torch.bfloat16).T).to(
                    torch.bfloat16
                )
            return (activation @ weights.T).to(torch.bfloat16)

    checkpoint = Qwen4Checkpoint("/data/qwen4-35b-a3b-fp8", tokenizer=False)
    prompts = probe_prompts(checkpoint)
    reference = np.load(
        "/data/qwen4-reference-history/runs/"
        "20261204220023735572-d6a2ac94/logits.npz"
    )
    for mode in ("fp64", "fp32", "bf16"):
        Variant.mode = mode

        def transform(model):
            for index, layer in enumerate(model.model.layers):
                scope = f"model.language_model.layers.{index}."
                layer.mlp.experts = Variant(checkpoint, scope + "mlp.experts.")

        trial = eager_logits(checkpoint, prompts, "cuda", transform=transform)
        for name, rows in trial.items():
            actual, expected = rows[0], reference[name][0]
            difference = actual.astype("float64") - expected
            print(
                "EXPERT PRECISION",
                {
                    "mode": mode,
                    "prompt": name,
                    "actual": int(actual.argmax()),
                    "expected": int(expected.argmax()),
                    "rms": float(np.sqrt(np.mean(difference**2))),
                    "logit_2": float(actual[2]),
                    "logit_3710": float(actual[3710]),
                },
                flush=True,
            )
            torch.cuda.empty_cache()


def run_beta_quality(bundle):
    quality_check(
        "20261204220023735572-d6a2ac94",
        "20261204234925960094-a3018845",
        bundle,
    )


def build_beta_probe():
    """Rebuild only the B1 phases affected by GDN/norm rounding fixes."""
    from akas.artifacts.read import read_program
    from akas.artifacts.write import publish
    from akas.benchmarking.provenance import digest

    seed = Path(
        "/data/qwen4-program-hyper-retuned-bf16-recurrent-packed-prefill-gdn-int8-v5"
    )
    destination = seed.with_name(seed.name.replace("-v5", "-v6"))
    if (destination / "program.json").is_file():
        return destination
    program = read_program(seed)
    for member in bundle_files(seed, program):
        path = destination / member.relative_to(seed.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member, path)
    evidence = destination / "beta-evidence"
    evidence.mkdir(exist_ok=True)
    records = []
    for phase, rows, chunk in (
        ("prefill", 1, 2048),
        ("decode", 1, 1),
    ):
        retune_phase(
            seed,
            destination,
            phase,
            rows,
            chunk,
            evidence,
            variant="beta-probe",
        )
        records.append(
            json.loads(
                (evidence / f"{phase}-b{rows}-t{chunk}-record.json").read_text()
            )
        )
    phases = [
        next(
            (
                record
                for record in records
                if (record["phase"], record["rows"], record["chunk"])
                == (phase["phase"], phase["rows"], phase["chunk"])
            ),
            phase,
        )
        for phase in program["phases"]
    ]
    candidate = {**program, "phases": phases}
    publish(destination / "program.json", candidate)
    volume.commit()
    print("BETA PROBE", destination, digest(destination / "program.json"), flush=True)
    return destination


def retune_program(variant, *, seed_bundle=None):
    import ast

    if variant == "scheduler":
        return Path("/data/qwen4-program-hyper-retuned-bf16-recurrent-packed-prefill")

    from akas.artifacts.read import artifact_path, read_program, validate_program
    from akas.artifacts.write import publish
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    seed = fast.with_name(fast.name + "-bf16-kv")
    dense = Path("/data/qwen4-program-hyper-retuned")
    destination = dense
    if variant == "recurrent":
        seed, destination = dense, dense.with_name(dense.name + "-bf16-recurrent")
    if variant == "packed":
        seed, destination = dense, dense.with_name(dense.name + "-packed-experts")
    if variant == "geometry":
        seed, destination = dense.with_name(dense.name + "-bf16-recurrent"), dense.with_name(dense.name + "-wider-phases")
    if variant == "decode-attention":
        seed = seed_bundle
        destination = seed.with_name(seed.name + "-qsa-retuned")
    if variant == "fp4":
        seed = dense.with_name(dense.name + "-bf16-recurrent-packed-prefill")
        destination = seed.with_name(seed.name + "-fp4-kv-v2")
    if variant == "gdn-int8":
        seed = dense.with_name(dense.name + "-bf16-recurrent-packed-prefill")
        destination = seed.with_name(seed.name + "-gdn-int8-v8")
    combining = variant in ("combined", "combined-wide")
    if combining:
        parent_suffix = "-wider-phases" if variant == "combined-wide" else "-bf16-recurrent"
        seed = dense.with_name(dense.name + parent_suffix)
        destination = seed.with_name(seed.name + "-packed-prefill")
    if (destination / "program.json").is_file():
        read_program(destination)
        return destination
    parent = read_program(seed)
    for member in bundle_files(seed, parent):
        path = destination / member.relative_to(seed.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member, path)
    metadata = {
        "protocol": "operation-search", "seed_sha256": digest(seed / "program.json"),
        "variant": variant,
    }
    if variant == "geometry":
        metadata["geometry_schedule_seed_run"] = json.loads(geometry_seed_file.read_bytes())["run_id"]
        metadata["geometry_schedule_seed_sha256"] = digest(geometry_seed_file)
    packed = dense.with_name(dense.name + "-packed-experts")
    if combining:
        metadata["packed_seed_sha256"] = digest(packed / "program.json")
        packed_geometries = {
            (phase["rows"], phase["chunk"])
            for phase in read_program(packed)["phases"]
            if phase["phase"] == "prefill"
        }
        metadata["packed_prefill_shapes"] = sorted(packed_geometries)
    recorder = Recorder(
        history, metadata, source_root=root, kind="diagnostic",
        dependency_sources={"tensor": Path("/workspace/tensor")},
    )
    recorder.artifact(script, "probe.py")
    if variant == "geometry":
        recorder.artifact(geometry_seed_file, "geometry-seeds.json")
    evidence = recorder.directory / "phase-build"
    evidence.mkdir()
    previous = [
        path.parent for path in (history / "runs").glob("*/phase-build")
        if path != evidence
    ]
    def phase_builder(path):
        if not Path(path).is_file():
            return None
        tree = ast.parse(Path(path).read_text())
        return next((ast.dump(node) for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == "retune_phase"), None)

    current_builder = phase_builder(script)
    try:
        geometry_failures = []
        phases = list(parent["phases"]) if variant == "geometry" else []
        geometries = [(r["phase"], r["rows"], r["chunk"]) for r in parent["phases"]]
        if variant == "recurrent":
            geometries.append(("reset", 1, 1))
        if variant == "gdn-int8":
            geometries.append(("reset", 1, 1))
        if variant == "geometry":
            geometries = [("decode", 128, 1), ("prefill", 8, 2048)]
        if variant == "decode-attention":
            geometries = [shape for shape in geometries if shape[0] == "decode" and shape[1] >= 16]
            phases = [
                row for row in parent["phases"]
                if (row["phase"], row["rows"], row["chunk"]) not in geometries
            ]
        if combining:
            geometries = []
            phases = [
                combine_prefill(seed, packed, destination, parent, phase)
                if phase["phase"] == "prefill" and (phase["rows"], phase["chunk"]) in packed_geometries
                else phase for phase in parent["phases"]
            ]
        for phase, rows, chunk in geometries:
            if variant == "packed" and phase != "prefill":
                phases.append(next(r for r in parent["phases"] if (r["phase"], r["rows"], r["chunk"]) == (phase, rows, chunk)))
                continue
            phase_name = f"{phase}-b{rows}-t{chunk}"
            result = evidence / f"{phase_name}-record.json"
            for run in sorted(previous, reverse=True):
                saved = run / "phase-build" / result.name
                if not saved.is_file():
                    continue
                provenance = json.loads((run / "run.json").read_text())
                if (
                    any(provenance["metadata"].get(k) != v for k, v in metadata.items())
                    or provenance["source"]["tree_sha256"] != recorder.record["source"]["tree_sha256"]
                    or provenance["dependency_sources"].get("tensor", {}).get("tree_sha256")
                    != recorder.record["dependency_sources"]["tensor"]["tree_sha256"]
                    or phase_builder(run / "probe.py") != current_builder
                ):
                    continue
                try:
                    artifact_path(destination, json.loads(saved.read_text()))
                except ValueError:
                    continue
                for file in saved.parent.glob(phase_name + "-*.json"):
                    shutil.copyfile(file, evidence / file.name)
                print("RESUMED", phase_name, run.name, flush=True)
                break
            if not result.is_file():
                phase_timeout = (
                    1260 if phase == "prefill" else 960
                ) if variant == "geometry" else (720 if phase == "prefill" else 420)
                try:
                    subprocess.run(
                        [
                            sys.executable, "-u", script, "--retune-phase",
                            str(seed), str(destination), phase, str(rows), str(chunk),
                            str(evidence), variant,
                        ],
                        check=True, timeout=phase_timeout,
                        env=dict(os.environ, OPENBLAS_NUM_THREADS="6", AKAS_SKIP_AUTOTUNE="1"),
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    if variant != "geometry":
                        raise
                    geometry_failures.append({"phase": phase, "rows": rows, "chunk": chunk, "reason": str(error)})
                    volume.commit()
                    print("UNAVAILABLE GEOMETRY", phase_name, error, flush=True)
                    continue
            record = json.loads(result.read_text())
            if phase == "reset":
                parent["reset"] = record
            else:
                phases.append(record)
            volume.commit()
        if geometry_failures:
            metadata["unavailable_geometries"] = geometry_failures
            if len(phases) == len(parent["phases"]):
                raise ValueError("no wider phase qualified")
        model_options = dict(parent["model_options"])
        if variant == "recurrent":
            model_options["gdn_state_dtype"] = "bfloat16"
        if variant in ("packed", "combined"):
            model_options["packed_experts"] = True
        if variant == "fp4":
            model_options["kv_dtype"] = "nvfp4"
        if variant == "gdn-int8":
            model_options["gdn_state_dtype"] = "int8"
        candidate = {
            **parent, "phases": phases, "model_options": model_options,
            "policy": {**parent["policy"], "qwen4": {"fuse_hyper": True}},
        }
        validate_program(destination, candidate)
        publish(destination / "program.json", candidate)
        recorder.program(destination)
        from tarfile import open as tar_open
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "program.tar.gz"
            with tar_open(archive, "w:gz", compresslevel=3) as tar:
                bundle = destination.resolve()
                for member in [bundle / "program.json", *bundle_files(bundle, candidate)]:
                    tar.add(member, arcname=member.relative_to(bundle))
            recorder.artifact(archive, archive.name)
        metadata["program_sha256"] = digest(destination / "program.json")
    finally:
        recorder.update(
            {"metadata": metadata, "results": []}, final=True,
            status="passed" if "program_sha256" in metadata else "failed",
        )
        volume.commit()
        print("RETUNED BUILD", recorder.id, flush=True)
    return destination


def attention_artifacts(directory):
    from akas.artifacts.read import artifact_path, read_program

    return {
        (phase["rows"], row["kind"]): row["sha256"]
        for phase in read_program(directory)["phases"]
        if phase["phase"] == "decode"
        for row in json.loads(artifact_path(directory, phase).read_bytes())["kernels"].values()
        if row["kind"] in ("qsa_attention", "qsa_partial")
    }


def run_retuned(
    variant, repeats, quality, capture, canonical_reference_id, bos_oracle_id,
    tma_probe, lossless_probe, retune_qsa,
):
    os.chdir(root)
    checkpoint = Path("/data/qwen4-35b-a3b-fp8")
    if not (checkpoint / ".akas-checkpoint-sha256").is_file():
        raise ValueError("run CPU checkpoint preflight before allocating a GPU")
    bundle = retune_program(variant)
    if retune_qsa:
        tuned = retune_program("decode-attention", seed_bundle=bundle)
        if attention_artifacts(tuned) == attention_artifacts(bundle):
            print("QSA RETUNE retained all measured attention binaries", flush=True)
            return
        bundle = tuned
    if capture and variant == "gdn-int8":
        profile(bundle)
        profile(
            Path("/data/qwen4-program-hyper-retuned-bf16-recurrent-packed-prefill")
        )
        return
    if variant in ("scheduler", "gdn-int8") and quality:
        quality_check(
            "20261204220023735572-d6a2ac94",
            canonical_reference_id,
            bundle,
        )
        return
    if variant == "scheduler":
        benchmark(
            Path("/data/qwen4-program-hyper-retuned-bf16-recurrent-packed-prefill"),
            repeats=repeats,
        )
        benchmark(bundle, repeats=repeats, prefill_priority=True)
        return
    if variant in ("gdn-int8", "fp4"):
        barrier = variant == "gdn-int8"
        benchmark(
            Path("/data/qwen4-program-hyper-retuned-bf16-recurrent-packed-prefill"),
            repeats=repeats,
            prefill_priority=barrier,
        )
        benchmark(bundle, repeats=repeats, prefill_priority=barrier)
    else:
        benchmark(bundle, repeats=repeats)
    if quality:
        quality_check("20261204220023735572-d6a2ac94", canonical_reference_id, bundle)
    if capture:
        profile(bundle, prefill_only=variant == "packed")
    if bos_oracle_id:
        run_bos_trace(bos_oracle_id, str(bundle))
    if tma_probe:
        from qwen4_tma_trial import compare_prefill

        try:
            compare_prefill(bundle, history)
        finally:
            volume.commit()
    if lossless_probe:
        from qwen4_dense_prototype import compare_lossless

        try:
            compare_lossless(checkpoint, bundle, history)
        finally:
            volume.commit()


def run_bos_trace(oracle_id, bundle):
    from qwen4_reference import record_bos_trace

    os.chdir(root)
    try:
        record_bos_trace(
            "/data/qwen4-35b-a3b-fp8",
            history if bundle else "/data/qwen4-reference-history",
            bundle=bundle or None,
            oracle_id=oracle_id or None,
        )
    finally:
        volume.commit()


if __name__ == "__main__" and sys.argv[1:2] == ["--tune-phase"]:
    tune_phase(sys.argv[2], int(sys.argv[3]))
elif __name__ == "__main__" and sys.argv[1:2] == ["--fast-phase"]:
    fast_phase(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
elif __name__ == "__main__" and sys.argv[1:2] == ["--retune-phase"]:
    seed, destination, phase, rows, chunk, evidence, variant = sys.argv[2:]
    retune_phase(Path(seed), Path(destination), phase, int(rows), int(chunk),
                 Path(evidence), variant=variant)
else:
    import modal

    app = modal.App("qwen4-qualified-continuation")
    volume = modal.Volume.from_name("qwen4-blackwell")
    checkout = Path("/home/sagemaker-user/akas")
    packages = checkout / ".venv/lib/python3.12/site-packages"
    dist = "tensor_workspace-0.1.0.dist-info"
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12"
        )
        .apt_install("git", "g++", "curl", "libnuma1")
        .uv_pip_install(
            "numpy==2.5.3", "tilelang==0.1.14", "apache-tvm-ffi==0.1.12",
            "torch", "safetensors", "huggingface-hub", "aiohttp", "regex",
            "tokenizers", "pyyaml", "tqdm",
        )
        .env(
            {
                "PYTHONPATH": "/workspace/akas/src:/workspace/akas:/workspace/tensor:/workspace/transformers:/workspace",
                "TENSOR_NVRTC_HOME": "/workspace/nvrtc",
                "CUDA_HOME": "/usr/local/cuda",
                "OMP_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "1",
                "AKAS_SKIP_HTTP_BENCHMARK": "1",
                "QWEN4_FUSE_HYPER": "1" if fuse_hyper else "0",
            }
        )
        .add_local_dir(checkout / "src", str(root / "src"))
        .add_local_dir(checkout / "tools", str(root / "tools"))
        .add_local_dir(checkout / "benchmarks/models", str(root / "benchmarks/models"))
        .add_local_dir(
            "/tmp/opencode/qwen4-tensor-dependency/tensor", "/workspace/tensor/tensor"
        )
        .add_local_dir(packages / dist, "/workspace/tensor/" + dist)
        .add_local_dir(checkout / "build/nvrtc-12.9", "/workspace/nvrtc")
        .add_local_dir("/tmp/opencode/transformers/src/transformers", "/workspace/transformers/transformers")
        .add_local_file("/tmp/opencode/qwen4_reference.py", "/workspace/qwen4_reference.py")
        .add_local_file("/tmp/opencode/qwen4_dense_reference.py", "/workspace/qwen4_dense_reference.py")
        .add_local_file("/tmp/opencode/qwen4_dense_prototype.py", "/workspace/qwen4_dense_prototype.py")
        .add_local_file("/tmp/opencode/qwen4_tma_trial.py", "/workspace/qwen4_tma_trial.py")
        .add_local_file("/tmp/opencode/qwen4-geometry-seeds.json", str(geometry_seed_file))
        .add_local_file(__file__, script)
    )
    run = app.function(
        image=image,
        gpu="RTX-PRO-6000",
        volumes={"/data": volume},
        timeout=2600,
        cpu=8,
        memory=65536,
        scaledown_window=2,
        max_containers=1,
    )(run)
    tuned_run = app.function(
        image=image, gpu="RTX-PRO-6000", volumes={"/data": volume},
        timeout=3600, cpu=8, memory=65536, scaledown_window=2, max_containers=1,
    )(run_retuned)
    build_beta_probe = app.function(
        image=image, gpu="RTX-PRO-6000", volumes={"/data": volume},
        timeout=1800, cpu=8, memory=65536, scaledown_window=2, max_containers=1,
    )(build_beta_probe)
    beta_quality = app.function(
        image=image, gpu="RTX-PRO-6000", volumes={"/data": volume},
        timeout=600, cpu=8, memory=65536, scaledown_window=2, max_containers=1,
    )(run_beta_quality)
    expert_precision_probe = app.function(
        image=image, gpu="RTX-PRO-6000", volumes={"/data": volume},
        timeout=1800, cpu=8, memory=65536, scaledown_window=2, max_containers=1,
    )(run_expert_precision_probe)
    cpu_bos_trace = app.function(
        name="cpu_bos_trace", image=image, volumes={"/data": volume}, timeout=420,
        cpu=8, memory=24576, scaledown_window=2, max_containers=1,
    )(run_bos_trace)
    gpu_bos_trace = app.function(
        name="gpu_bos_trace", image=image, gpu="RTX-PRO-6000", volumes={"/data": volume}, timeout=360,
        cpu=8, memory=65536, scaledown_window=2, max_containers=1,
    )(run_bos_trace)

    @app.function(image=image, gpu="RTX-PRO-6000", volumes={"/data": volume},
                  timeout=360, cpu=8, memory=65536, scaledown_window=2,
                  max_containers=1)
    def bos_decode_probe(bundle):
        import numpy as np
        import tensor
        from akas.models.qwen4 import Qwen4MoE

        reference = np.load(
            "/data/qwen4-reference-history/runs/"
            "20261204220023735572-d6a2ac94/logits.npz"
        )["bos"][0]
        with tensor.Device() as device, Qwen4MoE(
            "/data/qwen4-35b-a3b-fp8",
            bundle,
            device,
            checkpoint_options={"tokenizer": False},
        ) as model:
            slot = model.capacity - 1
            model.admit_at(slot)
            try:
                tokens = model.decode([slot], [248044])
                actual = model.last_frame.feature("logits").to_numpy()[0].copy()
            finally:
                model.release(slot)
        difference = actual.astype("float64") - reference
        print(
            "BOS DECODE",
            {
                "tokens": tokens,
                "actual": int(actual.argmax()),
                "expected": int(reference.argmax()),
                "rms": float(np.sqrt(np.mean(difference**2))),
                "logit_2": float(actual[2]),
                "logit_3710": float(actual[3710]),
            },
            flush=True,
        )

    @app.function(image=image, volumes={"/data": volume}, timeout=120, cpu=2,
                  memory=4096, scaledown_window=2, max_containers=1)
    def debug_registration_fn():
        import inspect
        import akas.ops.gdn.definition as definition
        from akas.kernels.registry import implementations

        print(
            "GDN DEF",
            [item for item in definition.IMPLEMENTATIONS if item.kind == "gdn_prepare"],
            flush=True,
        )
        print(
            "ALL",
            [item for item in implementations() if item.kind == "gdn_prepare"],
            flush=True,
        )
        print("SOURCE", inspect.getsource(definition)[:500], flush=True)

    @app.function(image=image, volumes={"/data": volume}, timeout=360, cpu=3,
                  memory=4096, scaledown_window=2, max_containers=1)
    def checkpoint_preflight():
        from akas.artifacts.read import artifact_path, artifacts, read_program
        from akas.benchmarking.provenance import digest
        from akas.checkpoints.identity import checkpoint_digest
        from akas.models.qwen4.weights import Qwen4Checkpoint

        checkpoint = Path("/data/qwen4-35b-a3b-fp8")
        Qwen4Checkpoint(checkpoint, tokenizer=False)
        identity = checkpoint_digest(checkpoint)
        if identity != "5d0db3ee24ad14f4e4fd232091116adaeb6350673ad2aae4f3445eaf1667ce4a":
            raise ValueError(f"checkpoint differs from the frozen baselines: {identity}")
        bundle = Path("/data/qwen4-program-chunked-fused-v2-bf16-kv")
        program = read_program(bundle)
        if digest(bundle / "program.json") != "454756f02e9ac3a6bad26dd8e51e7de5e056b98a960ce4ac8786c0fa93dd9680":
            raise ValueError("seed program differs from the retained measurement")
        for row in [*program["phases"], program["reset"]]:
            phase = json.loads(artifact_path(bundle, row).read_text())
            for entry in artifacts(phase["kernels"]):
                artifact_path(bundle, entry)
        volume.commit()
        print("VERIFIED CHECKPOINT", identity, "and incumbent bundle", flush=True)

    @app.function(image=image, volumes={"/data": volume}, timeout=180, cpu=4,
                  memory=12288, scaledown_window=2, max_containers=1)
    def prepare_combined(variant):
        os.chdir(root)
        retune_program(variant)

    @app.function(image=image, volumes={"/data": volume}, timeout=480, cpu=8, memory=24576)
    def cpu_reference(reference_id, block_trials, hyper_trials):
        from qwen4_reference import record_eager, record_hyper_rounding

        os.chdir(root)
        try:
            if hyper_trials:
                record_hyper_rounding(
                    "/data/qwen4-35b-a3b-fp8", "/data/qwen4-reference-history", reference_id,
                )
            elif reference_id:
                from qwen4_dense_reference import record
                record(
                    "/data/qwen4-35b-a3b-fp8", "/data/qwen4-reference-history", reference_id,
                    block_trials=block_trials,
                )
            else:
                record_eager(
                    "/data/qwen4-35b-a3b-fp8", "/data/qwen4-reference-history", "cpu",
                )
        finally:
            volume.commit()

    @app.function(image=image, volumes={"/data": volume}, timeout=1500, cpu=12,
                  memory=28672, scaledown_window=2, max_containers=1)
    def cpu_canonical_reference():
        import torch
        from qwen4_reference import record_eager

        os.chdir(root)
        torch.set_num_threads(10)
        try:
            record_eager(
                "/data/qwen4-35b-a3b-fp8", "/data/qwen4-reference-history", "cpu",
                canonical_prefill=True,
            )
        finally:
            volume.commit()

    @app.local_entrypoint()
    def oracle(
        reference_id: str = "", canonical_prefill: bool = False,
        block_trials: bool = False, hyper_trials: bool = False,
    ):
        if canonical_prefill:
            cpu_canonical_reference.remote()
        else:
            cpu_reference.remote(reference_id, block_trials, hyper_trials)

    @app.local_entrypoint()
    def prepare():
        checkpoint_preflight.remote()

    @app.local_entrypoint()
    def bos_trace(oracle_id: str = "", bundle: str = ""):
        if bool(oracle_id) != bool(bundle):
            raise ValueError("supply both oracle ID and measured bundle for GPU replay")
        trace = gpu_bos_trace if bundle else cpu_bos_trace
        trace.remote(oracle_id, bundle)

    @app.local_entrypoint()
    def bos_decode(bundle: str):
        bos_decode_probe.remote(bundle)

    @app.local_entrypoint()
    def beta_probe():
        bundle = build_beta_probe.remote()
        beta_quality.remote(bundle)

    @app.local_entrypoint()
    def expert_precision():
        expert_precision_probe.remote()

    @app.local_entrypoint()
    def debug_reg():
        debug_registration_fn.remote()

    @app.local_entrypoint()
    def retune(
        variant: str = "dense", repeats: int = 2,
        quality: bool = False, capture: bool = False, canonical_reference_id: str = "",
        bos_oracle_id: str = "", tma_probe: bool = False, lossless_probe: bool = False,
        retune_qsa: bool = False,
    ):
        if variant not in ("dense", "recurrent", "packed", "geometry", "combined", "combined-wide", "fp4", "gdn-int8", "scheduler"):
            raise ValueError("choose dense, recurrent, packed, geometry, combined, combined-wide, fp4, gdn-int8 or scheduler")
        if variant in ("combined", "combined-wide"):
            prepare_combined.remote(variant)
        tuned_run.remote(
            variant, repeats, quality, capture, canonical_reference_id, bos_oracle_id,
            tma_probe, lossless_probe, retune_qsa,
        )

    @app.local_entrypoint()
    def main(
        conservative: bool = False, profile_only: bool = False, fast_build: bool = False,
        repeats: int = 1, quality: bool = False, benchmark_only: bool = False, reference_id: str = "",
        canonical_reference_id: str = "",
    ):
        run.remote(
            conservative, profile_only, fast_build, repeats, quality, benchmark_only,
            reference_id, canonical_reference_id,
        )
