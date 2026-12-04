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
history = Path("/data/qwen4-history")
work = Path("/tmp/qwen4-continuation")
script = "/workspace/qwen4_optimize_continuation.py"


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


def profile(bundle, *, high_concurrency=True):
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    recorder = Recorder(
        history,
        {"protocol": "cuda-captured-profile", "program": str(bundle), "program_sha256": digest(bundle / "program.json")},
        source_root=root,
        kind="diagnostic",
        dependency_sources={"tensor": Path("/workspace/tensor")},
    )
    recorder.artifact(script, "probe.py")
    cases = recorder.directory / "cases.json"
    cases.write_text(json.dumps([
        {"batch": rows, "chunk": 2048, "position": 0} for rows in (1, 4)
    ] + [
        {"batch": rows, "chunk": 1, "position": 2175}
        for rows in ((1, 4, 16, 64, 256) if high_concurrency else (1, 4, 16))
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
            {"metadata": {"protocol": "cuda-captured-profile"}, "results": []},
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
    path_prefix = f"fast/{mode}"
    previous = json.loads((prefill_only / "program.json").read_text())
    old_record = next(r for r in previous["phases"]
                      if (r["phase"], r["rows"], r["chunk"]) == (phase, rows, chunk))
    old = json.loads((prefill_only / old_record["path"]).read_text())
    target, provider = old["target"], old["provider"]
    checkpoint = Qwen4Checkpoint("/data/qwen4-35b-a3b-fp8", tokenizer=False)
    graph = compose(
        checkpoint, rows=rows, chunk=chunk, max_requests=previous["max_requests"],
        max_context=previous["max_context"], fused_experts=True,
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
        tune_existing = kernel.kind == "ple_gate" or (
            kernel.kind == "bf16_linear"
            and ((phase == "prefill" and p["r"] >= 2048 and p["o"] >= 256)
                 or (phase == "decode" and p["o"] in (1, 32, 288)))
        )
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
                settings=SearchSettings(budget=1, samples=2, repeats=2, cache_working_set_bytes=128 << 20),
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
    for name in ("programs", "continuation"):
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
            and 'fast = Path("/data/qwen4-program-chunked-fused-v2")'
            in (path.parent / "probe.py").read_text()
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
        publish(fast / "program.json", {
            **original, "phases": records, "model_options": {"fused_experts": True},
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


def run(conservative, profile_only, fast_build, repeats, quality, benchmark_only, reference_id):
    os.chdir(root)
    if fast_build:
        rebuild_fast()
        try:
            benchmark(fast, repeats=repeats)
        finally:
            if quality:
                quality_check(reference_id)
            if profile_only:
                profile(fast)
        return
    if benchmark_only:
        benchmark(fast, repeats=repeats)
        return
    if quality:
        quality_check(reference_id)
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


def quality_check(reference_id):
    try:
        from qwen4_reference import compare

        compare("/data/qwen4-35b-a3b-fp8", fast, history, reference_id or None)
    finally:
        volume.commit()


def benchmark(bundle, *, repeats=1):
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
        )
    finally:
        volume.commit()


if __name__ == "__main__" and sys.argv[1:2] == ["--tune-phase"]:
    tune_phase(sys.argv[2], int(sys.argv[3]))
elif __name__ == "__main__" and sys.argv[1:2] == ["--fast-phase"]:
    fast_phase(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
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

    @app.function(image=image, volumes={"/data": volume}, timeout=480, cpu=8, memory=24576)
    def cpu_reference():
        from qwen4_reference import record_eager

        os.chdir(root)
        try:
            record_eager("/data/qwen4-35b-a3b-fp8", "/data/qwen4-reference-history", "cpu")
        finally:
            volume.commit()

    @app.local_entrypoint()
    def oracle():
        cpu_reference.remote()

    @app.local_entrypoint()
    def main(
        conservative: bool = False, profile_only: bool = False, fast_build: bool = False,
        repeats: int = 1, quality: bool = False, benchmark_only: bool = False, reference_id: str = "",
    ):
        run.remote(conservative, profile_only, fast_build, repeats, quality, benchmark_only, reference_id)
