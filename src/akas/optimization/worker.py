"""One disposable GPU process per probe or compilation/serving candidate."""

import argparse
import asyncio
from functools import partial
import json
import os
from pathlib import Path
import traceback

from akas.benchmarking.history import Recorder
from akas.benchmarking.provenance import digest, write, utc
from akas.optimization.context import dependency_sources, symbol


def status(path, phase, **details):
    write(
        Path(path).parent / "progress.json",
        dict(phase=phase, updated_at=utc(), **details),
    )


def candidate(job, output):
    import numpy as np
    import tensor
    from akas.compilation import compile_checkpoint
    from akas.compilation.tuning import SearchSettings
    from akas.optimization.deployment import describe, service
    from akas.optimization.evaluation import evaluate, http_benchmark
    from akas.memory.estimates import program_memory
    from akas.optimization.planning import geometries as plan_geometries

    context, recipe = job["context"], job["recipe"]
    root = Path(output).parent
    program = root / "program"
    program.mkdir(exist_ok=True)
    # Bundles own their paths. Link immutable files rather than symlinking
    # outside the loader's integrity boundary. Atomic cache writes and artifact
    # replacement leave the preceding attempt intact.
    from akas.compilation.cache import copy_immutable, seed
    import shutil

    seed(program, job.get("cache_sources", ()))
    model = symbol(context["definition"])
    data = context["workload"]
    capacity = max(data["batches"])
    chunk = recipe["chunk"]
    limit = max(data["prefix_tokens"]) + data["output_tokens"] + (recipe["window"] or 0)
    windows = () if recipe["window"] is None else (recipe["window"],)
    geometries = plan_geometries(data, recipe)
    skip_autotune = os.environ.get("AKAS_SKIP_AUTOTUNE") == "1"
    metadata = dict(
        runtime="akas",
        purpose="optimization",
        protocol="native-token-step-v2",
        model=context["definition"],
        definition=context["definition"],
        provider=recipe["provider"],
        target=recipe["target"],
        mode="mtp" if windows else "ar",
        kv_dtype=recipe["model_options"].get("kv_dtype"),
        graphs=recipe["graphs"],
        checkpoint=context["checkpoint"],
        checkpoint_sha256=job["checkpoint_sha256"],
        campaign_identity=job["identity"],
        recipe=recipe,
        device=job["device"],
        qualification="independent operation references; model outputs preserved against campaign baseline",
        warmup=int(
            os.environ.get("AKAS_BENCHMARK_WARMUP", "0" if skip_autotune else "1")
        ),
        repeats=int(
            os.environ.get("AKAS_BENCHMARK_REPEATS", "1" if skip_autotune else "3")
        ),
        seed=17,
    )
    recorder = Recorder(
        job["history"],
        metadata,
        parent=job.get("parent_run"),
        dependency_sources=dependency_sources(),
        kind="configuration",
        change="Automatic compilation and serving optimization",
    )
    metadata["run_id"] = recorder.id
    write(
        root / "history.json", dict(directory=str(recorder.directory), id=recorder.id)
    )
    report = dict(
        schema="akas.benchmark.v1",
        metadata=metadata,
        results=[
            dict(
                case=dict(
                    batch=b,
                    prompt=p,
                    generated=data["output_tokens"],
                    depth=0,
                    mixed=False,
                ),
                status="pending",
            )
            for b in data["batches"]
            for p in data["prefix_tokens"]
        ],
    )
    recorder.update(report)
    result = dict(status="failed", run_id=recorder.id)
    try:
        status(output, "memory-planning", recipe=recipe["id"])
        loaded = model.checkpoint_type(context["checkpoint"])
        gguf = getattr(loaded, "gguf", None)
        if gguf is not None:
            preset = gguf.metadata.get("general.file_type")
            metadata.update(
                weight_format={0: "f32", 1: "f16", 2: "q4_0", 15: "q4_k_m"}.get(
                    preset, "gguf"
                ),
                gguf_file_type=preset,
                weight_encodings=sorted(
                    {info.encoding for info in gguf.tensors.values()}
                ),
            )
        elif getattr(loaded, "weight_format", None) is not None:
            metadata["weight_format"] = loaded.weight_format
        else:
            config_path = Path(context["checkpoint"]) / "config.json"
            config = (
                json.loads(config_path.read_text()) if config_path.is_file() else {}
            )
            config = config.get("text_config", config)
            precision = config.get("dtype", config.get("torch_dtype"))
            metadata["weight_format"] = {"bfloat16": "bf16", "float16": "f16"}.get(
                precision, "safetensors"
            )
        graphs, original_graphs = [], []
        for b, t, *phase in geometries:
            composed = model.compose(
                loaded,
                rows=b,
                chunk=t,
                max_requests=capacity,
                max_context=limit,
                provider=recipe["provider"],
                phase=phase[0] if phase else None,
                **recipe["model_options"],
            )
            from akas.compilation.policy import lower

            phase_name = phase[0] if phase else "decode" if t == 1 else "prefill"
            if recipe["policy"].get("linear", {}).get("parallel_projections"):
                # The grouped operation needs the historical schedules of its
                # component projections, which disappear during policy lowering.
                from akas.graph import Graph

                original_graphs.append(
                    (phase_name, Graph.from_metadata(composed.graph.metadata()))
                )
            graph, _ = lower(
                composed.graph,
                composed.commit,
                policy=recipe["policy"],
                provider=recipe["provider"],
                target=recipe["target"],
            )
            graphs.append((phase_name, graph))
        bounds, resident = program_memory(graph for _, graph in graphs)
        needed = max(bound["largest_buffer_bytes"] for bound in bounds)
        memory = context.get("memory_bytes")
        # Raw graph sizes are upper estimates; actual allocations are measured below.
        metadata["shape_timeout_seconds"] = float(
            os.environ.get("AKAS_SHAPE_TIMEOUT", "0")
        )
        metadata["memory_estimate"] = bounds
        metadata["memory_bound"] = resident
        available = (
            memory
            if memory is not None
            else job["device"].get("free_bytes", float("inf")) * 0.9
        )
        if metadata["memory_bound"]["persistent_bytes"] > available:
            raise MemoryError(
                "requested cache/request capacity cannot fit the available memory"
            )
        if memory is not None and needed > memory:
            raise MemoryError(
                "a required single buffer exceeds the requested GPU memory ceiling"
            )
        max_buffer_size = (
            needed if recipe["provider"] == "webgpu" and needed > 134217728 else None
        )
        status(output, "compiling", recipe=recipe["id"])
        from akas.optimization.incumbents import seed

        schedules, origins = seed(
            job["history"],
            graphs + original_graphs,
            provider=recipe["provider"],
            target=recipe["target"],
            checkpoint_sha256=job["checkpoint_sha256"],
            hardware=job["device"]["name"],
        )
        metadata["incumbents"] = origins
        from akas.optimization.context import identity as param_identity

        from akas.parallel import kernel_requirements

        required_ops = {
            (kind, param_identity(params))
            for _, g in graphs
            for kind, params in kernel_requirements(g).values()
        }
        seeded_ops = (
            set()
            if schedules is None
            else {
                (e["operation"], param_identity(e["parameters"]))
                for e in schedules.data.get("entries", ())
            }
        )
        fully_seeded = bool(required_ops) and required_ops <= seeded_ops
        need_gpu_search = not skip_autotune and (
            recipe["trials"] > 1 or not fully_seeded or bool(original_graphs)
        )
        precompiled = os.environ.get("AKAS_PRECOMPILED_PROGRAM")
        if (
            precompiled
            and Path(precompiled, "program.json").is_file()
            and not need_gpu_search
        ):
            shutil.copytree(
                precompiled, program, copy_function=copy_immutable, dirs_exist_ok=True
            )
        elif not need_gpu_search and not (program / "program.json").is_file():
            compile_checkpoint(
                model,
                context["checkpoint"],
                program,
                geometries=geometries,
                max_requests=capacity,
                max_context=limit,
                provider=recipe["provider"],
                target=recipe["target"],
                model_options=recipe["model_options"],
                policy=recipe["policy"],
                round_windows=windows,
                deferred=recipe["deferred"],
                search=False,
                schedules=schedules,
                device=None,
            )
        with tensor.Device(
            context["device"],
            provider=recipe["provider"],
            max_buffer_size=max_buffer_size,
        ) as device:
            if need_gpu_search or not (program / "program.json").is_file():
                compile_checkpoint(
                    model,
                    context["checkpoint"],
                    program,
                    geometries=geometries,
                    max_requests=capacity,
                    max_context=limit,
                    provider=recipe["provider"],
                    target=recipe["target"],
                    model_options=recipe["model_options"],
                    policy=recipe["policy"],
                    round_windows=windows,
                    deferred=recipe["deferred"],
                    search=need_gpu_search,
                    search_settings=(
                        SearchSettings(
                            budget=1,
                            width=1,
                            warmup=0,
                            samples=1,
                            repeats=1,
                            cover_implementations=True,
                        )
                        if recipe["trials"] <= 1
                        else SearchSettings(
                            budget=recipe["trials"], cover_implementations=True
                        )
                    ),
                    schedules=schedules,
                    device=device,
                )
            status(output, "validating-and-measuring", recipe=recipe["id"])
            previous = (
                None
                if not job.get("reference")
                else json.loads(Path(job["reference"]).read_text())
            )
            evidence = (
                None
                if not job.get("evidence")
                else np.load(job["evidence"], allow_pickle=False)
            )
            try:
                with model(
                    context["checkpoint"], program, device, graphs=recipe["graphs"]
                ) as executor:
                    executor.prefill_group_size = recipe["prefill_requests"]
                    report["results"], features, statistics = evaluate(
                        executor, recipe, data, reference=previous, evidence=evidence
                    )
                metadata.update(statistics)
            finally:
                if evidence is not None:
                    evidence.close()
            metadata["device"] = dict(device.info)
        np.savez_compressed(root / "diagnostics.npz", **features)
        metadata["diagnostics_sha256"] = digest(root / "diagnostics.npz")
        resident = max(row["allocated_bytes"] for row in report["results"])
        if memory is not None and resident > memory:
            raise MemoryError(
                "measured resident allocations exceed the requested GPU memory ceiling"
            )
        descriptor = describe(
            context,
            recipe,
            program,
            checkpoint_sha256=job["checkpoint_sha256"],
            campaign_identity=job["identity"],
            run_id=recorder.id,
            max_buffer_size=max_buffer_size,
            hardware=job["device"],
        )
        write(root / "candidate.json", descriptor)
        if os.environ.get("AKAS_HTTP_BENCHMARK") == "1" or (
            not skip_autotune and os.environ.get("AKAS_SKIP_HTTP_BENCHMARK") != "1"
        ):
            status(output, "http-validation", recipe=recipe["id"])
            metadata["http"] = asyncio.run(
                http_benchmark(
                    partial(service, root / "candidate.json", candidate=True),
                    report["results"],
                    vocab=loaded.config.vocab,
                )
            )
        from akas.benchmarking.cache import peak_rss_bytes

        report["metadata"]["cpu_peak_rss_bytes"] = peak_rss_bytes()
        descriptor["status"] = "qualified"
        write(root / "candidate.json", descriptor)
        result.update(
            status="passed",
            report=str(root / "report.json"),
            evidence=str(root / "diagnostics.npz"),
            deployment=str(root / "candidate.json"),
        )
    except BaseException as error:
        if hasattr(error, "results"):
            report["results"] = error.results
        if getattr(error, "diagnostics", None):
            np.savez_compressed(root / "diagnostics.npz", **error.diagnostics)
            metadata["diagnostics_sha256"] = digest(root / "diagnostics.npz")
        result.update(
            status="oom"
            if isinstance(error, MemoryError) or "out of memory" in str(error).lower()
            else "failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        report["metadata"]["error"] = result["error"]
        for row in report["results"]:
            row.update(
                status="timeout" if row.get("status") == "timeout" else "error",
                error=result["error"],
            )
        print(result["traceback"], flush=True)
    finally:
        if (root / "diagnostics.npz").exists():
            recorder.artifact(root / "diagnostics.npz", "diagnostics.npz")
        if (root / "telemetry.json").exists():
            metadata["memory"] = json.loads((root / "telemetry.json").read_text())
            write(root / "memory.json", metadata["memory"])
            recorder.artifact(root / "memory.json", "memory.json")
        write(root / "report.json", report)
        recorder.artifact(root / "job.json", "job.json")
        if (root / "worker.log").exists():
            recorder.artifact(root / "worker.log", "worker.log")
        if (program / "program.json").exists():
            try:
                recorder.program(program)
            except (OSError, ValueError, KeyError) as error:
                result.update(status="failed", error="program evidence: " + str(error))
        record = recorder.update(
            report,
            final=True,
            status="passed" if result["status"] == "passed" else "failed",
        )
        if record["status"] == "invalidated" or (
            record["status"] != "passed" and result["status"] == "passed"
        ):
            result["status"] = record["status"]
        result["history_record"] = str(recorder.directory / "run.json")
    if result["status"] == "passed":
        for name in ("report", "evidence", "deployment"):
            result[name + "_sha256"] = digest(result[name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    if os.name == "posix" and Path("/proc").exists():
        import ctypes
        import signal

        # A terminated supervisor must not leave its GPU worker running.
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)
        if os.getppid() != job.get("supervisor_pid", os.getppid()):
            raise SystemExit("supervisor exited before worker initialization")
    output = args.job.parent / "result.json"
    try:
        if job["action"] == "probe":
            from akas.optimization.planning import probe

            result = probe(job["context"], job["provider"])
        elif job["action"] == "forward":
            from akas.optimization.forward import forward_candidate

            result = forward_candidate(job, output)
        else:
            result = candidate(job, output)
    except BaseException as error:
        result = dict(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        print(result["traceback"], flush=True)
    write(output, result)


if __name__ == "__main__":
    main()
