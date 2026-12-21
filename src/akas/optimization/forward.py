"""Deadline-bound optimization of a fixed-shape Forward model.

The shared supervisor owns process isolation and locking. The shared compiler
owns beam search and independent operation validation. Publication requires
full-model reference parity and deterministic repetitions for every image case.
"""

from pathlib import Path
import json
import math
import time

from akas.benchmarking.provenance import digest, source_identity, write, utc
from akas.optimization.context import dependency_sources, identity, source_root, symbol


def reference_sources(source):
    root = Path(source).resolve(strict=True)
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*.py"))
        if p.is_file()
    }


def optimize_forward(context, out, *, budget, history, lock, execute):
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("optimization budget must be positive")
    if context.backend not in ("auto", "webgpu", "hip"):
        raise ValueError("this vision profile currently requires WebGPU or HIP")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = dict(
        context=context.metadata(),
        checkpoint_sha256=digest(context.checkpoint),
        source=source_identity(source_root())["tree_sha256"],
        reference_sources=reference_sources(context.reference_source),
    )
    fingerprint = identity(frozen)
    state_path = out / "forward-optimization.json"
    deadline = time.monotonic() + budget
    with (
        lock(out / ".lock"),
        lock(
            source_root()
            / "build"
            / "optimization-locks"
            / f"device-{context.device}.lock"
        ),
    ):
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state["identity"] != fingerprint:
                raise ValueError(
                    "forward optimization inputs changed; use a new output directory"
                )
            if state.get("status") == "complete":
                if digest(state["deployment"]) != state["deployment_sha256"]:
                    raise ValueError("published forward bundle index changed")
                return state
        else:
            state = dict(
                schema="akas.forward-optimization.v1",
                identity=fingerprint,
                created_at=utc(),
                frozen=frozen,
            )
        root = out / "candidate"
        caches = [
            str(p)
            for p in sorted(out.parent.glob("*/candidate/program"))
            if p != root / "program"
        ]
        references = []
        for previous in context.cache_sources:
            prior = Path(previous).resolve(strict=True)
            caches.extend(str(p) for p in sorted(prior.glob("*/candidate/program")))
            if (prior / out.name / "candidate/reference.json").is_file():
                references.append(str(prior / out.name / "candidate"))
        state["status"] = "running"
        write(state_path, state)
        job = dict(
            action="forward",
            context=context.metadata(),
            checkpoint_sha256=frozen["checkpoint_sha256"],
            reference_sources=frozen["reference_sources"],
            history=str(Path(history).resolve()),
            cache_sources=caches,
            reference_cache_sources=references,
        )
        result = execute(job, root, deadline=deadline, seconds=budget)
        state.update(
            status="complete" if result["status"] == "passed" else result["status"],
            winner=result,
            updated_at=utc(),
        )
        if result["status"] == "passed":
            path = Path(result["deployment"])
            if digest(path) != result["deployment_sha256"]:
                raise ValueError("forward publication evidence changed")
            state.update(
                deployment=str(path), deployment_sha256=result["deployment_sha256"]
            )
        write(state_path, state)
        return state


def _reference(job, root, recorder, workload):
    import numpy as np
    from akas.benchmarking import vision

    context = job["context"]
    source = Path(context["reference_source"])
    if reference_sources(source) != job["reference_sources"]:
        raise ValueError("upstream reference source changed")
    for name in job["reference_sources"]:
        recorder.artifact(source / name, "reference-source/" + name)
    path = root / "reference.npz"
    lock_path = root / "reference.json"
    frozen = dict(
        checkpoint_sha256=job["checkpoint_sha256"],
        sources=job["reference_sources"],
        workload=workload,
        factory=context["reference_factory"],
    )
    if not lock_path.exists():
        from akas.compilation.cache import copy_immutable

        for previous in job.get("reference_cache_sources", ()):
            previous = Path(previous)
            locked = json.loads((previous / "reference.json").read_text())
            if locked["inputs"] == frozen and locked["sha256"] == digest(
                previous / "reference.npz"
            ):
                copy_immutable(previous / "reference.npz", path)
                copy_immutable(previous / "reference.json", lock_path)
                break
    if lock_path.exists():
        locked = json.loads(lock_path.read_text())
        if locked["inputs"] != frozen or locked["sha256"] != digest(path):
            raise ValueError("frozen forward reference changed")
    else:
        reference = symbol(context["reference_factory"])
        with reference(context["checkpoint"], context["reference_source"]) as predict:
            expected = vision.golden(predict, workload)
        np.savez_compressed(path, **expected)
        locked = dict(inputs=frozen, sha256=digest(path))
        write(lock_path, locked)
    recorder.artifact(path, "reference.npz")
    recorder.artifact(lock_path, "reference.json")
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def forward_candidate(job, output):
    import traceback
    from akas.benchmarking import vision
    from akas.benchmarking.history import Recorder
    from akas.compilation import compile_checkpoint
    from akas.compilation.cache import seed
    from akas.compilation.tuning import SearchSettings
    from akas.tensor.device import provider_device

    root = Path(output).parent
    context = job["context"]
    provider = (
        "webgpu" if context.get("backend", "webgpu") == "auto" else context["backend"]
    )
    checkpoint = context["checkpoint"]
    workload = vision.validate(context["workload"])
    definition = symbol(context["definition"])
    model = definition.checkpoint_type(checkpoint)
    if digest(checkpoint) != job["checkpoint_sha256"]:
        raise ValueError("checkpoint changed before forward qualification")
    program = root / "program"
    program.mkdir(exist_ok=True)
    settings = SearchSettings(
        budget=context.get("operation_search_budget", 2),
        samples=1,
        repeats=3,
        cover_implementations=True,
    )
    meta = dict(
        protocol=workload["protocol"],
        vision_workload=dict(id=workload["id"], definition=workload),
        runtime="akas",
        provider=provider,
        mode="vision",
        model=model.config.model_id,
        purpose="forward-optimization",
        weight_format="f32",
        checkpoint_sha256=job["checkpoint_sha256"],
        definition=context["definition"],
        reference_sources=job["reference_sources"],
        forward_options=context.get("forward_options", {}),
        operation_search=dict(
            budget=settings.budget, samples=settings.samples, repeats=settings.repeats
        ),
    )
    recorder = Recorder(
        job["history"],
        meta,
        source_root=source_root(),
        dependency_sources=dependency_sources(),
        change="Fixed-forward beam search and full-model evaluation",
    )
    write(root / "history.json", dict(directory=str(recorder.directory)))
    rows = []
    result = dict(status="failed")
    try:
        print("Preparing frozen upstream reference", flush=True)
        write(root / "progress.json", dict(phase="reference", updated_at=utc()))
        expected = _reference(job, root, recorder, workload)
        # Never move resumable beam frontiers. Completed operation evidence is
        # content addressed and checked against the exact current context.
        seed(
            program,
            job.get("cache_sources", ()),
            include_search_cache=False,
            qualified_operations=True,
        )
        print("Compiling and qualifying exact model geometry", flush=True)
        write(root / "progress.json", dict(phase="compile", updated_at=utc()))
        with provider_device(provider, context["device"]) as device:
            meta["device"] = dict(device.info)
            index_name = definition.forward_index[0]
            index = program / index_name
            if not index.is_file():
                compile_checkpoint(
                    definition,
                    checkpoint,
                    program,
                    profile="vision",
                    device=device,
                    provider=provider,
                    search_settings=settings,
                    **context.get("forward_options", {}),
                )
            # Load checked artifacts and compare exact binary outputs on every case.
            write(
                root / "progress.json",
                dict(phase="full-model-evaluation", updated_at=utc()),
            )
            with definition(model, program, device) as engine:
                rows = vision.evaluate(engine.predict, workload, expected)
            recorder.artifact(index, "program/" + index_name)
            manifest = json.loads(index.read_text())
            meta["compute_precision"] = manifest.get("precision")
            for phases in manifest["phases"].values():
                for entry in phases.values():
                    phase = program / entry["path"]
                    recorder.artifact(phase, "program/" + entry["path"])
            meta["program_sha256"] = digest(index)
            if rows and all(row["status"] == "ok" for row in rows):
                result.update(
                    status="passed",
                    deployment=str(index),
                    deployment_sha256=digest(index),
                )
            else:
                result["error"] = "full-model reference parity or repeat check failed"
        if (
            digest(checkpoint) != job["checkpoint_sha256"]
            or reference_sources(context["reference_source"])
            != job["reference_sources"]
        ):
            raise ValueError(
                "checkpoint or reference source changed during optimization"
            )
    except BaseException as exc:
        result.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        print(result["traceback"], flush=True)
    finally:
        meta["qualified"] = result["status"] == "passed"
        if result.get("error"):
            meta["error"] = result["error"]
        report = dict(schema="akas.benchmark.v1", metadata=meta, results=rows)
        write(root / "report.json", report)
        record = recorder.update(
            report, final=True, status="passed" if meta["qualified"] else "failed"
        )
        if record["status"] != "passed":
            result["status"] = record["status"]
            result.pop("deployment", None)
            result.pop("deployment_sha256", None)
        result.update(
            history_record=str(recorder.directory / "run.json"),
            report=str(root / "report.json"),
            report_sha256=digest(root / "report.json"),
            run_id=recorder.id,
        )
    return result
