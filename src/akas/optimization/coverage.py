"""Performance exploration and historical comparator gates."""

import json
from pathlib import Path
import statistics

from akas.compilation.tuning import coverage_gaps


def check_phase(tuning, label):
    """Reject search-disabled or incompletely explored phase evidence."""
    if tuning.get("inherited_from"):
        return []
    if tuning.get("status") == "explicitly disabled":
        return [f"{label}: kernel search was explicitly disabled"]
    if not tuning.get("profile"):
        return [f"{label}: no qualified schedule profile"]
    gaps = coverage_gaps(tuning)
    coverage = tuning.get("coverage")
    if coverage is not None:
        gaps = coverage.get("missing", {}) if not coverage.get("complete") else {}
    elif not any(
        "eligible_implementations" in operation
        for operation in tuning.get("operations", ())
    ):
        return [f"{label}: kernel coverage evidence is missing"]
    return [f"{label}: unmeasured kernel implementations: {gaps}"] if gaps else []


def check_program(bundle):
    """Return every phase that lacks complete kernel exploration evidence."""
    from akas.artifacts.read import read_program

    bundle = Path(bundle)
    program = read_program(bundle)
    records = list(program["phases"])
    for row in program["phases"]:
        if row.get("commit"):
            records.append(row["commit"])
    if program.get("reset"):
        records.append(program["reset"])
    for row in program.get("rounds", ()):
        records.append(row)
    failures = []
    for row in records:
        manifest = json.loads((bundle / row["path"]).read_text(encoding="utf-8"))
        failures.extend(
            check_phase(
                manifest.get("tuning", {}),
                label=f"{row.get('phase', 'commit')} B{row.get('rows', '?')} T{row.get('chunk', '?')}",
            )
        )
    return failures


def _median(samples, key):
    values = [
        sample[key] for sample in samples if isinstance(sample.get(key), (int, float))
    ]
    return statistics.median(values) if values else None


def validate_qualification(metadata, evidence, shapes, bundle):
    """Bind separate operation and numerical evidence to the measured program."""
    from collections import Counter
    from akas.artifacts.read import read_program
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.workload import prompt_digest, synthetic_prompts
    from akas.graph import Graph

    qualified = evidence["metadata"]
    if (
        evidence.get("status") != "passed"
        or not evidence.get("completed_at")
        or qualified.get("purpose") != "model-qualification"
        or evidence.get("source", {}).get("changed_during_run") is not False
        or any(
            source.get("changed_during_run") is not False
            for source in evidence.get("dependency_sources", {}).values()
        )
    ):
        raise ValueError("expected a completed, passed model qualification")
    for key in ("model", "checkpoint_sha256", "provider", "target", "program_sha256"):
        if not metadata.get(key) or metadata[key] != qualified.get(key):
            raise ValueError(f"qualification {key} differs from this run")
    if qualified["device"]["name"] != metadata["device"]["name"]:
        raise ValueError("qualification hardware differs from this run")
    bundle = Path(bundle)
    if digest(bundle / "program.json") != qualified["program_sha256"]:
        raise ValueError("qualification program differs from the loaded bundle")
    program = read_program(bundle)
    phases = list(program["phases"])
    if program.get("reset"):
        phases.append(program["reset"])
    if program.get("rounds") or any(
        p.get("commit") or p.get("journal") for p in phases
    ):
        raise ValueError("qualification does not cover speculative subgraphs")
    required = Counter()
    for phase in phases:
        path = bundle / phase["path"]
        if digest(path) != phase["sha256"]:
            raise ValueError("qualification phase checksum mismatch")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        calls = Graph.from_metadata(manifest["forward"]).calls
        for call in calls:
            binary = manifest["kernels"][call.key]["sha256"]
            required[phase["path"], call.key, binary] += 1
    checks = qualified.get("checks", ())
    observed = Counter()
    for row in checks:
        observed[row.get("phase"), row.get("key"), row.get("sha256")] += row.get(
            "calls", 0
        )
    if (
        not checks
        or required != observed
        or any(c.get("status") != "passed" for c in checks)
        or qualified.get("coverage_gaps") != []
    ):
        raise ValueError("missing operation qualification")
    completed = {
        (r["case"]["batch"], r["case"]["prompt"])
        for r in evidence["results"]
        if r.get("status") == "ok"
        and r.get("prompt_sha256")
        == prompt_digest(
            synthetic_prompts(
                metadata["vocab"], r["case"]["batch"], r["case"]["prompt"]
            )
        )
        and (
            qualified.get("program_sha256") == qualified.get("control_sha256")
            or 0 <= r.get("relative_error", float("inf")) <= 0.01
        )
    }
    if set(map(tuple, shapes)) - completed or (
        qualified["workload"]["output_tokens"] != metadata["sampling"]["output_tokens"]
    ):
        raise ValueError("qualification workload differs from this run")
    agreement = qualified.get("teacher_forced", {})
    datasets = agreement.get("datasets", ())
    references = qualified.get("teacher_cases", ())
    if (
        not datasets
        or len(datasets) != len(references)
        or any(
            not d.get("dataset")
            or type(d.get("matches")) is not int
            or type(d.get("tokens")) is not int
            or not 0 <= d["matches"] <= d["tokens"]
            or d["tokens"] <= 0
            or d["dataset"] != ref.get("dataset")
            or len(d.get("top1", ())) != d["tokens"]
            or len(ref.get("top1", ())) != d["tokens"]
            or len(ref.get("ids", ())) - ref.get("first_position", 0) != d["tokens"]
            or sum(a == b for a, b in zip(d["top1"], ref["top1"], strict=True))
            != d["matches"]
            for d, ref in zip(datasets, references, strict=True)
        )
        or any(
            sum(d[k] for d in datasets) != agreement.get(k)
            for k in ("matches", "tokens")
        )
        or agreement["matches"] / agreement["tokens"] < 0.90
    ):
        raise ValueError("incomplete or insufficient teacher-forced agreement")


def validate_comparator(metadata, comparator, shapes):
    """Require a passed, shape-matched run on the same model and hardware."""
    if comparator.get("status") != "passed":
        raise ValueError("comparator run has not passed")
    other = comparator.get("metadata", {})
    for key in ("model", "checkpoint_sha256", "provider", "target", "protocol"):
        if metadata.get(key) != other.get(key):
            raise ValueError(f"comparator {key} differs from this run")
    if metadata.get("device", {}).get("name") != other.get("device", {}).get("name"):
        raise ValueError("comparator hardware differs from this run")
    available = {
        (row["case"]["batch"], row["case"]["prompt"])
        for row in comparator.get("results", [])
        if row.get("status") == "ok" and row.get("samples")
    }
    missing = sorted({tuple(shape) for shape in shapes} - available)
    if missing:
        raise ValueError(f"comparator lacks completed shapes: {missing}")


def compare_results(metadata, results, comparator):
    """Compare canonical phase rates against a retained historical run."""
    validate_comparator(
        metadata,
        comparator,
        [(row["case"]["batch"], row["case"]["prompt"]) for row in results],
    )
    reference = {
        (row["case"]["batch"], row["case"]["prompt"]): row
        for row in comparator["results"]
        if row.get("status") == "ok" and row.get("samples")
    }
    rows = []
    complete = bool(results)
    for row in results:
        case = row["case"]
        key = (case["batch"], case["prompt"])
        other = reference[key]
        entry = dict(batch=key[0], prefix=key[1])
        for name, metric in (
            ("prefill", "prefill_tokens_per_second"),
            ("decode", "decode_tokens_per_second"),
            ("output", "output_tokens_per_second"),
        ):
            current = _median(row.get("samples", []), metric)
            previous = _median(other.get("samples", []), metric)
            entry[f"{name}_ratio"] = (
                current / previous
                if current is not None and previous not in (None, 0)
                else None
            )
        if row.get("status") != "ok":
            complete = False
        rows.append(entry)
    all_faster = complete and all(
        entry.get(f"{name}_ratio") is not None and entry[f"{name}_ratio"] >= 1.0
        for entry in rows
        for name in ("prefill", "decode", "output")
    )
    return dict(
        comparator_run_id=comparator["id"],
        complete=complete,
        all_faster=all_faster,
        shapes=rows,
    )
