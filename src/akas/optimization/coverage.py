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
