"""Fixed-image optimization uses the common campaign and sealed reference checks."""

from contextlib import nullcontext
from pathlib import Path

import pytest

from akas.benchmarking import vision
from akas.benchmarking.workload import load
from akas.optimization.context import Context
from akas.optimization.forward import optimize_forward
from akas.benchmarking.provenance import digest
from akas.compilation.cache import seed


def test_cross_candidate_cache_seed_does_not_copy_beam_frontier(tmp_path):
    previous = tmp_path / "previous"
    destination = tmp_path / "next"
    for name in ("search-cache", "search-kernels", "compiler-cache"):
        (previous / name).mkdir(parents=True)
        (previous / name / "fixture").write_bytes(name.encode())
    seed(destination, [previous], include_search_cache=False)
    assert not (destination / "search-cache").exists()
    assert (destination / "search-kernels/fixture").read_bytes() == b"search-kernels"
    assert (destination / "compiler-cache/fixture").read_bytes() == b"compiler-cache"


def test_seed_reuses_only_final_operation_evidence(tmp_path):
    previous, destination = tmp_path / "previous", tmp_path / "next"
    cache = previous / "search-cache"
    cache.mkdir(parents=True)
    for name in ("abc.op.json", "abc.progress.json", "graph.json"):
        (cache / name).write_bytes(name.encode())
    conditioning = previous / "measurement-working-set"
    conditioning.mkdir()
    (conditioning / "abc.tbin").write_bytes(b"conditioning")
    (conditioning / "abc.py").write_text("rewritten each time")
    seed(destination, [previous], include_search_cache=False, qualified_operations=True)
    assert [p.name for p in (destination / "search-cache").iterdir()] == ["abc.op.json"]
    reused = destination / conditioning.name
    assert (reused / "abc.tbin").read_bytes() == b"conditioning"
    assert not (reused / "abc.py").exists()


def test_fixed_image_workload_has_independent_deterministic_checks():
    workload = vision.validate(load("vision-640-v1"))

    def predict(image):
        return {"logits": image[0, 0].copy()}

    golden = vision.golden(predict, workload)
    rows = vision.evaluate(predict, workload, golden)
    assert all(r["status"] == "ok" and len(r["samples"]) == 3 for r in rows)
    bad = vision.evaluate(lambda image: {"logits": image[0, 0] + 1}, workload, golden)
    assert all(r["status"] == "failed" for r in bad)


def test_vision_optimizer_publishes_only_passed_bundle_and_resumes(tmp_path):
    checkpoint = tmp_path / "source.pth"
    checkpoint.write_bytes(b"fixture")
    source = tmp_path / "reference"
    source.mkdir()
    (source / "model.py").write_text("model = 1\n")
    ctx = Context(
        str(checkpoint),
        "test:Model",
        load("vision-640-v1"),
        backend="webgpu",
        mode="vision",
        reference_factory="test:service",
        reference_source=str(source),
    )
    calls = []

    def execute(job, out, **options):
        calls.append(job)
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        index = out / "vision.json"
        index.write_text("{}")
        return dict(
            status="passed", deployment=str(index), deployment_sha256=digest(index)
        )

    dest = tmp_path / "optimized"
    result = optimize_forward(
        ctx,
        dest,
        budget=1,
        history=tmp_path,
        lock=lambda path: nullcontext(),
        execute=execute,
    )
    assert result["status"] == "complete"
    assert (
        optimize_forward(
            ctx,
            dest,
            budget=1,
            history=tmp_path,
            lock=lambda path: nullcontext(),
            execute=execute,
        )
        == result
    )
    assert len(calls) == 1
    (source / "model.py").write_text("model = 2\n")
    with pytest.raises(ValueError, match="inputs changed"):
        optimize_forward(
            ctx,
            dest,
            budget=1,
            history=tmp_path,
            lock=lambda path: nullcontext(),
            execute=execute,
        )
