"""Run provenance, accounting, immutable history and safe incumbent reuse."""

import json
import subprocess
import tarfile

import pytest

from akas.benchmarking.history import Recorder, export_profile, records
from akas.benchmarking.provenance import digest, write


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "kernel.py").write_text("def kernel(x): return x + 1\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    return root


def report(protocol="native-token-step-v2"):
    return dict(
        schema="akas.benchmark.v1",
        metadata=dict(
            device=dict(name="NVIDIA L4", provider="cuda"),
            model="qwen",
            runtime="akas",
            provider="cuda",
            target="sm_89",
            protocol=protocol,
        ),
        results=[
            dict(
                status="ok",
                case=dict(batch=4, prompt=32, generated=128, depth=0, mixed=False),
            )
        ],
    )


def test_dirty_source_snapshot_and_searchable_index_are_durable(tmp_path, source):
    (source / "kernel.py").write_text("def kernel(x): return x + 2\n")
    (source / "new.py").write_text("new = True\n")
    root = tmp_path / "benchmarks"
    run = Recorder(
        root,
        report()["metadata"],
        source_root=source,
        change="fused epilogue",
        parent="previous",
    )
    run.update(report(), final=True)
    record = json.loads((run.directory / "run.json").read_text())
    assert record["source"]["dirty"] is True
    assert record["source"]["revision"]
    assert record["change"] == dict(
        kind="configuration", description="fused epilogue", parent_run="previous"
    )
    assert (
        record["started_at"].endswith("Z")
        and record["completed_at"] >= record["started_at"]
    )
    with tarfile.open(run.directory / "source.tar.gz") as archive:
        assert (
            archive.extractfile("kernel.py").read()
            == (source / "kernel.py").read_bytes()
        )
        assert archive.extractfile("new.py").read() == (source / "new.py").read_bytes()
    for artifact in record["artifacts"]:
        assert digest(run.directory / artifact["path"]) == artifact["sha256"]
    assert [
        r["id"] for r in records(root, hardware="l4", model="qwen", status="passed")
    ] == [run.id]
    assert not list(records(root, hardware="L40S"))
    assert (
        json.loads((root / "index.json").read_text())["runs"][0]["workload"]
        == "standard-v1"
    )
    assert "cuda / unspecified / ar / unspecified" in (root / "RESULTS.md").read_text()
    assert "4/32/128" in (root / "RESULTS.md").read_text()
    with pytest.raises(ValueError, match="immutable"):
        run.update(report())


def test_changed_sources_invalidate_run_and_legacy_accounting_stays_separate(
    tmp_path, source
):
    run = Recorder(tmp_path / "history", report()["metadata"], source_root=source)
    (source / "kernel.py").write_text("changed = True\n")
    record = run.update(report("native-token-step-v1"), final=True)
    assert record["status"] == "invalidated"
    assert record["workload"]["shapes"][0]["output_tokens"] == 129
    assert record["workload"]["id"] == "custom"


@pytest.mark.parametrize("workload_id", ["speech-concurrent-v1", "asr-demo-v1"])
def test_speech_records_preserve_utterances_without_token_shapes(
    tmp_path, source, workload_id
):
    from akas.benchmarking.workload import load

    workload = load(workload_id)
    speech_report = report(workload["protocol"])
    metadata = speech_report["metadata"]
    metadata["speech_workload"] = dict(id=workload["id"], definition=workload)
    speech_report["results"] = [
        dict(status="ok", case=utterance) for utterance in workload["utterances"]
    ]
    run = Recorder(tmp_path / "history", metadata, source_root=source)
    record = run.update(speech_report, final=True)
    assert record["status"] == "passed"
    assert record["workload"] == dict(id=workload["id"], definition=workload, shapes=[])
    assert [row["case"] for row in record["results"]] == workload["utterances"]


def program(root):
    profile = dict(
        schema="tensor.schedule-profile.v1",
        provider="cuda",
        target="sm_89",
        entries=[
            dict(
                operation="linear",
                parameters=dict(r=4, k=256, o=256),
                schedule=dict(block_m=16, implementation="gemm"),
            )
        ],
    )
    write(
        root / "phase.json",
        dict(
            forward=dict(contract="bf16"),
            tuning=dict(
                profile=profile,
                operations=[
                    dict(
                        kind="linear",
                        parameters=dict(r=4, k=256, o=256),
                        selected=dict(
                            implementation="gemm",
                            schedule=dict(block_m=16),
                            score=0.8,
                            trials=4,
                        ),
                    )
                ],
            ),
        ),
    )
    write(
        root / "program.json",
        dict(
            provider="cuda",
            target="sm_89",
            phases=[dict(phase="decode", rows=4, chunk=1, path="phase.json")],
        ),
    )
    return profile


def test_qualified_phase_export_checks_geometry_target_and_evidence(tmp_path, source):
    expected = program(tmp_path / "program")
    root = tmp_path / "history"
    run = Recorder(root, report()["metadata"], source_root=source)
    run.program(tmp_path / "program")
    run.update(report(), final=True)
    options = dict(
        phase="decode",
        batch=4,
        chunk=1,
        provider="cuda",
        target="sm_89",
        out=tmp_path / "seed.json",
    )
    assert export_profile(root, run.id, **options) == expected
    assert json.loads(options["out"].read_text()) == expected
    with pytest.raises(ValueError, match="matching"):
        export_profile(root, run.id, **{**options, "target": "sm_90"})
    path = run.directory / run.record["search"][0]["qualification"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        export_profile(root, run.id, **options)


def test_installed_source_without_git_has_no_invented_revision(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    (root / "kernel.py").write_text("x = 1\n")
    run = Recorder(tmp_path / "history", report()["metadata"], source_root=root)
    run.update(report(), final=True)
    assert run.record["source"]["revision"] is None
    assert run.record["source"]["dirty"] is None
    assert "unavailable" in (tmp_path / "history/RESULTS.md").read_text()


@pytest.mark.parametrize("changed", [False, True])
def test_dependency_working_sources_are_retained_and_checked(tmp_path, source, changed):
    dependency = tmp_path / "compiler"
    dependency.mkdir()
    (dependency / "lowering.py").write_bytes(b"x = 1\n")
    (dependency / "model").mkdir()
    (dependency / "model" / "codec.py").write_bytes(b"codec = True\n")
    (dependency / "servers").mkdir()
    (dependency / "servers" / "scheduler.py").write_bytes(b"slots = True\n")
    run = Recorder(tmp_path / "history", report()["metadata"], source_root=source,
                   dependency_sources={"compiler": dependency})
    with tarfile.open(run.directory / "dependencies/compiler/source.tar.gz") as archive:
        assert archive.extractfile("lowering.py").read() == b"x = 1\n"
        assert archive.extractfile("model/codec.py").read() == b"codec = True\n"
        assert archive.extractfile("servers/scheduler.py").read() == b"slots = True\n"
    if changed:
        (dependency / "lowering.py").write_text("x = 2\n")
    record = run.update(report(), final=True)
    assert record["dependency_sources"]["compiler"]["changed_during_run"] is changed
    assert record["source"]["changed_during_run"] is False
    assert record["status"] == ("invalidated" if changed else "passed")
    for artifact in record["artifacts"]:
        assert digest(run.directory / artifact["path"]) == artifact["sha256"]


def test_dependency_source_names_cannot_escape_record(tmp_path, source):
    with pytest.raises(ValueError, match="simple identifiers"):
        Recorder(tmp_path / "history", report()["metadata"], source_root=source,
                 dependency_sources={"../escape": source})
