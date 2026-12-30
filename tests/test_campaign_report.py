"""Campaign tables preserve missing shapes, failed baselines and portable evidence."""

import csv
from pathlib import Path
import re
import shutil

import pytest

from akas.benchmarking.provenance import digest, write
from tools.campaign_report import (
    check,
    export,
    read,
    render,
    speculative_baselines,
    validate,
)


def test_enhancement_report_pairs_only_the_identical_short_cpu_case(tmp_path):
    from akas.benchmarking.workload import load
    from tools.campaign_report import render_enhancement

    def profile(runtime, provider, workload, seconds):
        cases = workload["clips"]
        results = []
        for case, wall in zip(cases, seconds, strict=True):
            summary = dict(
                wall_seconds=wall, audio_seconds=3, real_time_factor=wall / 3
            )
            sample = dict(
                **summary,
                voice_sha256="waveform",
                voice_wav="audio/voice.wav",
                background_wav="audio/background.wav",
            )
            results.append(
                dict(
                    status="ok",
                    case=case,
                    samples=[sample] * 3,
                    summary=summary,
                    correctness=dict(
                        deterministic=True, full_model_reference="golden" in case
                    ),
                )
            )
        return dict(
            id=runtime,
            kind="akas" if runtime == "akas" else "baseline",
            status="passed",
            run_id=runtime,
            report_sha256="report",
            metadata=dict(
                runtime=runtime,
                provider=provider,
                protocol=workload["protocol"],
                speech_workload=dict(definition=workload),
                warmup=1,
                repeats=3,
                weight_format="f32",
                weight_dtype="float32",
                checkpoint_sha256="weights",
                model="Voice Isolator",
                device=dict(name=provider),
            ),
            measurements=results,
        )

    full = load("voice-enhancement-demo-v1")
    short = load("voice-enhancement-golden-3s-v1")
    gpu = profile("akas", "webgpu", full, [1.0, 5.0, 11.0])
    cpu = profile("inworld", "cpu", short, [10.0])
    data = dict(campaign={}, workload=full, profiles=[gpu, cpu])
    render_enhancement(data, tmp_path / "report", tmp_path / "history")
    comparison = (tmp_path / "report/COMPARISON.md").read_text(encoding="utf-8")
    assert "| golden-3s | 3.000 | 10.000 | 1.000 | 10.000× |" in comparison
    assert "| demo-hiss-10s | 3.000 | — | 5.000 | — |" in comparison
    assert "| demo-noisy-24s | 3.000 | — | 11.000 | — |" in comparison
    baseline = (tmp_path / "report/BASELINES.md").read_text(encoding="utf-8")
    assert "demo-hiss-10s" not in baseline
    cpu["metadata"]["checkpoint_sha256"] = "mismatched"
    with pytest.raises(ValueError, match="baseline differs"):
        render_enhancement(data, tmp_path / "report", tmp_path / "history")


def test_native_stream_baseline_export_preserves_dependency_provenance(tmp_path):
    from tools.campaign_report import (
        NATIVE_STREAM_SCHEMA,
        export_native_stream_baseline,
    )
    from akas.benchmarking.workload import load

    workload = load("speech-concurrent-v1")
    prompt = workload["utterances"][0]["text"]
    metadata = dict(
        protocol="client-speech-pcm-stream-v1",
        speech_workload=dict(id=workload["id"], definition=workload),
        runtime="zonos3-sgl",
        provider="cuda",
        weight_format="bf16",
    )
    result = dict(
        status="ok",
        case=dict(id="delivery", text=prompt, concurrency=1, requests=1),
        concurrency=1,
        completed=1,
        requests=1,
        failed=0,
        wall_s=0.7,
        audio_seconds_per_second=15.5,
        gpu_memory_peak=dict(memory_used_mib=4944),
        results=[dict(ok=True)],
    )
    directory = tmp_path / "benchmarks/runs/native"
    write(directory / "report.json", dict(metadata=metadata, results=[result]))
    write(
        directory / "run.json",
        dict(
            id="native",
            status="passed",
            started_at="2026-01-01T00:00:00Z",
            completed_at="2026-01-01T00:01:00Z",
            source=dict(revision="upstream"),
            metadata=metadata,
            results=[result],
            artifacts=[
                dict(path="report.json", sha256=digest(directory / "report.json"))
            ],
        ),
    )
    out = export_native_stream_baseline(["native"], tmp_path / "benchmarks", None)
    data = read(out / "report.json")
    assert data["schema"] == NATIVE_STREAM_SCHEMA
    assert data["measurements"][0]["run_id"] == "native"
    assert "source.tar.gz" in (out / "README.md").read_text()
    assert "matrix used the original assets" in (out / "README.md").read_text()


def test_streamed_native_measurements_preserve_latency_and_failed_qualification():
    from tools.campaign_report import measurement

    row = dict(
        case=dict(batch=4, prompt=2048, generated=128),
        status="ok",
        correctness=dict(full_model_reference=False),
        samples=[
            dict(ttft_seconds=0.3, tpot_seconds=0.02, output_tokens_per_second=212)
        ],
        serving=dict(samples=[dict(ttft_ms=999, tpot_ms=999)]),
    )
    result = measurement(row, "akas", True, "diagnostic", "client-stream-burst-v1")
    assert result["ttft_ms"] == 300
    assert result["tpot_ms"] == 20
    assert result["burst_output_tok_s"] == 212
    assert result["qualification"] == "unqualified"


def test_retained_run_export_keeps_original_evidence_and_no_deployment(
    campaign_evidence, monkeypatch, tmp_path
):
    import tools.campaign_report as reporting

    campaign, history, _ = campaign_evidence
    model = dict(model="example/toy", modes=["ar"], weights={"bf16": {}})
    write(tmp_path / "benchmarks/models/toy.json", model)
    monkeypatch.setattr(
        reporting, "__file__", str(tmp_path / "tools/campaign_report.py")
    )
    original = (history / "runs/winner/run.json").read_bytes()
    out = reporting.export_runs(
        ["winner"],
        model_id="toy",
        workload_id=read(campaign)["specification"]["workload"],
        history=history,
    )
    data = read(out / "report.json")
    native = next(p for p in data["profiles"] if p["kind"] == "akas")
    assert native["qualifying_status"] == "unqualified"
    assert native["selected_run_id"] is None
    assert len(native["measurements"]) == 2
    assert (history / "runs/winner/run.json").read_bytes() == original
    reporting.check(history)


def test_decision_export_keeps_frozen_baseline_precision(
    campaign_evidence, monkeypatch, tmp_path
):
    import tools.campaign_report as reporting

    campaign, history, _ = campaign_evidence
    model = dict(
        model="example/toy", modes=["decision"], weights={"bf16": {}, "fp8": {}}
    )
    write(history / "models/toy.json", model)
    monkeypatch.setattr(
        reporting, "__file__", str(tmp_path / "tools/campaign_report.py")
    )
    for identity, runtime, weight in (
        ("base-old", "sensenova", "bf16"),
        ("winner", "akas", "fp8"),
    ):
        path = history / "runs" / identity / "run.json"
        run = read(path)
        run["metadata"].update(
            runtime=runtime,
            mode="decision",
            protocol="decision-forward-v1",
            weight_format=weight,
        )
        for row in run["results"]:
            row["case"]["generated"] = 1
            for sample in row["samples"]:
                sample.update(
                    phase_protocol="decision-forward-v1", decode_tokens_per_second=0
                )
        write(path, run)
    baseline = history / "runs/base-old/run.json"
    lock = dict(
        schema="akas.baseline-lock.v1",
        runs=dict(
            sensenova=dict(run_id="base-old", sha256=digest(baseline), timing_only=True)
        ),
    )
    requested = read(campaign)["specification"]["workload"]
    requested.update(decision=True, output_tokens=1)
    out = reporting.export_runs(
        ["winner"],
        model_id="toy",
        workload_id=requested,
        history=history,
        baseline_lock=lock,
    )
    profiles = read(out / "report.json")["profiles"]
    assert {(p["runtime"], p["weight_format"]) for p in profiles} == {
        ("akas", "fp8"),
        ("sensenova", "bf16"),
    }
    assert all(p["qualifying_status"] == "unqualified" for p in profiles)
    assert all(
        row["qualification"] == "unqualified"
        for profile in profiles
        for row in profile["measurements"]
    )
    assert "sensenova cuda" in (out / "COMPARISON.md").read_text()
    reporting.check(history)


@pytest.mark.parametrize(
    "corruption", [None, "counter", "prompt", "coverage", "workload"]
)
def test_speculative_baseline_preserves_verified_acceptance(tmp_path, corruption):
    from akas.benchmarking.workload import prompt_digest

    path = tmp_path / "runs/upstream"
    prompt_hash = prompt_digest([[1, 2]])
    case = dict(
        id="example",
        token_ids=[1, 2],
        prefix_tokens=2,
        prompt_sha256=prompt_hash,
        category="math",
        split="heldout",
    )
    workload_path = path / "benchmark/text-workload.json"
    write(
        workload_path,
        dict(tokenizer_checkpoint_sha256="target", output_tokens=3, cases=[case]),
    )
    sample = dict(
        proposed=4,
        accepted=2,
        acceptance=0.5,
        output_ids=[3, 4, 5],
        prefill_tokens_per_second=100,
        decode_tokens_per_second=50,
        counters=dict(
            spec_decode_num_draft_tokens_total=4,
            spec_decode_num_accepted_tokens_total=2,
            spec_decode_num_drafts_total=1,
        ),
    )
    row = dict(
        text_case=case,
        status="ok",
        prompt_sha256=prompt_hash,
        case=dict(prompt=2, generated=3),
        output_ids=[[3, 4, 5]],
        output_text="answer",
        samples=[sample],
    )
    data = dict(
        id="upstream",
        status="passed",
        started_at="start",
        completed_at="end",
        source=dict(revision="test"),
        metadata=dict(
            checkpoint_sha256="target",
            text_workload_sha256=digest(workload_path),
            repeats=1,
            warmup=1,
            runtime="llama.cpp",
            runtime_revision="upstream-sha",
            confidence_threshold=0.5,
            draft_weight_dtype="float16",
            kv_dtype="float16",
            draft_kv_dtype="float16",
            qualification="test",
        ),
        results=[row],
        artifacts=[
            dict(path="benchmark/text-workload.json", sha256=digest(workload_path))
        ],
    )
    if corruption == "counter":
        sample["counters"]["spec_decode_num_accepted_tokens_total"] = 3
    elif corruption == "prompt":
        row["prompt_sha256"] = "different"
    elif corruption == "coverage":
        data["results"] = []
    elif corruption == "workload":
        workload_path.write_text("{}")
    write(path / "report.json", dict(results=data["results"]))
    data["artifacts"].append(
        dict(path="report.json", sha256=digest(path / "report.json"))
    )
    write(path / "run.json", data)
    evidence = dict(reference=dict(checkpoint_sha256="target"))
    state = dict(speculative_baseline_runs=["upstream"])
    if corruption:
        with pytest.raises(ValueError):
            speculative_baselines(state, tmp_path, evidence)
    else:
        result = speculative_baselines(state, tmp_path, evidence)
        assert result[0]["cases"][0]["acceptance"] == 0.5
        assert result[0]["cases"][0]["accepted"] == 2
        assert result[0]["cases"][0]["proposed"] == 4
        assert evidence["upstream"]["metadata"]["runtime_revision"] == "upstream-sha"


@pytest.fixture
def campaign_evidence(tmp_path):
    history = tmp_path / "benchmarks"
    build = tmp_path / "build"
    model = dict(model="example/toy", modes=["ar"])
    shape = dict(batches=[1, 4], prefix_tokens=[32], output_tokens=128)
    source = dict(revision="abc123", tree_sha256="source", dirty=False)
    spec = dict(
        models=["toy"],
        formats=["bf16"],
        backends=["cuda", "webgpu"],
        caches=["default"],
        workload=shape,
    )
    sample = dict(
        prefill_tokens_per_second=100,
        decode_tokens_per_second=200,
        output_tokens_per_second=150,
        wall_seconds=1,
        phase_protocol="request-phase-v1",
        ttft_seconds=0.1,
        tpot_seconds=0.01,
    )

    def record(run_id, runtime, status, start, end, burst=300):
        rows = []
        for batch in shape["batches"]:
            rows.append(
                dict(
                    case=dict(batch=batch, prompt=32, generated=128),
                    status="ok",
                    samples=[
                        {**sample, "output_tokens_per_second": burst} for _ in range(3)
                    ],
                    engine=dict(samples=[dict(output_tokens_per_second=400)] * 3),
                    serving=dict(
                        samples=[
                            dict(
                                output_tokens_per_second=500, ttft_ms=v, tpot_ms=v / 10
                            )
                            for v in (1, 3, 2)
                        ]
                    ),
                )
            )
        data = dict(
            id=run_id,
            status=status,
            started_at=start,
            completed_at=end,
            source=source,
            metadata=dict(
                runtime=runtime,
                model=model["model"],
                protocol="baseline-burst-v3"
                if runtime != "akas"
                else "native-token-phase-v1",
                purpose="baseline" if runtime != "akas" else "optimization",
                provider="cuda",
                mode="ar",
                kv_dtype="float16",
                weight_format="bf16",
                cpu_peak_rss_bytes=256 * 1024**2,
                error="greedy mismatch" if status == "failed" else None,
            ),
            search=[
                dict(
                    phase="decode",
                    profile=dict(entries=[dict(schedule=dict(block_m=32))]),
                )
            ],
            artifacts=[],
            results=rows,
            dependencies=dict(numpy="test"),
            environment=dict(cpu_count=4),
        )
        path = history / "runs" / run_id / "run.json"
        write(
            path.parent / "report.json", dict(metadata=data["metadata"], results=rows)
        )
        data["artifacts"] = [
            dict(path="report.json", sha256=digest(path.parent / "report.json"))
        ]
        write(path, data)
        return data

    records = [
        record(
            "base-old", "vllm", "passed", "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"
        ),
        record(
            "base-failed",
            "vllm",
            "failed",
            "2026-01-01T00:02:00Z",
            "2026-01-01T00:03:00Z",
            123,
        ),
        record(
            "base-overlap",
            "vllm",
            "passed",
            "2026-01-01T00:04:00Z",
            "2026-01-01T00:07:00Z",
            999,
        ),
        record(
            "winner", "akas", "passed", "2026-01-01T00:06:00Z", "2026-01-01T00:08:00Z"
        ),
    ]
    write(
        history / "index.json",
        dict(
            runs=[
                dict(
                    id=r["id"],
                    started_at=r["started_at"],
                    purpose="baseline",
                    model=model["model"],
                    runtime="vllm",
                    provider="cuda",
                    weight_format="bf16",
                    mode="ar",
                    shapes=[
                        dict(batch=b, prefix_tokens=32, output_tokens=128)
                        for b in shape["batches"]
                    ],
                )
                for r in records[:-1]
            ]
        ),
    )
    recipe = dict(
        id="r1", trials=1, provider="cuda", chunk=32, prefill_requests=4, graphs=True
    )
    record("rejected", "akas", "failed", "2026-01-01T00:08:00Z", "2026-01-01T00:09:00Z")
    entry = dict(
        id="toy-bf16-cuda-default-ar",
        status="budget_exhausted",
        context=dict(workload=shape),
        spent_seconds=60,
        deployment="local-deployment",
        winner=dict(run_id="winner"),
    )
    unsupported = dict(
        id="toy-bf16-webgpu-default-ar",
        status="unsupported",
        context=dict(workload=shape),
        spent_seconds=1,
    )
    state = dict(
        identity="0123456789abcdef",
        created_at="2026-01-01T00:05:00Z",
        updated_at="2026-01-01T00:08:00Z",
        source=source,
        specification=spec,
        models=dict(toy=model),
        status="configuration_budgets_exhausted",
        spent_seconds=61,
        configuration_budget_seconds=60,
        entries=[entry, unsupported],
    )
    campaign = build / "campaign.json"
    write(campaign, state)
    write(
        build / entry["id"] / "campaign.json",
        dict(
            jobs=[
                dict(
                    recipe=recipe, status="passed", run_id="winner", elapsed_seconds=60
                ),
                dict(
                    recipe={**recipe, "id": "r2", "trials": 8},
                    status="failed",
                    run_id="rejected",
                    error="diagnostic changed",
                    elapsed_seconds=8,
                ),
            ],
            probes=[],
        ),
    )
    write(
        build / unsupported["id"] / "campaign.json",
        dict(
            jobs=[],
            probes=[dict(status="unsupported", errors=[dict(error="backend absent")])],
        ),
    )
    return campaign, history, build


def test_explicit_baseline_lock_overrides_newer_index_entries(campaign_evidence):
    from tools.campaign_report import collect

    campaign, history, _ = campaign_evidence
    state = read(campaign)
    baseline = history / "runs/base-old/run.json"
    state["baseline_lock"] = dict(
        schema="akas.baseline-lock.v1",
        runs=dict(
            vllm=dict(run_id="base-old", sha256=digest(baseline), timing_only=True)
        ),
        qualification_notes=["Only one measured repetition was retained."],
    )
    write(campaign, state)
    result = collect(campaign, history)
    profile = next(p for p in result["profiles"] if p["runtime"] == "vllm")
    assert profile["selected_run_id"] == "base-old"
    assert profile["qualifying_status"] == "unqualified"
    assert all(row["qualification"] == "unqualified" for row in profile["measurements"])
    assert profile["measurements"][0]["burst_output_tok_s"] is not None
    assert (
        result["qualification_notes"] == state["baseline_lock"]["qualification_notes"]
    )
    baseline.write_text(baseline.read_text() + "\n")
    with pytest.raises(ValueError, match="frozen baseline checksum mismatch"):
        collect(campaign, history)


def test_all_shapes_and_failed_baseline_values_are_visible(campaign_evidence):
    campaign, history, _ = campaign_evidence
    out = export(campaign, history=history)
    data = read(out / "report.json")
    assert len(data["profiles"]) == 4  # CUDA/WebGPU, vLLM/SGLang.
    assert sum(len(p["measurements"]) for p in data["profiles"]) == 8
    baseline = next(p for p in data["profiles"] if p["runtime"] == "vllm")
    assert (
        baseline["selected_run_id"] == "base-failed"
    )  # Ignore the overlapping future completion.
    assert baseline["qualifying_status"] == "unqualified"
    assert baseline["measurements"][0]["burst_output_tok_s"] == 123
    assert baseline["measurements"][0]["qualification"] == "unqualified"
    assert "123.0 †" in (out / "COMPARISON.md").read_text(encoding="utf-8")
    unsupported = next(p for p in data["profiles"] if p["provider"] == "webgpu")
    assert all(
        r["burst_output_tok_s"] is None and r["qualification"] == "unsupported"
        for r in unsupported["measurements"]
    )
    assert "backend absent" in (out / "AKAS.md").read_text()
    assert "peak host process RSS GiB: 0.2" in (out / "AKAS.md").read_text()
    assert "peak host process RSS GiB: 0.2" in (out / "BASELINES.md").read_text()
    with (out / "measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and sum(r["burst_output_tok_s"] == "" for r in rows) == 4
    assert (
        data["schedules"]["toy-bf16-cuda-default-ar"]["phases"][0]["profile"][
            "entries"
        ][0]["schedule"]["block_m"]
        == 32
    )
    winner = next(
        p
        for p in data["profiles"]
        if p["kind"] == "akas" and p["qualifying_status"] == "passed"
    )
    assert (
        winner["measurements"][0]["ttft_ms"] == 2
    )  # Median of measured bursts, not max.
    assert data["evidence"]["winner"]["environment"]["cpu_count"] == 4
    assert winner["measurements"][0]["phase_protocol"] == "native-token-phase-v1"
    with (out / "candidate-measurements.csv").open() as stream:
        candidates = list(csv.DictReader(stream))
    rejected = [r for r in candidates if r["run_id"] == "rejected"]
    assert len(rejected) == 2
    assert all(
        r["candidate_status"] == "failed" and r["qualification"] == "unqualified"
        for r in rejected
    )


def test_report_can_be_rendered_after_build_cleanup(campaign_evidence):
    campaign, history, build = campaign_evidence
    out = export(campaign, history=history)
    expected = {
        p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".md", ".csv")
    }
    shutil.rmtree(build)
    render(read(out / "report.json"), out, history)
    assert expected == {
        p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".md", ".csv")
    }
    for p in out.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            path = target.split("#")[0]
            assert not Path(path).is_absolute()
            assert (p.parent / path).exists(), (p, target)
    assert "full tables" in (history / "reports/README.md").read_text()


def test_report_rejects_changed_measurement_evidence(campaign_evidence):
    campaign, history, _ = campaign_evidence
    (history / "runs/winner/report.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        export(campaign, history=history)


def test_archive_check_is_read_only_and_independent_of_build(campaign_evidence):
    campaign, history, build = campaign_evidence
    export(campaign, history=history)
    shutil.rmtree(build)
    before = {p: p.read_bytes() for p in history.rglob("*") if p.is_file()}
    check(history)
    assert before == {p: p.read_bytes() for p in history.rglob("*") if p.is_file()}


def test_archived_report_preserves_original_pages_and_pins_evidence(campaign_evidence):
    from akas.benchmarking import archive
    from tools.benchmark_archive import publish, prune, check as check_archive

    campaign, history, build = campaign_evidence
    repo = history.parent
    archive.git(repo, "init", "-q")
    archive.git(repo, "config", "user.name", "Test")
    archive.git(repo, "config", "user.email", "test@example.invalid")
    archive.git(repo, "add", ".")
    archive.git(repo, "commit", "-qm", "fixture")
    out = export(campaign, history=history)
    original = (out / "README.md").read_bytes()
    # These fixtures use historical campaign IDs; a portable index can be rebuilt
    # independently of benchmark execution.
    for path in (history / "runs").glob("*/run.json"):
        data = read(path)
        data.setdefault("schema", "akas.benchmark-run.v1")
        data.setdefault("change", {})
        data.setdefault("search", [])
        data.setdefault("workload", dict(id="custom", shapes=[]))
        data["source"].setdefault("dirty", False)
        write(path, data)
    (out / "README.md").write_bytes(original + b"\nUnrecorded performance claim.\n")
    with pytest.raises(ValueError, match="Generated report differs"):
        publish(history, repository_url="https://github.com/example/archive")
    (out / "README.md").write_bytes(original)
    publish(history, repository_url="https://github.com/example/archive")
    identity = out.name
    data = check_archive(history, objects=True)
    assert len(data["reports"]) == 1
    assert (
        archive.read_file(history, "reports", identity, "originals/README.md")
        == original
    )
    assert b"https://github.com/example/archive/blob/" in archive.read_file(
        history, "reports", identity, "README.md"
    )
    # Local originals intentionally differ from the navigable archived pages.
    prune(history)
    page = archive.read_file(history, "reports", identity, "README.md").decode()
    assert "https://github.com/example/archive/blob/" in page
    assert "../../runs/" not in page
    check(history)


@pytest.mark.parametrize(
    "change, message",
    [
        ("edit_table", "Generated report differs"),
        ("delete_csv", "standard bundle"),
        ("extra_report", "standard bundle"),
        ("extra_directory", "Unexpected report entry"),
        ("extra_documentation", "Performance documentation belongs"),
        ("stale_index", "Report index differs"),
        ("changed_snapshot", "Generated report differs"),
        ("wrong_directory", "campaign identity"),
    ],
)
def test_archive_check_rejects_nonstandard_publication(
    campaign_evidence, change, message
):
    campaign, history, _ = campaign_evidence
    out = export(campaign, history=history)
    if change == "edit_table":
        with (out / "COMPARISON.md").open("a") as stream:
            stream.write("\nUnrecorded performance claim.\n")
    elif change == "delete_csv":
        (out / "measurements.csv").unlink()
    elif change == "extra_report":
        (out / "NOTES.md").write_text("Additional results")
    elif change == "extra_directory":
        (history / "reports/unstructured").mkdir()
    elif change == "extra_documentation":
        (history / "RESULTS-NEW.md").write_text("Additional results")
    elif change == "stale_index":
        (history / "reports/README.md").write_text("Missing campaign")
    elif change == "changed_snapshot":
        write(out / "campaign.json", {})
    elif change == "wrong_directory":
        out.rename(out.with_name("arbitrary"))
    with pytest.raises(ValueError, match=message):
        check(history)


@pytest.mark.parametrize(
    "change, message",
    [
        ("schema", "Unsupported report schema"),
        ("missing_field", "Missing report fields"),
        ("missing_shape", "workload shapes"),
        ("duplicate_shape", "workload shapes"),
        ("missing_metric", "Missing measurement fields"),
        ("invalid_metric", "Invalid measurement value"),
        ("missing_akas", "AKAS matrix"),
        ("missing_baseline", "baseline matrix"),
        ("duplicate_profile", "Duplicate report profile"),
    ],
)
def test_report_contract_rejects_incomplete_data(campaign_evidence, change, message):
    campaign, history, _ = campaign_evidence
    data = read(export(campaign, history=history) / "report.json")
    if change == "schema":
        data["schema"] = "unknown.v2"
    elif change == "missing_field":
        del data["evidence"]
    elif change == "missing_shape":
        data["profiles"][0]["measurements"].pop()
    elif change == "duplicate_shape":
        data["profiles"][0]["measurements"].append(
            data["profiles"][0]["measurements"][0]
        )
    elif change == "missing_metric":
        del data["profiles"][0]["measurements"][0]["prefill_tok_s"]
    elif change == "invalid_metric":
        data["profiles"][0]["measurements"][0]["prefill_tok_s"] = float("nan")
    elif change == "missing_akas":
        data["profiles"] = [p for p in data["profiles"] if p["kind"] != "akas"]
    elif change == "missing_baseline":
        data["profiles"] = [p for p in data["profiles"] if p["runtime"] != "vllm"]
    elif change == "duplicate_profile":
        data["profiles"].append(data["profiles"][0])
    with pytest.raises(ValueError, match=message):
        validate(data)


@pytest.mark.parametrize("interrupted", [False, True])
def test_matrix_exports_report_on_completion_and_interruption(
    campaign_evidence, monkeypatch, interrupted
):
    from tools import campaign as matrix
    from tools.campaign_report import report_directory

    original, history, build = campaign_evidence
    state = read(original)
    spec = state["specification"]
    spec["backends"] = ["cuda"]
    specification = build / "spec.json"
    write(specification, spec)
    monkeypatch.setattr(matrix, "declarations", lambda *args: state["models"])
    monkeypatch.setattr(
        matrix,
        "entries",
        lambda *args: [
            dict(
                id="toy-bf16-cuda-default-ar",
                context=dict(
                    checkpoint="weights",
                    definition="toy:Model",
                    workload=state["entries"][0]["context"]["workload"],
                    backend="cuda",
                ),
            )
        ],
    )

    def optimize(*args, **kwargs):
        if interrupted:
            raise KeyboardInterrupt()
        return dict(status="complete")

    monkeypatch.setattr(matrix, "optimize", optimize)
    out = build / "new-matrix"
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            matrix.run(specification, out, budget=60, slice_seconds=30, history=history)
    else:
        matrix.run(specification, out, budget=60, slice_seconds=30, history=history)
    final = read(out / "campaign.json")
    report = read(report_directory(final, history) / "report.json")
    assert report["campaign"]["status"] == (
        "interrupted" if interrupted else "complete"
    )
    assert len(report["profiles"]) == 3
