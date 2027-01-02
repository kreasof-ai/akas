"""Performance exploration gates: implementation coverage and comparators."""

import json

from akas.compilation.tuning import coverage_gaps
from akas.optimization.coverage import check_phase, compare_results


def test_coverage_gap_requires_every_eligible_implementation():
    tuning = {
        "profile": {"entries": []},
        "operations": [
            {
                "key": "op0",
                "kind": "linear",
                "eligible_implementations": ["linear.cuda.a", "linear.cuda.b"],
                "coverage": [{"identifier": "linear.cuda.a", "status": "passed"}],
            }
        ],
    }
    assert coverage_gaps(tuning) == {"op0": ["linear.cuda.b"]}
    assert check_phase(tuning, "decode") == [
        "decode: unmeasured kernel implementations: {'op0': ['linear.cuda.b']}"
    ]
    tuning["operations"][0]["coverage"].append(
        {"identifier": "linear.cuda.b", "status": "incompatible"}
    )
    assert coverage_gaps(tuning) == {}
    assert check_phase(tuning, "decode") == []


def test_search_disabled_and_inherited_phases_are_distinguished():
    assert check_phase({"status": "explicitly disabled"}, "prefill") == [
        "prefill: kernel search was explicitly disabled"
    ]
    assert (
        check_phase(
            {"status": "explicitly disabled", "inherited_from": "prefill"},
            "prefill_state",
        )
        == []
    )


def test_qualification_checks_every_binding_and_reference(tmp_path, monkeypatch):
    import pytest
    from akas.artifacts import read
    from akas.benchmarking.provenance import digest, write
    from akas.benchmarking.workload import prompt_digest, synthetic_prompts
    from akas.graph import Graph
    from akas.optimization.coverage import validate_qualification

    graph = Graph(contract="reference")
    x = graph.buffer("x", (4,), "float32")
    graph("copy", {}, x, x)
    graph("copy", {}, x, x)
    key = graph.calls[0].key
    phase = tmp_path / "phase.json"
    write(phase, dict(forward=graph.metadata(), kernels={key: dict(sha256="binary")}))
    program = dict(phases=[dict(path=phase.name, sha256=digest(phase))])
    write(tmp_path / "program.json", program)
    monkeypatch.setattr(read, "read_program", lambda _: program)
    meta = dict(
        model="model",
        checkpoint_sha256="weights",
        provider="hip",
        target="gfx1031",
        device=dict(name="device"),
        program_sha256=digest(tmp_path / "program.json"),
        sampling=dict(output_tokens=128),
        vocab=100,
    )
    check = dict(status="passed", key=key, phase=phase.name, sha256="binary", calls=2)
    dataset = dict(dataset="text", tokens=2, matches=2, top1=[4, 5])
    qualified = dict(
        **meta,
        purpose="model-qualification",
        checks=[check],
        coverage_gaps=[],
        workload=dict(output_tokens=128),
        teacher_forced=dict(matches=2, tokens=2, datasets=[dataset]),
        teacher_cases=[dict(dataset="text", ids=[1, 2], first_position=0, top1=[4, 5])],
    )
    row = dict(
        case=dict(batch=1, prompt=32),
        relative_error=0.001,
        status="ok",
        prompt_sha256=prompt_digest(synthetic_prompts(100, 1, 32)),
    )
    evidence = dict(
        metadata=qualified,
        status="passed",
        completed_at="done",
        source=dict(changed_during_run=False),
        results=[row],
    )
    args = (meta, evidence, [(1, 32)], tmp_path)
    validate_qualification(*args)
    for target, name, wrong in [
        (qualified, "program_sha256", "another"),
        (check, "calls", 1),
        (check, "sha256", "another"),
        (row, "relative_error", 0.02),
        (row, "prompt_sha256", "another"),
        (dataset, "top1", [5, 5]),
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(target, name, wrong)
            with pytest.raises(ValueError):
                validate_qualification(*args)


def test_comparison_uses_canonical_rates_and_requires_speedup():
    metadata = {
        "model": "model",
        "checkpoint_sha256": "weights",
        "provider": "cuda",
        "target": "sm_89",
        "protocol": "client-stream-burst-v1",
        "device": {"name": "NVIDIA L4"},
    }
    comparator = {
        "id": "previous",
        "status": "passed",
        "metadata": metadata,
        "results": [
            {
                "case": {"batch": 1, "prompt": 2048},
                "status": "ok",
                "samples": [
                    {
                        "prefill_tokens_per_second": 100.0,
                        "decode_tokens_per_second": 10.0,
                        "output_tokens_per_second": 50.0,
                    }
                ],
            }
        ],
    }
    results = [
        {
            "case": {"batch": 1, "prompt": 2048},
            "status": "ok",
            "samples": [
                {
                    "prefill_tokens_per_second": 110.0,
                    "decode_tokens_per_second": 9.0,
                    "output_tokens_per_second": 55.0,
                }
            ],
        }
    ]
    comparison = compare_results(metadata, results, comparator)
    assert comparison["comparator_run_id"] == "previous"
    assert comparison["complete"] is True
    assert comparison["all_faster"] is False
    assert comparison["shapes"][0]["prefill_ratio"] == 1.1
    assert comparison["shapes"][0]["decode_ratio"] == 0.9
    assert json.loads(json.dumps(comparison))["shapes"][0]["output_ratio"] == 1.1


def test_historical_seed_prefers_fastest_compatible_schedule(tmp_path):
    from test_benchmark_history import program, report as history_report
    from akas.benchmarking.history import Recorder
    from akas.graph import Graph
    from akas.kernels.registry import select
    from akas.optimization.incumbents import seed

    source = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_text("x=1\n")

    def make(name, seconds, *candidates):
        directory = tmp_path / name
        profile = program(directory)
        parameters = profile["entries"][0]["parameters"]
        profile["entries"][0]["schedule"]["implementation"] = select(
            "linear",
            parameters,
            contract="bf16",
            phase="decode",
            provider="cuda",
            target="sm_89",
        ).identifier
        phase = json.loads((directory / "phase.json").read_text())
        phase["tuning"]["profile"] = profile
        phase["tuning"]["operations"] = [
            dict(
                kind="linear",
                parameters=parameters,
                selected=dict(measurements=[seconds]),
                candidates=candidates,
            )
        ]
        (directory / "phase.json").write_text(json.dumps(phase))
        evidence = history_report()
        evidence["metadata"]["checkpoint_sha256"] = "weights"
        run = Recorder(tmp_path / "history", evidence["metadata"], source_root=source)
        run.program(directory)
        run.update(evidence, final=True)
        return run

    fastest = make("fastest", 1.0)
    make("newer-but-slower", 10.0)
    make("position-specific", 0.1, dict(decode_position=32))
    make("event-timing", 0.2, dict(timing=dict(protocol="hip-stream-events-v1")))
    make("graph-sequence", 0.3, dict(timing=dict(protocol="hip-graph-sequence-v1")))
    parameters = fastest.record["search"][0]["profile"]["entries"][0]["parameters"]
    graph = Graph(contract="bf16", phase="decode")
    x = graph.buffer("x", (4, 256), "bfloat16", role="input")
    w = graph.buffer("w", (256, 256), "bfloat16", role="weight")
    out = graph.buffer("out", (4, 256), "float32", role="output")
    graph("linear", parameters, x, w, out)
    _, origins = seed(
        tmp_path / "history",
        [("decode", graph)],
        provider="cuda",
        target="sm_89",
        checkpoint_sha256="weights",
        hardware="NVIDIA L4",
    )
    assert origins[0]["run_id"] == fastest.id


def test_cover_implementations_measures_every_registered_family(monkeypatch):
    import akas.compilation.tuning as tuning

    class Implementation:
        def __init__(self, identifier):
            self.identifier = identifier
            self.module = identifier
            self.space = {"_default": (True,)}
            self.defaults = {}
            self.semantic_keys = None
            self.priority = 0

        def compatible(self, *args, **kwargs):
            return True

    implementations = [Implementation(name) for name in ("fake.a", "fake.b", "fake.c")]
    monkeypatch.setattr(tuning, "candidates", lambda *a, **k: tuple(implementations))
    monkeypatch.setattr(tuning, "select", lambda *a, **k: implementations[0])
    seen = []

    def measure(implementation, parameters, workload):
        seen.append(implementation.identifier)
        return tuning.Measurement(1.0, True)

    tuning.tune(
        "fake",
        {},
        [tuning.Workload("w")],
        measure,
        contract="reference",
        target="sm_89",
        budget=1,
        cover_implementations=True,
    )
    assert set(seen) == {"fake.a", "fake.b", "fake.c"}
