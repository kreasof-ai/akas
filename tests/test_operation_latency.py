"""Cross-model operation latency winner tracking."""

import json

from akas.optimization.latency import OperationLatencyHistory


def test_operation_latency_history_reuses_winners_without_model_identity(tmp_path):
    parameters = {"r": 512, "k": 2048, "o": 6144, "dtype": "float16"}
    history = OperationLatencyHistory(tmp_path)
    assert history.record(
        "linear",
        parameters,
        {"block_m": 16, "implementation": "linear.a"},
        0.020,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    assert not history.record(
        "linear",
        parameters,
        {"block_m": 32, "implementation": "linear.b"},
        0.030,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    assert history.record(
        "linear",
        parameters,
        {"block_m": 64, "implementation": "linear.c"},
        0.010,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )

    reloaded = OperationLatencyHistory(tmp_path)
    best = reloaded.best(
        "linear",
        parameters,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    assert best is not None
    assert best["latency_seconds"] == 0.010
    assert best["schedule"] == {"block_m": 64, "implementation": "linear.c"}
    assert "model" not in best and "checkpoint" not in best

    profile = reloaded.profile(
        {"op-key": ("linear", parameters)},
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    assert profile.select("linear", parameters, provider="cuda", target="sm_89") == {
        "block_m": 64,
        "implementation": "linear.c",
    }


def test_operation_latency_history_is_target_and_shape_specific(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    parameters = {"r": 512, "k": 2048}
    history.record(
        "linear",
        parameters,
        {"block_m": 32},
        0.01,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    assert (
        history.best(
            "linear",
            parameters,
            provider="cuda",
            target="sm_89",
            device="NVIDIA L4",
        )
        is None
    )
    assert (
        history.best(
            "linear",
            {"r": 1024, "k": 2048},
            provider="cuda",
            target="sm_89",
            device="NVIDIA L40S",
        )
        is None
    )
    assert (
        history.best(
            "linear",
            parameters,
            provider="cuda",
            target="sm_90a",
            device="NVIDIA L40S",
        )
        is None
    )


def test_operation_latency_history_persists_json(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    history.record(
        "rms",
        {"r": 128, "c": 2048},
        {"threads": 64},
        0.001,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    payload = json.loads((tmp_path / "winners.json").read_text())
    assert payload["schema"] == "akas.operation-latency.v1"
    assert payload["entries"][0]["operation"] == "rms"


def test_tune_seeds_from_operation_winner_without_model_identity(tmp_path):
    from akas.compilation.tuning import Measurement, Workload, tune
    from akas.kernels.spec import Implementation

    choice = Implementation(
        "add",
        "linear.fake",
        "reference",
        defaults=(("tile", 16),),
        space=(("tile", (16, 32, 64)),),
        factory="kernel",
    )
    history = OperationLatencyHistory(tmp_path)
    history.record(
        "add",
        {"c": 256},
        {"tile": 32, "implementation": choice.identifier},
        0.001,
        provider="cuda",
        target="sm_89",
        device="NVIDIA L40S",
    )
    measured = []

    def measure(implementation, parameters, workload):
        measured.append(parameters.get("tile", 16))
        return Measurement({16: 4.0, 32: 0.5, 64: 1.0}[parameters["tile"]], True)

    result = tune(
        "add",
        {"c": 256},
        [Workload("another-model-workload")],
        measure,
        contract="reference",
        provider="cuda",
        target="sm_89",
        catalog=[choice],
        baseline={"implementation": choice.identifier, "tile": 64},
        budget=1,
        width=1,
        latency_history=history,
        device="NVIDIA L40S",
    )
    assert 32 in measured
    assert result.schedule["tile"] == 32
