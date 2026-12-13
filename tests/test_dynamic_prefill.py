from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from akas.compilation.compile import compile_program
from akas.compilation.efficiency import match_target
from akas.compilation.tuning import Measurement, SearchSettings, Workload, tune
from akas.execution.executor import Executor
from akas.graph import Graph
from akas.kernels.spec import Implementation
from akas.optimization.latency import OperationLatencyHistory


@dataclass
class Config:
    vocab: int = 8


def _definition(checkpoint, *, rows, chunk, **options):
    graph = Graph(contract="reference")
    graph.buffer("tokens", (rows * chunk,), "int32", role="input")
    graph.buffer("lengths", (rows,), "int32", role="input")
    graph.buffer("sampled", (rows,), "int32", role="output")
    return graph.bind_requests(
        inputs={"tokens": "tokens", "lengths": "lengths"},
        prediction="tokens" if chunk == 1 else "sampled",
    )


def test_incremental_portfolio_and_ragged_execution(tmp_path):
    device = SimpleNamespace(info={"provider": "cuda", "name": "fixture"})
    config = Config()
    options = dict(
        checkpoint=SimpleNamespace(config=config),
        definition=_definition,
        max_requests=2,
        max_context=131072,
        device=device,
        latency_history=False,
    )
    first = compile_program(
        **options, out=tmp_path / "short", dynamic_prefill={"max_chunk": 32}
    )
    assert [r["chunk"] for r in first["phases"]] == [1, 16, 32]
    program = compile_program(
        **options,
        out=tmp_path / "long",
        dynamic_prefill=True,
        reuse_from=[tmp_path / "short"],
        search_settings={"only": ["attention"]},
    )
    records = program["phases"]
    assert [r["chunk"] for r in records] == [
        1,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
    ]
    executor = Executor(
        capacity=2,
        context=131072,
        batches=SimpleNamespace(records=records),
        reset=lambda slot: None,
    )
    executor.config = config
    assert executor.prefill_geometry() == 8192
    assert executor.prefill_geometry(512) == 512
    slots = [executor.admit(), executor.admit()]
    executor.positions[slots[0]] = 137
    calls = []

    def execute(slots, sequences, chunk, *, phase=None, read=True):
        for slot, seq in zip(slots, sequences):
            calls.append((slot, int(executor.positions[slot]), chunk, len(seq)))
            executor.positions[slot] += len(seq)
        return [seq[-1] for seq in sequences]

    executor._execute_batch = execute
    assert executor.prefill(slots, [[1] * 8209, [2] * 16]) == [1, 2]
    assert calls == [(0, 137, 8192, 8192), (1, 0, 16, 16), (0, 8329, 32, 17)]
    assert executor.positions.tolist() == [8346, 16]


@pytest.mark.parametrize(
    "options",
    [
        {"max_chunk": 65},
        {"batches": [0]},
        {"batches": [2]},
        {"prefill_start": 1},
        {"unknown": 1},
    ],
)
def test_invalid_portfolio_fails_before_emission(tmp_path, options):
    with pytest.raises(ValueError, match="dynamic_prefill"):
        compile_program(
            None,
            tmp_path,
            definition=_definition,
            max_context=4096,
            max_requests=1,
            dynamic_prefill=options,
        )
    assert not list(tmp_path.iterdir())


def test_efficiency_deadline_overrides_fast_reuse(tmp_path):
    hardware = dict(provider="cuda", target="sm_89", device="test")
    signature = dict(
        operation="linear",
        parameters=dict(r=32, k=128),
        contract="reference",
        phase="prefill",
        **hardware,
    )
    row = dict(
        **signature,
        flops=500,
        peak_flops=1000,
        min_mfu=0.5,
        logical_bytes=300,
        peak_bytes=1000,
        min_mbu=0.25,
        reference="fixture",
        reference_seconds=0.75,
        min_relative=0.75,
    )
    goals = SearchSettings(efficiency=[row]).efficiency
    goal = match_target(goals, **signature)
    assert goal.report(1) == dict(
        mfu=0.5, mbu=0.3, relative=0.75, met=True, deadline_seconds=1
    )
    assert not goal.report(2)["met"]
    for change in (
        dict(device="other"),
        dict(parameters={"r": 16, "k": 128}),
        dict(phase="decode"),
    ):
        assert match_target(goals, **{**signature, **change}) is None
    with pytest.raises(ValueError):
        SearchSettings(efficiency=[dict(row, reference_seconds=float("nan"))])
    history = OperationLatencyHistory(tmp_path)
    variant = Implementation(
        "linear", "test", "reference", factory="kernel", space=(("tile", (16, 32, 64)),)
    )
    history.record(
        "linear",
        dict(r=16, k=128),
        dict(implementation=variant.identifier, tile=16),
        0.01,
        **hardware,
    )

    def measure(item, p, w):
        return Measurement({None: 5, 16: 2, 32: 1, 64: 0.9}[p.get("tile")], True)

    result = tune(
        "linear",
        signature["parameters"],
        [Workload("fixture")],
        measure,
        latency_history=history,
        contract="reference",
        phase="prefill",
        catalog=[variant],
        deadline=goal.deadline(),
        **hardware,
    )
    assert result.trials == 2 and result.schedule == {"tile": 32}
