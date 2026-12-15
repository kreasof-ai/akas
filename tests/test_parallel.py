"""DP/TP/EP/PP placements compose with ordinary AKAS graph kernels."""

from akas.graph import Graph, identity
from akas.parallel import (
    Parallelism,
    ParallelPlan,
    ParallelSpec,
    is_communication,
    kernel_requirements,
)
import numpy as np
import tensor as tx
from tensor.compiler.communication import CommunicationModel, Observation
from tensor.runtime.communication import (
    BoundCommunicator,
    CommunicationPlan,
    Communicator,
    Movement,
    Topology,
)


class FakeDevice:
    ordinal = 0


class FakeBuffer:
    def __init__(self, name, shape, dtype="float32"):
        self.name = name
        self.shape = tuple(shape)
        self.dtype = dtype
        self.nbytes = 4
        for extent in shape:
            self.nbytes *= extent


class FakeBound:
    def __init__(self, log, arguments):
        self.log = log
        self.arguments = arguments
        self.executable = object()

    def launch(self):
        self.log.append(("kernel", self.arguments))


class FakeKernel:
    def __init__(self, log):
        self.log = log
        self.manifest = {"arguments": [{"name": "x"}, {"name": "out"}]}

    def bind(self, *arguments):
        return FakeBound(self.log, arguments)


class FakeCommunicator(Communicator):
    def __init__(self, rank=0, world_size=2, log=None):
        super().__init__(rank, world_size)
        self.log = log if log is not None else []

    def bind(self, device):
        return FakeBoundCommunicator(self, device)


class FakeBoundCommunicator(BoundCommunicator):
    def all_reduce(self, buffer, out=None, *, op="sum"):
        self.communicator.log.append(
            (
                "all_reduce",
                getattr(buffer, "name", "buffer"),
                out.name if out is not None and hasattr(out, "name") else None,
            )
        )

    def all_gather(self, buffer, out):
        self.communicator.log.append(
            (
                "all_gather",
                getattr(buffer, "name", "buffer"),
                getattr(out, "name", "buffer"),
            )
        )

    def reduce_scatter(self, buffer, out):
        self.communicator.log.append(
            (
                "reduce_scatter",
                getattr(buffer, "name", "buffer"),
                getattr(out, "name", "buffer"),
            )
        )

    def all_to_all(self, buffer, out, *, split_bytes=()):
        self.communicator.log.append(
            (
                "all_to_all",
                getattr(buffer, "name", "buffer"),
                getattr(out, "name", "buffer"),
                split_bytes,
            )
        )

    def send(self, buffer, destination):
        self.communicator.log.append(
            ("send", getattr(buffer, "name", "buffer"), destination)
        )

    def recv(self, buffer, source):
        self.communicator.log.append(
            ("recv", getattr(buffer, "name", "buffer"), source)
        )

    def send_recv(self, send, recv, *, source, destination):
        self.communicator.log.append(
            (
                "send_recv",
                getattr(send, "name", "buffer"),
                getattr(recv, "name", "buffer"),
                source,
                destination,
            )
        )


def graph_fixture():
    graph = Graph(contract="parallel-test")
    graph.buffer("x", (4,), "float32", role="input")
    graph.buffer("partial", (4,), "float32")
    graph.buffer("joined", (8,), "float32")
    graph.buffer("tokens", (8,), "float32")
    graph.buffer("recv", (4,), "float32", role="input")
    graph.buffer("out", (4,), "float32", role="output")
    graph("produce", {}, "x", "partial")
    graph("consume", {}, "partial", "out")
    return graph


def kernels(log):
    return {
        identity("produce", {}): FakeKernel(log),
        identity("consume", {}): FakeKernel(log),
    }


def test_tp_inserts_communication_between_graph_kernels():
    graph = graph_fixture()
    log = []
    plan = ParallelPlan.tp(
        graph,
        "partial",
        parallelism=Parallelism(0, 2),
        mode="row",
    )
    buffers = {
        name: FakeBuffer(name, spec.shape, spec.dtype)
        for name, spec in graph.buffers.items()
    }
    execution = plan.bind(
        FakeDevice(), kernels(log), buffers, FakeCommunicator(log=log)
    )
    execution.submit()
    assert [entry[0] for entry in log] == ["kernel", "all_reduce", "kernel"]
    assert log[1][1] == "partial"
    assert log[2][0] == "kernel"


def test_tp_column_uses_declared_gather_output():
    graph = graph_fixture()
    plan = ParallelPlan.tp(
        graph,
        "partial",
        "joined",
        parallelism=Parallelism(1, 2),
        mode="column",
    )
    assert plan.movements[0].kind == "all_gather"
    assert plan.placements[0].buffers == ("partial", "joined")
    assert plan.placements[0].after == 1


def test_communication_is_preserved_in_graph_metadata_but_not_kernel_requirements():
    import json

    graph = graph_fixture()
    ParallelPlan.tp(
        graph,
        "partial",
        parallelism=Parallelism(0, 2),
        mode="row",
    )
    restored = Graph.from_metadata(json.loads(json.dumps(graph.metadata())))
    assert [call.kind for call in restored.calls] == [
        "produce",
        "comm.all_reduce",
        "consume",
    ]
    assert is_communication(restored.calls[1])
    assert set(kernel_requirements(restored)) == {
        identity("produce", {}),
        identity("consume", {}),
    }
    assert restored.lifetimes()["partial"] == (0, 2)


def test_dp_ep_and_pp_map_their_own_movements():
    import json

    parallelism = Parallelism(1, 4)
    dp_graph = graph_fixture()
    dp = ParallelPlan.dp(dp_graph, "partial", parallelism)
    assert [p.movement.kind for p in dp.placements] == ["all_reduce"]
    assert dp.placements[0].after == len(dp_graph.calls) - 1

    ep_graph = graph_fixture()
    ep = ParallelPlan.ep(
        ep_graph,
        "partial",
        "tokens",
        split_bytes=(8, 8),
        parallelism=parallelism,
    )
    assert ep.movements[0].kind == "all_to_all"
    assert ep.movements[0].split_bytes == (8, 8)
    restored = Graph.from_metadata(json.loads(json.dumps(ep_graph.metadata())))
    assert ParallelPlan(restored, parallelism).movements[0].split_bytes == (8, 8)

    pp_graph = graph_fixture()
    pp = ParallelPlan.pp(
        pp_graph,
        send="partial",
        receive="recv",
        parallelism=parallelism,
    )
    assert [
        (p.movement.kind, p.movement.source, p.movement.destination)
        for p in pp.placements
    ] == [("send_recv", 0, 2)]
    assert pp.placements[0].buffers == ("partial", "recv")


def test_bind_accepts_real_tensor_buffers():
    graph = graph_fixture()
    log = []
    plan = ParallelPlan.tp(
        graph,
        "partial",
        parallelism=Parallelism(0, 2),
        mode="row",
    )
    with tx.Device(provider="cpu") as device:
        buffers = {
            name: device.from_numpy(np.zeros(spec.shape, dtype=spec.dtype))
            for name, spec in graph.buffers.items()
        }
        execution = plan.bind(device, kernels(log), buffers, FakeCommunicator(log=log))
        assert len(execution) == 3


def test_compile_plan_keeps_communication_out_of_kernel_requirements():
    from akas.compilation.compile import plan as compile_plan

    graph = Graph(contract="parallel-test")
    graph.buffer("x", (4,), "float32", role="input")
    graph.buffer("out", (4,), "float32", role="output")
    ParallelPlan.pp(
        graph,
        receive="x",
        parallelism=Parallelism(0, 2),
        receive_after=0,
    )
    bundle = compile_plan(graph, provider="cpu", target="cpu")
    assert [call["kind"] for call in bundle.manifest["forward"]["calls"]] == [
        "comm.recv"
    ]
    assert tuple(bundle.kernels) == ()


def test_communication_survives_metadata_and_kernel_requirements():
    graph = graph_fixture()
    ParallelPlan.tp(
        graph,
        "partial",
        parallelism=Parallelism(0, 2),
        mode="row",
    )
    restored = Graph.from_metadata(graph.metadata())
    assert [call.kind for call in restored.calls] == [
        "produce",
        "comm.all_reduce",
        "consume",
    ]
    assert is_communication(restored.calls[1])
    assert set(kernel_requirements(restored)) == {
        identity("produce", {}),
        identity("consume", {}),
    }
    assert restored.lifetimes()["partial"] == (0, 2)


def test_forward_binds_communication_from_compiled_manifest(monkeypatch):
    from akas.execution.forward import Forward

    graph = graph_fixture()
    ParallelPlan.tp(
        graph,
        "partial",
        parallelism=Parallelism(0, 2),
        mode="row",
    )
    manifest = {
        "schema": "akas.forward.v1",
        "forward": graph.metadata(),
        "kernels": {},
        "allocations": [["partial"]],
    }
    log = []
    monkeypatch.setattr(
        "akas.execution.forward.load_kernels",
        lambda *args, **kwargs: kernels(log),
    )
    with tx.Device(provider="cpu") as device:
        x = device.from_numpy(np.zeros((4,), dtype=np.float32))
        out = device.empty(4, "float32")
        recv = device.empty(4, "float32")
        forward = Forward(
            ".",
            device,
            {"x": x, "out": out, "recv": recv},
            manifest=manifest,
            graphs=False,
            kernel_cache={},
            communicator=FakeCommunicator(log=log),
        )
        try:
            assert forward.graph is None
            forward.run()
            assert [entry[0] for entry in log] == [
                "kernel",
                "all_reduce",
                "kernel",
            ]
        finally:
            forward.close()


def test_compile_uses_tensor_communication_model_without_binding_kernels():
    graph = graph_fixture()
    topology = Topology.full(2, bandwidth_gbps=900, latency_us=1.0)
    memory = CommunicationPlan("mscclpp", "memory", channels=2)
    switch = CommunicationPlan("mscclpp", "switch", channels=8)
    observations = []
    for size in (16, 32, 64):
        movement = Movement("all_reduce", size, "float32", 2)
        observations.extend(
            [
                Observation(topology, movement, memory, 20e-6 + size / 100e9),
                Observation(topology, movement, switch, 60e-6 + size / 400e9),
            ]
        )
    model = CommunicationModel(observations)
    plan = ParallelPlan.tp(
        graph,
        "partial",
        parallelism=Parallelism(0, 2),
        mode="row",
    )
    compiled = plan.compile(model, topology)
    assert compiled.placements[0].plan.algorithm == "memory"
    assert compiled.placements[0].plan.predicted_seconds > 0
    assert compiled.placements[0].buffers == ("partial",)


def test_parallel_spec_applies_without_model_definition_changes():
    graph = graph_fixture()
    plan = ParallelSpec.tp("partial", parallelism=Parallelism(0, 2), mode="row").apply(
        graph
    )
    assert [call.kind for call in plan.graph.calls] == [
        "produce",
        "comm.all_reduce",
        "consume",
    ]
    assert plan.placements[0].buffers == ("partial",)


def test_compile_program_accepts_external_parallel_spec(tmp_path):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from akas.compilation.compile import compile_program
    from akas.models.definition import Composition

    @dataclass(frozen=True)
    class Config:
        vocab: int = 8

    def definition(checkpoint, **kwargs):
        graph = Graph(contract="parallel-test")
        graph.buffer("x", (4,), "float32", role="input")
        graph.buffer("out", (4,), "float32", role="output")
        graph.bind_requests(inputs={"tokens": "x"}, prediction="out")
        return Composition(graph)

    checkpoint = SimpleNamespace(config=Config())
    manifest = compile_program(
        checkpoint,
        tmp_path,
        definition=definition,
        geometries=[(1, 4)],
        max_requests=1,
        max_context=4,
        search=False,
        parallel=ParallelSpec.dp("out", parallelism=Parallelism(0, 2)),
    )
    expected = {"rank": 0, "world_size": 2, "group": (0, 1)}
    assert manifest["parallelism"] == expected
    assert manifest["phases"][0]["parallelism"] == expected
    import json

    forward = json.loads((tmp_path / manifest["phases"][0]["path"]).read_text())[
        "forward"
    ]
    assert [call["kind"] for call in forward["calls"]] == ["comm.all_reduce"]
