"""Compiler-free loading and ownership for composed forward bundles."""

from pathlib import Path
from akas.artifacts.read import load_kernels, read_forward
from akas.graph import Graph
from akas.execution.plan import ExecutionPlan
from akas.execution.plan import bind_graph
from akas.execution.workspace import release
from akas.execution.workspace import Workspace
from akas.parallel import (
    Parallelism,
    ParallelPlan,
    is_communication,
    kernel_requirements,
)
from akas.profiling import graph_launch


class Forward:
    def __init__(
        self,
        directory,
        device,
        buffers,
        *,
        filename="forward.json",
        graphs=False,
        scratch_pool=None,
        kernel_cache=None,
        manifest=None,
        allocate_io=False,
        communicator=None,
        parallelism=None,
    ):
        self.device, self.closed = device, False
        self.owns_kernels = kernel_cache is None
        self.owned, self.kernels, self.graph = [], {}, None
        self._segment_graphs = {}
        self.workspace = None
        if manifest is None:
            manifest = read_forward(Path(directory) / filename)
        if manifest.get("schema") != "akas.forward.v1":
            raise ValueError("unsupported forward bundle")
        self.definition = Graph.from_metadata(manifest["forward"])
        self.buffers = dict(buffers)
        try:
            self.workspace = Workspace(
                self.definition,
                device,
                buffers,
                manifest.get("allocations"),
                scratch_pool=scratch_pool,
                allocate_io=allocate_io,
            )
            self.buffers = self.workspace.buffers
            self.owned = self.workspace.owned
            self.kernels = load_kernels(
                device,
                directory,
                manifest["kernels"],
                requirements=kernel_requirements(self.definition),
                cache=kernel_cache,
            )
            has_communication = any(
                is_communication(call) for call in self.definition.calls
            )
            if has_communication:
                if communicator is None:
                    raise ValueError(
                        "forward contains communication; pass a communicator"
                    )
                if parallelism is None:
                    rank = getattr(communicator, "rank", None)
                    if rank is None:
                        raise ValueError(
                            "local-group communicators require explicit parallelism"
                        )
                    parallelism = Parallelism(
                        rank, communicator.world_size
                    )
                self.plan = ParallelPlan(
                    self.definition, parallelism
                ).bind(device, self.kernels, self.buffers, communicator)
                # Capture cannot currently represent host-submitted communication.
                self.graph = None
            else:
                self.plan = bind_graph(
                    self.definition, device, self.kernels, self.buffers
                )
                if graphs or getattr(device, "info", {}).get("provider") == "webgpu":
                    self.graph = self.plan.capture(
                        resources=tuple(self.buffers.values())
                        + tuple(self.kernels.values()),
                        **self._dispatch_options(manifest),
                    )
            self._capture_resources = tuple(self.buffers.values()) + tuple(
                self.kernels.values()
            )
        except BaseException:
            self.close()
            raise

    def _dispatch_options(self, manifest):
        dispatch = manifest.get("dispatch")
        if dispatch is None:
            return {}
        if (
            not isinstance(dispatch, dict)
            or set(dispatch) != {"version", "queues"}
            or type(dispatch["version"]) is not int
            or dispatch["version"] != 1
            or type(dispatch["queues"]) is not int
            or not 2 <= dispatch["queues"] <= 8
            or manifest.get("provider") != "hip"
        ):
            raise ValueError("invalid HIP dispatch plan")
        from akas.ops.planning import dispatch_writes

        writes = [
            None if names is None else tuple(self.buffers[name] for name in names)
            for names in dispatch_writes(self.definition)
        ]
        return {"writes": writes, "queues": dispatch["queues"]}

    def run(self):
        if self.closed:
            raise RuntimeError("forward is closed")
        if self.graph is None:
            self.plan.submit()
        else:
            graph_launch(self.graph)

    def submit_scheduled(self, callbacks, *, prepare=None):
        """Run the plan, waiting/prefetching at selected call boundaries.

        CUDA graph segments are all captured before the first replay. This
        preserves cross-graph dependencies for kernels that use grid-wide or
        programmatic synchronization while still allowing host-driven prefetch.
        """
        points = sorted(set([0, len(self.plan), *callbacks]))
        if self.graph is not None:
            key = tuple(points)
            graphs = self._segment_graphs.get(key)
            if graphs is None:
                ranges = list(zip(points, points[1:]))
                graphs = [
                    ExecutionPlan(
                        self.device, self.plan[start:end], labeled=True
                    ).capture(resources=self._capture_resources)
                    for start, end in ranges
                ]
                self._segment_graphs[key] = graphs
            if prepare is not None:
                prepare()
            for start, graph in zip(points, graphs):
                callback = callbacks.get(start)
                if callback is not None:
                    callback(start)
                graph_launch(graph)
            return

        if prepare is not None:
            prepare()

        def before(index):
            callback = callbacks.get(index)
            if callback is not None:
                callback(index)

        from akas.tensor.executor import submit

        submit(self.device, self.plan, before_launch=before)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for graphs in self._segment_graphs.values():
            for graph in graphs:
                graph.close()
        self._segment_graphs.clear()
        release(
            graphs=(self.graph,),
            kernels=self.kernels.values() if self.owns_kernels else (),
        )
        if self.workspace is not None:
            self.workspace.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
