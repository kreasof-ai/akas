"""DP/TP/EP/PP data-movement plans composed with ordinary AKAS graphs.

Communication is represented as reserved ``comm.*`` graph calls so metadata,
lifetimes, pruning, and derived phases preserve it. ``ParallelPlan`` only adds
the strategy-specific declaration helpers; binding produces one ordered
execution plan with ordinary kernels and Tensor communication calls.
"""

from dataclasses import asdict, dataclass

from akas.execution.plan import ExecutionPlan, KernelPlan
from akas.graph import Call, Graph
from tensor.runtime.communication import (
    BoundCommunication,
    BoundCommunicator,
    CommunicationPlan,
    Communicator,
    Movement,
    buffer_nbytes,
)


_COMM_PREFIX = "comm."


def is_communication(call):
    """Return whether a graph call is a runtime communication node."""
    kind = call.kind if hasattr(call, "kind") else call
    return isinstance(kind, str) and kind.startswith(_COMM_PREFIX)


def kernel_requirements(graph):
    """Compute-only kernel requirements for compilation and runtime loading."""
    return {
        call.key: (call.kind, call.parameters)
        for call in graph.calls
        if not is_communication(call)
    }


def _movement_metadata(movement):
    return asdict(movement)


def _plan_metadata(plan):
    return None if plan is None else asdict(plan)


def _movement_from_metadata(data):
    values = dict(data)
    values["group"] = tuple(values.get("group", ()))
    values["split_bytes"] = tuple(values.get("split_bytes", ()))
    return Movement(**values)


def _plan_from_metadata(data):
    return None if data is None else CommunicationPlan(**dict(data))


def _communication_parameters(movement, plan):
    return {
        "movement": _movement_metadata(movement),
        "plan": _plan_metadata(plan),
    }


@dataclass(frozen=True)
class Parallelism:
    """A rank's position in a global group; groups may be proper subgroups."""

    rank: int
    world_size: int
    group: tuple[int, ...] = ()

    def __post_init__(self):
        if type(self.rank) is not int or type(self.world_size) is not int:
            raise ValueError("parallel rank and world size must be integers")
        if self.world_size < 2 or not 0 <= self.rank < self.world_size:
            raise ValueError("parallel rank must be inside its world")
        group = self.group or tuple(range(self.world_size))
        if (
            len(group) < 2
            or len(set(group)) != len(group)
            or any(
                type(rank) is not int or not 0 <= rank < self.world_size
                for rank in group
            )
            or self.rank not in group
        ):
            raise ValueError(
                "parallel group must contain distinct ranks including self"
            )
        object.__setattr__(self, "group", tuple(group))

    @property
    def next_rank(self):
        index = self.group.index(self.rank)
        return self.group[(index + 1) % len(self.group)]

    @property
    def previous_rank(self):
        index = self.group.index(self.rank)
        return self.group[(index - 1) % len(self.group)]


@dataclass(frozen=True)
class Placement:
    """A communication call's position in a graph."""

    after: int
    movement: Movement
    buffers: tuple[str, ...]
    plan: CommunicationPlan | None = None
    label: str | None = None


class ParallelPlan:
    """A graph containing compute and communication calls for one rank."""

    def __init__(self, graph, parallelism, placements=()):
        if not isinstance(graph, Graph):
            raise TypeError("parallel plan needs an AKAS Graph")
        self.graph = graph
        self.parallelism = _check_rank(parallelism)
        for placement in sorted(placements, key=lambda item: item.after):
            if not isinstance(placement, Placement):
                raise TypeError("placements must be Placement records")
            self._insert(
                placement.after,
                placement.movement,
                placement.buffers,
                placement.plan,
                placement.label,
            )

    @property
    def placements(self):
        return tuple(
            Placement(
                index,
                _movement_from_metadata(call.parameters["movement"]),
                tuple(call.arguments),
                _plan_from_metadata(call.parameters.get("plan")),
                call.label,
            )
            for index, call in enumerate(self.graph.calls)
            if is_communication(call)
        )

    @property
    def movements(self):
        return tuple(placement.movement for placement in self.placements)

    def _insert(self, after, movement, buffers, plan, label):
        if not 0 <= after <= len(self.graph.calls):
            raise ValueError("communication placement is outside the graph")
        if not isinstance(movement, Movement):
            raise TypeError("movement must be a Tensor Movement")
        buffers = (buffers,) if isinstance(buffers, str) else tuple(buffers)
        if not buffers or any(name not in self.graph.buffers for name in buffers):
            raise ValueError("communication references an undeclared graph buffer")
        call = Call(
            _COMM_PREFIX + movement.kind,
            _communication_parameters(movement, plan),
            buffers,
            {},
            label,
        )
        calls = self.graph.take_calls()
        calls.insert(after, call)
        self.graph.replace_calls(calls)

    def with_movement(self, after, movement, buffers, *, plan=None, label=None):
        self._insert(after, movement, buffers, plan, label)
        return ParallelPlan(self.graph, self.parallelism)

    @classmethod
    def dp(cls, graph, gradients, parallelism):
        """All-reduce gradients after the graph's final compute call.

        The reduction is a sum; callers that need an average scale by the
        group size in their own graph.
        """
        plan = cls(graph, parallelism)
        gradients = (gradients,) if isinstance(gradients, str) else tuple(gradients)
        for name in gradients:
            spec = _buffer(graph, name)
            movement = Movement(
                "all_reduce",
                buffer_nbytes(spec.shape, spec.dtype),
                spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
            )
            plan = plan.with_movement(len(graph.calls), movement, name)
        return plan

    @classmethod
    def tp(cls, graph, partial, output=None, *, parallelism, mode="row", after=None):
        """Row-parallel all-reduce or column-parallel all-gather."""
        if mode not in ("row", "column", "reduce_scatter"):
            raise ValueError("TP mode must be row, column, or reduce_scatter")
        if mode in ("column", "reduce_scatter") and output is None:
            raise ValueError(f"{mode} TP needs an output buffer")
        plan = cls(graph, parallelism)
        spec = _buffer(graph, partial)
        if after is None:
            lifetime = graph.lifetimes().get(partial)
            if lifetime is None:
                raise ValueError("TP partial buffer must be produced by the graph")
            after = lifetime[0] + 1
        if mode == "row":
            movement = Movement(
                "all_reduce",
                buffer_nbytes(spec.shape, spec.dtype),
                spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
            )
            buffers = (partial,) if output is None else (partial, output)
        else:
            out = _buffer(graph, output)
            kind = "all_gather" if mode == "column" else "reduce_scatter"
            movement = Movement(
                kind,
                buffer_nbytes(spec.shape, spec.dtype),
                spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
            )
            if mode == "column":
                if (
                    out.shape[0] != spec.shape[0] * len(parallelism.group)
                    or out.dtype != spec.dtype
                ):
                    raise ValueError(
                        "all-gather output must concatenate the partial rows"
                    )
            elif out.shape[0] * len(parallelism.group) != spec.shape[0]:
                raise ValueError("reduce-scatter output must be a shard of the input")
            buffers = (partial, output)
        return plan.with_movement(after, movement, buffers, label=f"tp.{mode}")

    @classmethod
    def ep(cls, graph, tokens, output, *, split_bytes, parallelism, after=None):
        """All-to-all expert dispatch or combine over declared token buffers."""
        plan = cls(graph, parallelism)
        spec = _buffer(graph, tokens)
        _buffer(graph, output)
        if after is None:
            lifetime = graph.lifetimes().get(tokens)
            if lifetime is None:
                raise ValueError("EP token buffer must be produced by the graph")
            after = lifetime[0] + 1
        split_bytes = tuple(split_bytes)
        movement = Movement(
            "all_to_all",
            sum(split_bytes),
            spec.dtype,
            parallelism.world_size,
            group=parallelism.group,
            split_bytes=split_bytes,
        )
        return plan.with_movement(
            after, movement, (tokens, output), label="ep.all_to_all"
        )

    @classmethod
    def pp(
        cls,
        graph,
        *,
        send=None,
        receive=None,
        parallelism,
        after=None,
        send_after=None,
        receive_after=None,
    ):
        """Pipeline point-to-point movement in a ring of stages.

        When both directions are present, a single paired ``send_recv``
        movement avoids the blocking-send/blocking-recv deadlock. ``after`` (or
        ``send_after``/``receive_after``) names that exchange boundary.
        """
        if send is None and receive is None:
            raise ValueError("PP needs a send and/or receive buffer")
        plan = cls(graph, parallelism)
        if send is not None and receive is not None:
            send_spec, receive_spec = _buffer(graph, send), _buffer(graph, receive)
            if send_spec.dtype != receive_spec.dtype or buffer_nbytes(
                send_spec.shape, send_spec.dtype
            ) != buffer_nbytes(receive_spec.shape, receive_spec.dtype):
                raise ValueError("paired PP send/recv buffers must have equal storage")
            if after is None:
                if (
                    send_after is not None
                    and receive_after is not None
                    and send_after != receive_after
                ):
                    raise ValueError("paired PP send/recv needs one boundary")
                after = (
                    send_after
                    if send_after is not None
                    else receive_after
                    if receive_after is not None
                    else 0
                )
            movement = Movement(
                "send_recv",
                buffer_nbytes(send_spec.shape, send_spec.dtype),
                send_spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
                source=parallelism.previous_rank,
                destination=parallelism.next_rank,
            )
            return plan.with_movement(
                after,
                movement,
                (send, receive),
                label="pp.send_recv",
            )
        if send is not None:
            spec = _buffer(graph, send)
            if send_after is None:
                lifetime = graph.lifetimes().get(send)
                if lifetime is None:
                    raise ValueError("PP send buffer must be produced by the graph")
                send_after = lifetime[0] + 1
            return plan.with_movement(
                send_after,
                Movement(
                    "send",
                    buffer_nbytes(spec.shape, spec.dtype),
                    spec.dtype,
                    parallelism.world_size,
                    group=parallelism.group,
                    destination=parallelism.next_rank,
                ),
                send,
                label="pp.send",
            )
        spec = _buffer(graph, receive)
        return plan.with_movement(
            0 if receive_after is None else receive_after,
            Movement(
                "recv",
                buffer_nbytes(spec.shape, spec.dtype),
                spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
                source=parallelism.previous_rank,
            ),
            receive,
            label="pp.recv",
        )

    def compile(self, model, topology, candidates=None):
        """Select each communication algorithm using Tensor's compiler model."""
        from tensor.compiler.communication import select_plan

        graph = Graph.from_metadata(self.graph.metadata())
        calls = graph.take_calls()
        for index, call in enumerate(calls):
            if not is_communication(call):
                continue
            movement = _movement_from_metadata(call.parameters["movement"])
            selected = select_plan(model, topology, movement, candidates=candidates)
            calls[index] = Call(
                call.kind,
                {**call.parameters, "plan": _plan_metadata(selected)},
                call.arguments,
                call.bindings,
                call.label,
            )
        graph.replace_calls(calls)
        return ParallelPlan(graph, self.parallelism)

    def bind(self, device, kernels, buffers, communicator):
        """Bind graph kernels and communication in one ordered execution plan."""
        if set(buffers) != set(self.graph.buffers):
            raise ValueError("parallel buffer coverage mismatch")
        for name, spec in self.graph.buffers.items():
            value = buffers[name]
            if tuple(value.shape) != spec.shape or str(value.dtype) != spec.dtype:
                raise ValueError(f"incompatible parallel buffer: {name}")
        if isinstance(communicator, Communicator):
            communicator = communicator.bind(device)
        if not isinstance(communicator, BoundCommunicator):
            raise TypeError("parallel execution needs a Tensor BoundCommunicator")
        if communicator.device is not device:
            raise ValueError("communicator is bound to a different device")
        if communicator.world_size != self.parallelism.world_size:
            raise ValueError("communicator world size differs from the parallel plan")
        if communicator.rank != self.parallelism.rank:
            raise ValueError("communicator rank differs from the parallel plan")

        result = ExecutionPlan(device, labeled=True)
        emit = KernelPlan(result, kernels)
        for call in self.graph.calls:
            if is_communication(call):
                movement = _movement_from_metadata(call.parameters["movement"])
                plan = _plan_from_metadata(call.parameters.get("plan"))
                if plan is None:
                    plan = CommunicationPlan("auto", "auto")
                bound = BoundCommunication(
                    communicator,
                    movement,
                    plan,
                    tuple(buffers[name] for name in call.arguments),
                )
                result.append((plan, bound, call.label))
                continue
            emit(
                call.kind,
                call.parameters,
                *(buffers[name] for name in call.arguments),
                label=call.label,
                **{name: buffers[ref] for name, ref in call.bindings.items()},
            )
        return result


@dataclass(frozen=True)
class ParallelSpec:
    """An external DP/TP/EP/PP recipe applied to a model-produced graph.

    The model definition still owns its ordinary graph. A parallel spec only
    names existing graph buffers and inserts communication; it does not shard
    weights or rewrite compute. TP/EP/PP therefore require a graph that already
    exposes the corresponding parallel-ready buffers.
    """

    strategy: str
    parallelism: Parallelism
    buffers: tuple[str, ...] = ()
    output: str | None = None
    mode: str | None = None
    split_bytes: tuple[int, ...] = ()
    after: int | None = None
    send: str | None = None
    receive: str | None = None
    send_after: int | None = None
    receive_after: int | None = None

    def __post_init__(self):
        if self.strategy not in ("dp", "tp", "ep", "pp"):
            raise ValueError("parallel strategy must be dp, tp, ep, or pp")
        if not isinstance(self.parallelism, Parallelism):
            raise TypeError("parallel spec needs a Parallelism")
        object.__setattr__(self, "buffers", tuple(self.buffers))
        object.__setattr__(self, "split_bytes", tuple(self.split_bytes))

    @classmethod
    def dp(cls, gradients, *, parallelism):
        gradients = (gradients,) if isinstance(gradients, str) else tuple(gradients)
        return cls("dp", parallelism, buffers=gradients)

    @classmethod
    def tp(cls, partial, output=None, *, parallelism, mode="row", after=None):
        return cls(
            "tp",
            parallelism,
            buffers=(partial,),
            output=output,
            mode=mode,
            after=after,
        )

    @classmethod
    def ep(cls, tokens, output, *, split_bytes, parallelism, after=None):
        return cls(
            "ep",
            parallelism,
            buffers=(tokens,),
            output=output,
            split_bytes=tuple(split_bytes),
            after=after,
        )

    @classmethod
    def pp(
        cls,
        *,
        send=None,
        receive=None,
        parallelism,
        after=None,
        send_after=None,
        receive_after=None,
    ):
        return cls(
            "pp",
            parallelism,
            send=send,
            receive=receive,
            after=after,
            send_after=send_after,
            receive_after=receive_after,
        )

    def apply(self, graph):
        """Apply this external recipe to a graph and return a ParallelPlan."""
        if self.strategy == "dp":
            return ParallelPlan.dp(graph, self.buffers, self.parallelism)
        if self.strategy == "tp":
            return ParallelPlan.tp(
                graph,
                self.buffers[0],
                self.output,
                parallelism=self.parallelism,
                mode=self.mode or "row",
                after=self.after,
            )
        if self.strategy == "ep":
            return ParallelPlan.ep(
                graph,
                self.buffers[0],
                self.output,
                split_bytes=self.split_bytes,
                parallelism=self.parallelism,
                after=self.after,
            )
        return ParallelPlan.pp(
            graph,
            send=self.send,
            receive=self.receive,
            parallelism=self.parallelism,
            after=self.after,
            send_after=self.send_after,
            receive_after=self.receive_after,
        )

    def metadata(self):
        return asdict(self)


def _check_rank(parallelism):
    if not isinstance(parallelism, Parallelism):
        raise TypeError("parallelism must be a Parallelism")
    return parallelism


def apply_parallel(graph, parallel):
    """Apply external ParallelSpec objects or graph callables to a graph."""
    if parallel is None:
        return graph, None
    entries = parallel if isinstance(parallel, (tuple, list)) else (parallel,)
    parallelism = None
    for entry in entries:
        if isinstance(entry, ParallelSpec):
            plan = entry.apply(graph)
        elif callable(entry):
            result = entry(graph)
            if isinstance(result, Graph):
                graph = result
                continue
            if not isinstance(result, ParallelPlan):
                raise TypeError("parallel callable must return a ParallelPlan or Graph")
            plan = result
        else:
            raise TypeError("parallel must be a ParallelSpec or graph callable")
        if parallelism is None:
            parallelism = plan.parallelism
        elif plan.parallelism != parallelism:
            raise ValueError("parallel entries must share one parallelism")
        graph = plan.graph
    return graph, parallelism


def _buffer(graph, name):
    if name not in graph.buffers:
        raise ValueError(f"unknown graph buffer: {name}")
    return graph.buffers[name]


__all__ = [
    "Parallelism",
    "Placement",
    "ParallelPlan",
    "ParallelSpec",
    "is_communication",
    "kernel_requirements",
    "apply_parallel",
]
