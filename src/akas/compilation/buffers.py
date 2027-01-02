"""Reuse scratch allocations whose operation lifetimes do not overlap."""


def _queue_lifetimes(graph, queues):
    from akas.ops.planning import dispatch_writes
    from tensor.runtime.dependencies import storage_plan

    bindings = [
        {graph.storage_owner(n) for n in (*call.arguments, *call.bindings.values())}
        for call in graph.calls
    ]
    outputs = [
        None if names is None else {graph.storage_owner(n) for n in names}
        for names in dispatch_writes(graph)
    ]
    return storage_plan(bindings, outputs, width=queues).lifetimes(bindings)


def scratch_slots(forward, *, queues=1):
    """Return buffer-name groups, with identical shapes and disjoint lifetimes.

    Only scratch is eligible. Inputs, weights, outputs and persistent state keep
    their ownership, including when two forward plans share the same state.
    A buffer stays live through its last call, so an input cannot alias that
    call's output. For concurrent dispatch require both serial disjointness
    and a completion path between all uses in the unaliased queue plan.
    Physical dependencies are still checked with the final addresses.
    """
    if type(queues) is not int or queues < 1:
        raise ValueError("expected a positive queue count")
    uses = forward.lifetimes()
    concurrent = queues != 1
    if concurrent:
        lifetimes = _queue_lifetimes(forward, queues)
        exposed = {forward.storage_owner(n) for n in forward.exposed_buffers()}
    groups, ends = [], []
    scratch = sorted(
        (
            name
            for name, spec in forward.buffers.items()
            if spec.role == "scratch" and spec.alias_of is None
        ),
        key=lambda name: uses.get(name, (-1, -1))[0],
    )
    for name in scratch:
        spec = forward.buffers[name]
        begin, end = uses.get(name, (-1, -1))
        for slot, names in enumerate(groups):
            previous = forward.buffers[names[0]]
            if ends[slot] < begin and (previous.shape, previous.dtype) == (
                spec.shape,
                spec.dtype,
            ):
                if concurrent and (
                    name in exposed
                    or names[-1] in exposed
                    or name not in lifetimes
                    or names[-1] not in lifetimes
                    or not lifetimes[names[-1]].precedes(lifetimes[name])
                ):
                    continue
                names.append(name)
                ends[slot] = end
                break
        else:
            groups.append([name])
            ends.append(end)
    return groups
