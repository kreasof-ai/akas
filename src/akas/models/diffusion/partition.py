"""Split a static decoder graph at activation boundaries.

The image VAEs have a wide final decoder stage.  At 2048 pixels the full
activation graph does not fit in device memory even though each individual
block does.  This module partitions the already-built graph without changing
its arithmetic; boundary tensors become graph inputs and outputs.
"""

from __future__ import annotations

from akas.graph import Graph
from akas.ops.planning import graph_outputs


def _writes(graph, call):
    outputs = graph_outputs(call, contract=graph.contract)
    if outputs is None:
        outputs = call.arguments[-1:] if call.arguments else ()
    return tuple(outputs)


def _owner(graph, name):
    while graph.buffers[name].alias_of is not None:
        name = graph.buffers[name].alias_of
    return name


def _role_buffers(graph, names):
    roots = set()
    for name in names:
        if graph.buffers[name].role != "weight":
            roots.add(_owner(graph, name))
    return roots


def partition_graph(graph, cuts):
    """Return sequential graph parts connected by named storage roots.

    ``cuts`` names activations produced at block boundaries.  Each part's
    metadata dictionary describes the root inputs it needs, the root outputs
    it produces for later parts, and which inputs can be released afterwards.
    """
    producer = {}
    writes = []
    uses = []
    for index, call in enumerate(graph.calls):
        written = _writes(graph, call)
        writes.append(written)
        for name in written:
            producer[_owner(graph, name)] = index
        reads = tuple(call.arguments) + tuple(call.bindings.values())
        uses.append(_role_buffers(graph, reads))

    indexed_cuts = []
    for name in cuts:
        if name not in graph.buffers:
            raise ValueError(f"unknown partition boundary: {name}")
        root = _owner(graph, name)
        if root not in producer:
            raise ValueError(f"partition boundary has no producer: {name}")
        indexed_cuts.append((producer[root], root))
    ends = []
    for index, _ in sorted(set(indexed_cuts)):
        if not ends or index > ends[-1]:
            ends.append(index)
    if not ends or ends[-1] != len(graph.calls) - 1:
        ends.append(len(graph.calls) - 1)

    ranges = []
    start = 0
    for end in ends:
        if start <= end:
            ranges.append((start, end))
            start = end + 1
    if not ranges:
        raise ValueError("cannot partition an empty graph")

    original_outputs = {
        _owner(graph, name)
        for name, spec in graph.buffers.items()
        if spec.role == "output"
    }
    weight_roots = {
        _owner(graph, name)
        for name, spec in graph.buffers.items()
        if spec.role == "weight"
    }
    produced = []
    consumed = []
    for start, end in ranges:
        produced.append(
            {
                _owner(graph, name)
                for index in range(start, end + 1)
                for name in writes[index]
            }
        )
        consumed.append(set().union(*(uses[index] for index in range(start, end + 1))))

    inputs = []
    outputs = []
    for index, (start, end) in enumerate(ranges):
        external = consumed[index] - produced[index] - weight_roots
        future = set(original_outputs)
        for later in range(index + 1, len(ranges)):
            future.update(consumed[later] - produced[later] - weight_roots)
        inputs.append(external)
        outputs.append(produced[index] & future)

    parts = []
    for index, (start, end) in enumerate(ranges):
        part = _subgraph(
            graph,
            start,
            end,
            inputs[index],
            outputs[index],
            weight_roots,
        )
        parts.append(
            {
                "graph": part,
                "inputs": tuple(sorted(inputs[index])),
                "outputs": tuple(sorted(outputs[index])),
            }
        )

    last_use = {
        name: index for index, part in enumerate(parts) for name in part["outputs"]
    }
    for index, part in enumerate(parts):
        for name in part["inputs"]:
            last_use[name] = max(last_use.get(name, index), index)
    for index, part in enumerate(parts):
        release = {name for name in part["inputs"] if last_use[name] == index}
        release.update(
            name
            for name in part["outputs"]
            if last_use.get(name, index) == index and name not in original_outputs
        )
        part["release"] = tuple(sorted(release))
    return parts


def _subgraph(graph, start, end, inputs, outputs, weight_roots):
    needed = set(inputs) | set(outputs)
    for index in range(start, end + 1):
        call = graph.calls[index]
        needed.update(call.arguments)
        needed.update(call.bindings.values())
    # Include the complete alias chain of every view used by the part.
    for name in tuple(needed):
        base = graph.buffers[name].alias_of
        while base is not None:
            needed.add(base)
            base = graph.buffers[base].alias_of

    result = Graph(contract=graph.contract, phase=graph.phase)
    for name, spec in graph.buffers.items():
        if name not in needed:
            continue
        root = _owner(graph, name)
        if root in weight_roots:
            role = "weight"
        elif root in inputs:
            role = "input"
        elif root in outputs:
            role = "output"
        else:
            role = "scratch"
        result.buffer(
            name,
            spec.shape,
            spec.dtype,
            role=role,
            alias_of=spec.alias_of,
        )
    for index in range(start, end + 1):
        call = graph.calls[index]
        result(
            call.kind,
            call.parameters,
            *call.arguments,
            label=call.label,
            **call.bindings,
        )
    result.diffusion_sources = getattr(graph, "diffusion_sources", ())
    result.diffusion_cuts = ()
    return result


def compile_vae(graph, out, *, provider="cuda", target="sm_89", search=False, split):
    """Compile a full VAE or memory-bounded parts and return part metadata."""
    from pathlib import Path

    from akas.compilation.compile import produce
    from akas.models.diffusion.runtime import api as runtime_api

    save_derived = runtime_api().save_derived

    out = Path(out)
    if not split:
        produce(graph, out / "vae", provider=provider, target=target, search=search)
        save_derived(out / "vae", graph)
        return None
    parts = []
    for index, part in enumerate(partition_graph(graph, graph.diffusion_cuts)):
        directory = out / "vae_parts" / f"vae_part_{index:02d}"
        produce(
            part["graph"],
            directory,
            provider=provider,
            target=target,
            search=search,
        )
        save_derived(directory, part["graph"])
        parts.append(
            {
                "path": str(directory.relative_to(out)),
                "inputs": list(part["inputs"]),
                "outputs": list(part["outputs"]),
                "release": list(part["release"]),
            }
        )
    return parts


def api():
    from types import SimpleNamespace

    return SimpleNamespace(compile_vae=compile_vae)
