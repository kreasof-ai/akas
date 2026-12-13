"""Phase geometry and graph derivation independent of model family."""

from dataclasses import dataclass


_CHUNKS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


def prefill_portfolio(options, *, max_requests, max_context):
    """Build incremental query buckets independently of the live KV length."""
    if options is True:
        options = {}
    if not isinstance(options, dict) or options.keys() - {
        "batches",
        "max_chunk",
        "prefill_start",
    }:
        raise ValueError("invalid dynamic_prefill options")
    batches = options.get("batches", (1,))
    limit = options.get("max_chunk", _CHUNKS[-1])
    start = options.get("prefill_start", False)
    if (
        not isinstance(batches, (list, tuple))
        or not batches
        or any(type(b) is not int or not 1 <= b <= max_requests for b in batches)
        or type(limit) is not int
        or limit not in _CHUNKS
        or type(start) is not bool
    ):
        raise ValueError("invalid dynamic_prefill geometry")
    batches = sorted(set(batches))
    result = [(b, 1) for b in batches]
    for chunk in _CHUNKS:
        if chunk > min(max_context, limit):
            break
        for batch in batches:
            result.append((batch, chunk))
            if start:
                result.append((batch, chunk, "prefill_start"))
    return result


@dataclass(frozen=True)
class Phase:
    name: str
    chunk: int
    filename: str


def token_phases(prefill_chunk):
    if type(prefill_chunk) is not int or prefill_chunk < 1:
        raise ValueError("prefill chunk must be a positive integer")
    phases = []
    if prefill_chunk > 1:
        phases.append(Phase("prefill", prefill_chunk, "prefill.json"))
    phases.append(Phase("decode", 1, "forward.json"))
    return tuple(phases)


def graphs(definition, config, phases, options):
    for phase in phases:
        graph = definition(
            config, **options, **({"chunk": phase.chunk} if phase.chunk > 1 else {})
        )
        graph.phase = phase.name
        yield phase, graph


def round_controls(*, slots, window, width, dtype="bfloat16"):
    """Declare device controls between proposal, verification, and repair phases."""
    from akas.graph import Graph

    graph = Graph(contract="speculation", phase="round")
    control = graph.buffer("control", (slots, 5), "int32", role="input")
    result = graph.buffer("result", (slots, window + 2), "int32", role="output")
    fields = {}
    for phase, tokens, heads in (
        ("verify", slots * window, slots * window),
        ("draft", slots, slots),
        ("repair", slots * window, slots),
    ):
        for name, count in (
            ("mapping", slots),
            ("positions", slots),
            ("lengths", slots),
            ("tokens", tokens),
            ("head_positions", heads),
            ("head_active", heads),
            ("predicted", heads),
        ):
            fields[phase + "." + name] = graph.buffer(
                phase + "." + name, (count,), "int32", role="input"
            )
        if phase != "verify":
            fields[phase + ".mode"] = graph.buffer(
                phase + ".mode", (1,), "int32", role="input"
            )
    for phase in ("verify", "repair"):
        fields[phase + ".hidden"] = graph.buffer(
            phase + ".hidden", (slots * window, width), dtype, role="input"
        )

    def inputs(phase, *names):
        return [fields[phase + "." + name] for name in names]

    common = dict(slots=slots, window=window)
    names = (
        "mapping",
        "positions",
        "lengths",
        "tokens",
        "head_positions",
        "head_active",
    )
    graph("spec_setup", common, control, *inputs("verify", *names), label="setup")
    for depth in range(1, window - 1):
        graph(
            "spec_draft",
            dict(common, depth=depth),
            control,
            fields["verify.tokens"],
            *inputs("draft", *names, "mode"),
            label=f"draft.{depth}",
        )
        graph(
            "spec_proposal",
            dict(common, depth=depth),
            fields["draft.predicted"],
            fields["verify.tokens"],
            label=f"proposal.{depth}",
        )
    graph(
        "spec_accept",
        common,
        control,
        *inputs("verify", "tokens", "predicted", "lengths"),
        result,
        label="accept",
    )
    graph(
        "spec_repair",
        dict(common, width=width),
        control,
        result,
        fields["verify.hidden"],
        fields["repair.hidden"],
        *inputs("repair", *names, "mode"),
        label="repair",
    )
    graph("spec_result", common, fields["repair.predicted"], result, label="result")
    used = {name for call in graph.calls for name in call.arguments}
    graph.retain_buffers(used)
    return graph
