"""Attribute short-context decode regressions with fixed full-phase HIP graphs."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path

import pytest


def _groups(parent, wave):
    """Factor the frozen wave rewrite into residual, paired FFN and other calls."""
    from akas.graph import Graph

    assert parent["allocations"] == wave["allocations"]
    before, after = (Graph.from_metadata(d["forward"]) for d in (parent, wave))
    assert before.buffers == after.buffers and before.request == after.request
    groups = {}
    for i, (a, b) in enumerate(zip(before.calls, after.calls, strict=True)):
        if a == b:
            assert parent["kernels"][a.key] == wave["kernels"][b.key]
            continue
        assert wave["pipeline_sources"][b.key] == a.key
        assert a.arguments == b.arguments and not a.bindings and not b.bindings
        assert a.label == b.label and b.kind == "wave_" + a.kind
        assert a.parameters.items() <= b.parameters.items()
        if a.kind == "ffn":
            group = "ffn"
        elif a.kind == "linear_add" and a.parameters["k"] == a.parameters["o"]:
            group = "residual"
        else:
            assert a.kind in ("linear", "linear_add")
            group = "other"
        groups[i] = dict(group=group, original=a.key, replacement=b.key)
    return groups


def _variants(groups):
    from itertools import combinations

    labels = sorted({g["group"] for g in groups.values()})
    return {
        "+".join(subset) or "parent": [
            i for i, entry in groups.items() if entry["group"] in subset
        ]
        for size in range(len(labels) + 1)
        for subset in combinations(labels, size)
    }


def test_short_decode_ablation_groups():
    from akas.graph import Graph

    source = Graph(contract="reference", phase="decode")
    target = Graph(contract="reference", phase="decode")
    for graph in (source, target):
        for n in ("x", "w", "out"):
            graph.buffer(n, (4,), "float32")
        graph("rms", {}, "x", "w", "out")
        for kind in ("linear", "linear_add", "ffn"):
            name = ("wave_" if graph is target else "") + kind
            graph(name, dict(k=4, o=4), "x", "w", "out")
    old, new = [
        dict(forward=g.metadata(), kernels={g.calls[0].key: {}}, allocations=[])
        for g in (source, target)
    ]
    new["pipeline_sources"] = {
        b.key: a.key for a, b in zip(source.calls, target.calls, strict=True)
    }
    combos = _variants(_groups(old, new))
    assert len(combos) == 8 and combos["parent"] == []
    assert combos["ffn+other+residual"] == [1, 2, 3]
    assert combos["residual"] == [2] and combos["ffn"] == [3]
    new["forward"]["calls"][1]["arguments"] = ("w", "x", "out")
    with pytest.raises(AssertionError):
        _groups(old, new)


def _captures(stack, forward, bundle, data, groups, variants):
    from akas.artifacts.read import artifact_path
    from akas.execution.plan import ExecutionPlan

    device = forward.device
    kernels, replacements, graphs = {}, {}, {}
    for i, change in groups.items():
        call = forward.definition.calls[i]
        assert call.key == change["original"]
        key = change["replacement"]
        if key not in kernels:
            path = artifact_path(bundle, data["kernels"][key])
            kernels[key] = stack.enter_context(device.load(path))
        entry = ExecutionPlan(device, labeled=True)
        entry.bind(
            kernels[key], [forward.buffers[n] for n in call.arguments], label=call.label
        )
        replacements[i] = entry[0]
    resources = (
        *forward.buffers.values(),
        *forward.kernels.values(),
        *kernels.values(),
    )
    for name, indices in variants.items():
        plan = ExecutionPlan(device, forward.plan, labeled=True)
        for i in indices:
            plan[i] = replacements[i]
        graphs[name] = stack.enter_context(plan.capture(resources=resources))
    return graphs


def _stream_ids(root, run_id, qualification, program, workload):
    """Load the actual greedy output IDs from a sealed matching streaming run."""
    import json
    from akas.benchmarking.history import load_record
    from akas.benchmarking.provenance import digest

    record = load_record(root, run_id)
    meta = record["metadata"]
    assert record["status"] == "passed" and record["completed_at"]
    assert meta["protocol"] == "client-stream-burst-v1"
    assert meta["model_throughput_qualified"]
    assert meta["qualification_run_id"] == qualification
    assert meta["program_sha256"] == program
    (item,) = [a for a in record["artifacts"] if a["path"].endswith("streaming.json")]
    path = root / "runs" / run_id / item["path"]
    assert digest(path) == item["sha256"]
    raw = json.loads(path.read_text())
    assert raw["status"] == "passed"
    result = {}
    for case, prefix in zip(raw["cases"], workload["prefix_tokens"], strict=True):
        assert case["batch"] == 1 and case["prefix"] == prefix
        assert case["status"] == "passed" and case["deterministic"]
        (ids,) = case["output_ids"]
        assert len(ids) == workload["output_tokens"]
        result[prefix] = ids
    return result


def _replays(frame, graphs, expected, prefix, row, condition, *, ids=None):
    """Restore all request state, including KV, before every measured interval."""
    import numpy as np
    from tensor.compiler.tuning import measure

    device = frame.forward.device
    buffers = frame.buffers
    assert buffers["positions"].to_numpy().item() == prefix
    assert expected.size == buffers["logits"].shape[0] and np.isfinite(expected).all()
    steps = 1 if ids is None else len(ids) - 1
    samples = 9 if ids is None else 3
    if ids is None:
        row["reference_sha256"] = sha256(expected.tobytes()).hexdigest()
        row["token"] = int(expected.argmax())
    else:
        assert (
            ids[1] == int(expected.argmax())
            and ids[0] == buffers["tokens"].to_numpy().item()
        )
        row.update(output_ids=ids, token=ids[-1])
    responses = []
    with ExitStack() as stack:
        saved = {}
        for name, spec in frame.forward.definition.buffers.items():
            if spec.role not in ("state", "input") or spec.alias_of is not None:
                continue
            buf = buffers[name]
            tmp = device.empty(buf.shape, buf.dtype)
            stack.callback(tmp.release)
            saved[name] = tmp.copy_from(buf)
        row["restored_bytes"] = sum(b.nbytes for b in saved.values())
        checks = 0

        def restore():
            for name, tmp in saved.items():
                buffers[name].copy_from(tmp)

        def check():
            nonlocal checks
            logits = buffers["logits"].to_numpy()
            if ids is None:
                assert logits.tobytes() == expected.tobytes()
            else:
                assert [int(token.item()) for token in responses] == ids[1:]
                responses.clear()
                assert np.isfinite(logits).all() and int(logits.argmax()) == ids[-1]
                final = sha256(logits.tobytes()).hexdigest()
                # Parent is first; all remaining intervals must reproduce it.
                assert row.setdefault("final_logits_sha256", final) == final
            assert buffers["positions"].to_numpy().item() == prefix + steps
            assert buffers["sampled"].to_numpy().item() == row["token"]
            assert buffers["tokens"].to_numpy().item() == row["token"]
            checks += 1

        def prepare():
            if checks < launches:
                check()
            restore()
            condition()

        # In sustained mode include one sampled-token readback per step,
        # matching greedy feedback. Keep verification, state restoration
        # and cache conditioning outside Tensor's completed-call intervals.
        launches = 0
        order = tuple(graphs)
        for names in (order, order[::-1]):
            for name in names:

                def reset():
                    nonlocal launches
                    prepare()
                    launches += 1

                def window():
                    for _ in range(steps):
                        responses.append(
                            graphs[name].launch(readback=buffers["sampled"])
                        )

                timing = measure(
                    device,
                    graphs[name].launch if ids is None else window,
                    reset=reset,
                    warmup=1,
                    samples=samples,
                    repeats=1,
                )
                check()
                assert checks == launches
                row["samples"].append(dict(variant=name, timing=timing))
        restore()
        device.synchronize()
        row.update(bitwise_checks=checks, status="ok")


@pytest.mark.parametrize("fault", [None, "token", "logits", "position"])
def test_sustained_decode_resets_and_checks_each_window(fault):
    from types import SimpleNamespace
    import numpy as np

    class Buffer:
        def __init__(self, values):
            self.array = np.array(values)
            self.shape, self.dtype, self.nbytes = (
                self.array.shape,
                self.array.dtype,
                self.array.nbytes,
            )

        def copy_from(self, other):
            self.array[:] = other.array
            return self

        def to_numpy(self):
            return self.array.copy()

        def release(self):
            pass

    device = SimpleNamespace(
        info=dict(provider="hip"),
        synchronize=lambda: None,
        empty=lambda shape, dtype: Buffer(np.empty(shape, dtype)),
    )
    buffers = {
        n: Buffer([v])
        for n, v in (("positions", 32), ("tokens", 2), ("kv", 7), ("sampled", -1))
    }
    buffers["logits"] = Buffer(np.zeros(3, dtype="float32"))
    specs = {
        n: SimpleNamespace(
            role="state"
            if n in ("positions", "kv")
            else "input"
            if n == "tokens"
            else "output",
            alias_of=None,
        )
        for n in buffers
    }
    frame = SimpleNamespace(
        forward=SimpleNamespace(
            device=device, definition=SimpleNamespace(buffers=specs)
        ),
        buffers=buffers,
    )
    resets = 0

    def condition():
        nonlocal resets
        assert buffers["positions"].array[0] == 32
        assert buffers["kv"].array[0] == 7 and buffers["tokens"].array[0] == 2
        resets += 1

    def launch(readback):
        step = buffers["kv"].array[0] - 7
        assert step in (0, 1)
        token = int(step)
        if resets == 3 and fault == "token" and step == 0:
            token = 2
        buffers["kv"].array += 1
        buffers["positions"].array += 1 + (resets == 3 and fault == "position")
        buffers["tokens"].array[:] = readback.array[:] = token
        buffers["logits"].array[:] = [0, 1, int(resets == 3 and fault == "logits")]
        return readback.to_numpy()

    row = dict(samples=[])
    args = (
        frame,
        {"parent": SimpleNamespace(launch=launch)},
        np.array([1, 0, 0]),
        32,
        row,
        condition,
    )
    if fault:
        with pytest.raises(AssertionError):
            _replays(*args, ids=[2, 0, 1])
        assert resets == 3
    else:
        _replays(*args, ids=[2, 0, 1])
        assert row["bitwise_checks"] == resets == 8
        assert buffers["positions"].array[0] == 32 and buffers["kv"].array[0] == 7
        assert len(row["samples"]) == 2


@pytest.mark.skipif(
    os.environ.get("AKAS_HIP_SHORT_DECODE") not in ("1", "sustained"),
    reason="HIP diagnostic",
)
def test_hip_short_decode_attribution():
    """Replay fixed full-phase graphs; never a streaming throughput result."""
    import numpy as np
    from tensor.compiler.hip.working_set import hip_working_set
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.session import Session
    from akas.benchmarking.workload import load, prompt_digest, synthetic_prompts
    from akas.optimization.context import dependency_sources
    from akas.optimization.coverage import validate_qualification
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for

    root = Path("build/hip-dispatch-history")
    work = Path("build/hip-pdl-projections")
    workload = load("single-user-long-context-v1")
    sustained = os.environ["AKAS_HIP_SHORT_DECODE"] == "sustained"
    meta = dict(
        purpose="diagnostic",
        protocol="hip-short-decode-sustained-v1"
        if sustained
        else "hip-short-decode-attribution-v1",
        provider="hip",
        target=PROFILE.target,
        model=PROFILE.model,
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        workload=workload,
        programs={},
    )
    assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    recorder = Recorder(
        root,
        meta,
        dependency_sources=dependency_sources(),
        change="Isolate projection and FFN changes at every short decode position",
    )
    print("HIP short decode diagnostic", recorder.id, flush=True)
    rows = []
    report = dict(schema="akas.benchmark.v1", metadata=meta, results=rows)
    try:
        with ExitStack() as stack:
            device = stack.enter_context(device_for(PROFILE))
            meta["device"] = dict(device.info)
            phases, configs, references = [], [], []
            programs = [
                (
                    "grouped",
                    "20270101105150776046-7b091d34",
                    "20270101112135642748-69489871",
                ),
                (
                    "wave",
                    "20270101120423595304-c11eadd0",
                    "20270101122520618177-3b34df54",
                ),
            ]
            if sustained:
                programs.append(
                    (
                        "pipeline-rounded",
                        "20261231235532828781-2c893602",
                        "20270101001049606932-2fef90c5",
                    )
                )
            ids = None
            for name, run, stream in programs:
                bundle = work / ("historical-" + name)
                program = read_program(bundle)
                evidence = load_record(root, run)
                identity = digest(bundle / "program.json")
                meta["programs"][name] = dict(sha256=identity, qualification=run)
                if sustained:
                    outputs = _stream_ids(root, stream, run, identity, workload)
                    assert ids is None or outputs == ids
                    ids = outputs
                    meta["programs"][name]["streaming"] = stream
                validate_qualification(
                    dict(
                        meta,
                        program_sha256=identity,
                        vocab=PROFILE.vocab,
                        sampling=dict(output_tokens=workload["output_tokens"]),
                    ),
                    evidence,
                    [(1, p) for p in workload["prefix_tokens"]],
                    bundle,
                )
                recorder.program(bundle)
                config = program["decode_phases"]
                configs.append(config)
                (phase,) = [
                    r for r in program["phases"] if r["phase"] == config["short"]
                ]
                phases.append(read_forward(bundle / phase["path"]))
                ref = root / "runs" / run / "diagnostics.npz"
                assert digest(ref) == next(
                    a["sha256"] for a in evidence["artifacts"] if a["path"] == ref.name
                )
                references.append(stack.enter_context(np.load(ref, allow_pickle=False)))
            assert all(config == configs[0] for config in configs)
            groups = _groups(*phases[:2])
            assert Counter(g["group"] for g in groups.values()) == dict(
                residual=30, ffn=30, other=76
            )
            variants = _variants(groups)
            meta.update(groups=groups, variants=variants)
            model = stack.enter_context(
                PROFILE.model_class(
                    PROFILE.checkpoint,
                    work / "historical-grouped",
                    device,
                    checkpoint_options={"tokenizer": False},
                    graphs=True,
                )
            )
            frame = model.batches.select(1, 1, phase=config["short"])
            graphs = _captures(
                stack,
                frame.forward,
                work / "historical-wave",
                phases[1],
                groups,
                variants,
            )
            if sustained:
                from akas.graph import Graph

                old, donor = (
                    Graph.from_metadata(d["forward"]) for d in (phases[0], phases[2])
                )
                assert old.buffers == donor.buffers
                paired = {}
                for i, (a, b) in enumerate(zip(old.calls, donor.calls, strict=True)):
                    if a.kind == "ffn":
                        assert b.kind == "pipeline_ffn" and a.arguments == b.arguments
                        assert phases[2]["pipeline_sources"][b.key] == a.key
                        paired[i] = dict(original=a.key, replacement=b.key)
                assert set(paired) == set(variants["ffn"])
                meta["rounded"] = paired
                variants["rounded"] = list(paired)
                graphs.update(
                    _captures(
                        stack,
                        frame.forward,
                        work / "historical-pipeline-rounded",
                        phases[2],
                        paired,
                        {"rounded": list(paired)},
                    )
                )
            condition, meta["conditioning"] = stack.enter_context(
                hip_working_set(
                    device, 192 * 1024**2, out=recorder.directory / "conditioning"
                )
            )
            session = stack.enter_context(
                Session(model, batch=1, chunk=PROFILE.chunk, timeout=900)
            )
            for prefix in workload["prefix_tokens"]:
                if prefix >= config["threshold"]:
                    continue
                prompt = synthetic_prompts(PROFILE.vocab, 1, prefix)
                row = dict(
                    case=dict(
                        batch=1,
                        prompt=prefix,
                        generated=workload["output_tokens"] if sustained else 2,
                    ),
                    status="error",
                    prompt_sha256=prompt_digest(prompt),
                    samples=[],
                )
                rows.append(row)
                original, *others = (r[f"b1-p{prefix}"] for r in references)
                assert all(original.tobytes() == other.tobytes() for other in others)
                session.reset()
                token = int(session.prefill(prompt)[0])
                assert session.read_feature("logits").tobytes() == original[0].tobytes()
                assert token == original[0].argmax()
                assert model.decode_phase(session.slots) == config["short"]
                frame.prepare(session.slots, [[token]], model.positions)
                _replays(
                    frame,
                    graphs,
                    original[1],
                    prefix,
                    row,
                    condition,
                    ids=ids[prefix] if sustained else None,
                )
                print(prefix, row["bitwise_checks"], "bitwise replays", flush=True)
                recorder.update(report)
            assert len(rows) == 6
        assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    except BaseException as error:
        meta["error"] = repr(error)
        raise
    finally:
        for path in (recorder.directory / "conditioning").glob("*"):
            if path.is_file():
                recorder.artifact(path, "conditioning/" + path.name)
        result = recorder.update(
            report, final=True, status="failed" if "error" in meta else None
        )
    assert result["status"] == "passed"
