"""Replay whole HIP decode graphs with compiler-staged independent weights."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_hip_dispatch import _instrument_blocks, _intersecting_blocks, _retain_isa


def _interval_coverage(*streams):
    """Return active ticks per stream, common ticks and the entire grid span."""
    import numpy as np

    # Collapse all overlapping intervals within each stream. A gap exists
    # when all groups started through i finish before group i+1 starts.
    def union(intervals):
        assert len(intervals) and np.all(intervals[:, 0] < intervals[:, 1])
        lo, hi = np.sort(intervals, axis=0).T
        gaps = np.flatnonzero(lo[1:] > hi[:-1])
        return np.stack((lo[np.r_[0, gaps + 1]], hi[np.r_[gaps, len(hi) - 1]]))

    merged = [union(s) for s in streams]
    active = [int((hi - lo).sum()) for lo, hi in merged]
    starts, ends = np.sort(np.concatenate(merged, axis=1), axis=1).astype(np.int64)
    # At most k intervals are now live. All k streams are active between
    # start i+k-1 and end i when the former precedes the latter.
    k = len(merged)
    common = int(np.maximum(ends[: len(ends) - k + 1] - starts[k - 1 :], 0).sum())
    return dict(active=active, common=common, span=int(ends[-1] - starts[0]))


def _three_way_overlap(producer, gate, up):
    return _interval_coverage(producer, gate, up)["common"] > 0


def test_three_way_requires_common_instant():
    import numpy as np

    a = np.array([[8, 12], [0, 3]])
    b = np.array([[1, 6]])
    c = np.array([[4, 9]])
    # All pairs intersect somewhere, but never at the same instant.
    assert not _three_way_overlap(a, b, c)
    assert not _three_way_overlap(a, b, np.array([[3, 9]]))
    c = np.array([[2, 10]])
    for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
        assert _three_way_overlap(x, y, z)
    rng = np.random.default_rng(17)
    for _ in range(100):
        start = rng.integers(-50, 50, (3, 4))
        groups = np.stack((start, start + rng.integers(1, 15, start.shape)), axis=2)
        a, b, c = groups
        expected = any(
            max(i[0], j[0], k[0]) < min(i[1], j[1], k[1])
            for i in a
            for j in b
            for k in c
        )
        assert _three_way_overlap(*groups) == expected
        for streams in (groups[:2], groups):
            ticks = np.arange(start.min(), groups.max())
            live = np.array(
                [
                    ((s[:, 0, None] <= ticks) & (ticks < s[:, 1, None])).any(axis=0)
                    for s in streams
                ]
            )
            assert _interval_coverage(*streams) == dict(
                active=live.sum(axis=1).tolist(),
                common=int(live.all(axis=0).sum()),
                span=int(streams.max() - streams.min()),
            )


def _capture_chunks(path):
    """Check for nonempty SQTT and SPM data, using AMD's RDF v3 index."""
    import struct
    from collections import Counter

    size = path.stat().st_size
    counts = Counter()
    with path.open("rb") as f:
        magic, version, reserved, index, length = struct.unpack("<8sIIqq", f.read(32))
        assert (magic, version, reserved) == (b"AMD_RDF ", 3, 0)
        assert (
            index >= 32 and length > 0 and length % 64 == 0 and index + length <= size
        )
        f.seek(index)
        for _ in range(length // 64):
            name, codec, _, header, hsize, data, n, raw = struct.unpack(
                "<16sB3xI5q", f.read(64)
            )
            assert codec in (0, 1) and (raw == 0 if not codec else raw >= 0)
            assert header >= 0 and hsize >= 0 and header + hsize <= size
            assert data >= 0 and n >= 0 and data + n <= size
            if n > 0:
                counts[name.rstrip(b"\0").decode()] += 1
    return dict(counts)


def test_rgp_index_ignores_empty_streams(tmp_path):
    import struct

    path = tmp_path / "capture.rgp"
    chunks = [
        ("CodeObject", 1),
        ("SqttData", 0),
        ("SqttData", 1),
        ("SpmCounterData", 1),
    ]
    table = b"".join(
        struct.pack("<16sB3xI5q", name.encode(), 0, 1, 0, 0, 32, n, 0)
        for name, n in chunks
    )
    path.write_bytes(
        struct.pack("<8sIIqq", b"AMD_RDF ", 3, 0, 33, len(table)) + b"x" + table
    )
    assert _capture_chunks(path) == dict(CodeObject=1, SqttData=1, SpmCounterData=1)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(AssertionError):
        _capture_chunks(path)


def _counter_environment(trace):
    """Set CLR diagnostics in the isolated worker before loading the HIP DLL."""
    options = {}
    if os.environ.get("AKAS_HIP_RGP_DIRECT") == "1":
        options["AMD_DIRECT_DISPATCH"] = "1"
    if os.environ.get("AKAS_HIP_RGP_LOG") == "1":
        # CLR appends the process ID. Flush each line so forced cleanup
        # preserves the last native operation even when the queue stalls.
        options.update(
            AMD_LOG_LEVEL="4",
            AMD_LOG_ASYNC="0",
            AMD_LOG_LEVEL_SIZE="16",
            AMD_LOG_LEVEL_FILE=str(trace.resolve().with_name("clr.log")),
        )
    return options


def test_counter_options_are_worker_local(monkeypatch, tmp_path):
    trace = tmp_path / "worker.log"
    monkeypatch.delenv("AKAS_HIP_RGP_DIRECT", raising=False)
    monkeypatch.delenv("AKAS_HIP_RGP_LOG", raising=False)
    monkeypatch.delenv("AMD_DIRECT_DISPATCH", raising=False)
    assert not _counter_environment(trace)
    monkeypatch.setenv("AKAS_HIP_RGP_DIRECT", "1")
    monkeypatch.setenv("AKAS_HIP_RGP_LOG", "1")
    options = _counter_environment(trace)
    assert options["AMD_DIRECT_DISPATCH"] == "1"
    assert options["AMD_LOG_ASYNC"] == "0"
    assert Path(options["AMD_LOG_LEVEL_FILE"]) == trace.with_name("clr.log")
    assert "AMD_DIRECT_DISPATCH" not in os.environ


def _counter_worker(control, bundle, expected, graphs, trace):
    """Isolate driver calls: a blocked native call cannot check Session's deadline."""
    import faulthandler
    import traceback
    from akas.benchmarking.session import Session
    from akas.benchmarking.workload import synthetic_prompts
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for

    os.environ.update(_counter_environment(trace))
    with control, trace.open("w") as log:
        faulthandler.dump_traceback_later(45, file=log, repeat=True)
        try:
            print(
                "Initializing HIP", os.getpid(), "graphs", graphs, file=log, flush=True
            )
            with (
                device_for(PROFILE) as device,
                PROFILE.model_class(
                    PROFILE.checkpoint,
                    bundle,
                    device,
                    checkpoint_options={"tokenizer": False},
                    graphs=graphs,
                ) as model,
                Session(model, batch=1, chunk=PROFILE.chunk, timeout=90) as session,
            ):
                print("Loaded program", file=log, flush=True)
                session.reset()
                session.prefill(synthetic_prompts(PROFILE.vocab, 1, 512))
                print("Prefilled 512 tokens", file=log, flush=True)
                session.decode(1)
                assert session.read_feature("logits").tobytes() == expected[0].tobytes()
                print("Warmup matched", file=log, flush=True)
                control.send(("ready", dict(device.info)))
                assert control.recv() == "capture"
                print("Capture requested", file=log, flush=True)
                session.decode(1)
                assert session.read_feature("logits").tobytes() == expected[1].tobytes()
                print("Decode matched", file=log, flush=True)
                session.decode(2)
                device.synchronize()
                control.send(("checked", True))
                assert control.recv() == "done"
        except BaseException as error:
            traceback.print_exc(file=log)
            try:
                control.send(("failed", repr(error)))
            except (EOFError, OSError):
                pass
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()


def _counter_replay(panel, bundle, expected, meta, trace):
    import multiprocessing
    import subprocess

    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()

    def receive(stage, timeout):
        if not parent.poll(timeout):
            raise TimeoutError(f"RGP worker timed out waiting for {stage}")
        event, value = parent.recv()
        if event == "failed" and isinstance(value, str):
            raise RuntimeError(f"RGP worker failed before {stage}: {value}")
        if event != stage:
            raise ValueError("unexpected RGP worker response")
        return value

    with parent, child:
        worker = ctx.Process(
            target=_counter_worker,
            args=(child, bundle, expected, meta["graphs"], trace),
        )
        worker.start()
        meta["worker_pid"] = worker.pid
        child.close()
        try:
            meta["device"] = receive("ready", 110)
            if not meta.get("auto_start"):
                panel.stdin.write(b"c\n")
                panel.stdin.flush()
            parent.send("capture")
            assert receive("checked", 60)
            try:
                panel.wait(timeout=12)
            except subprocess.TimeoutExpired:
                pass
            parent.send("done")
            worker.join(20)
            assert worker.exitcode == 0
        finally:
            if worker.is_alive() and not parent.closed:
                parent.close()
                worker.join(2)
            if worker.is_alive():
                worker.kill()
                worker.join(10)
            meta["worker_exit_code"] = worker.exitcode
            worker.close()


def _stub_counter_worker(control, bundle, expected, graphs, trace):
    with control:
        if bundle == "driver":
            control.send(("failed", "hipStreamCreate failed with HIP error 2"))
            return
        if bundle == "fail":
            control.send(("failed", None))
            control.recv()
            return
        control.send(("ready", {"name": "mock"}))
        assert control.recv() == "capture"
        control.send(("checked", True))
        assert control.recv() == "done"


def test_counter_worker_propagates_driver_failure(monkeypatch):
    import sys

    monkeypatch.setattr(sys.modules[__name__], "_counter_worker", _stub_counter_worker)
    meta = {"graphs": False}
    with pytest.raises(RuntimeError, match="before ready: hipStreamCreate failed"):
        _counter_replay(None, "driver", None, meta, None)
    assert meta["worker_exit_code"] == 0


@pytest.mark.parametrize("fail", [True, False])
@pytest.mark.parametrize("auto", [True, False])
def test_counter_worker_cleanup(monkeypatch, fail, auto):
    import io
    import sys

    monkeypatch.setattr(sys.modules[__name__], "_counter_worker", _stub_counter_worker)
    panel = SimpleNamespace(stdin=io.BytesIO(), wait=lambda timeout: 0)
    meta = {"graphs": False, "auto_start": 834 if auto else None}
    if fail:
        with pytest.raises(ValueError, match="unexpected RGP"):
            _counter_replay(panel, "fail", None, meta, None)
        assert meta["worker_exit_code"] not in (0, None)
        assert not panel.stdin.getvalue()
    else:
        _counter_replay(panel, None, None, meta, None)
        assert meta["worker_exit_code"] == 0 and meta["device"] == {"name": "mock"}
        assert panel.stdin.getvalue() == (b"" if auto else b"c\n")


@pytest.mark.skipif(
    not os.environ.get("AKAS_HIP_RGP"), reason="local Radeon Developer Panel CLI"
)
def test_hip_decode_counter_capture():
    """Arm RGP before HIP initialization, then trigger on a checked decode replay."""
    import json
    import subprocess
    import sys
    import numpy as np
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.optimization.context import dependency_sources
    from tools.lfm2_hip_benchmark import PROFILE

    panel = Path(os.environ["AKAS_HIP_RGP"]).resolve(strict=True)
    root = Path("build/hip-dispatch-history")
    folder = Path("build/hip-pdl-projections")
    variant = os.environ.get("AKAS_HIP_RGP_VARIANT", "historical-grouped")
    assert variant in (
        "historical-grouped",
        "historical-overlap-mixed",
        "historical-overlap-compact",
        "historical-overlap-nested",
        "historical-overlap-cast",
    )
    bundle = folder / variant
    proof = load_record(root, json.loads((folder / (variant + ".json")).read_text()))
    assert proof["status"] == "passed"
    assert digest(bundle / "program.json") == proof["metadata"]["program_sha256"]
    assert PROFILE.checkpoint_sha256 == proof["metadata"]["checkpoint_sha256"]
    evidence = root / "runs" / proof["id"] / "diagnostics.npz"
    assert digest(evidence) == next(
        a["sha256"] for a in proof["artifacts"] if a["path"] == evidence.name
    )
    with np.load(evidence) as saved:
        expected = saved["b1-p512"][1:]
    program = read_program(bundle)
    phase = next(p for p in program["phases"] if p["phase"] == "decode")
    count = len(read_forward(bundle / phase["path"])["forward"]["calls"])
    auto_start = None
    if os.environ.get("AKAS_HIP_RGP_AUTO") == "1":
        prefill = next(
            p
            for p in program["phases"]
            if p["phase"] == "prefill" and p["chunk"] == 512
        )
        # One-based dispatch estimate. Driver-internal copies may also appear;
        # confirm the actual range from the recorded code objects before use.
        auto_start = (
            1
            + count
            + sum(
                len(read_forward(bundle / p["path"])["forward"]["calls"])
                for p in (program["reset"], prefill)
            )
        )
    detail = os.environ.get("AKAS_HIP_RGP_DETAIL", "full")
    assert detail in ("full", "counters", "timeline")
    flags = [
        "--verbose",
        "--mode",
        "profiling",
        "--process",
        Path(sys.executable).stem,
        *(
            [f"--rgp-auto-capture=dispatch:{auto_start}:{count}"]
            if auto_start
            else ["--rgp-capture-mode", "dispatch", "--rgp-render-op-count", str(count)]
        ),
        "--rgp-sqtt-buffer-size",
        "minimum",
        *(["--rgp-instruction-tracing"] if detail == "full" else []),
        *(["--rgp-counter-collection"] if detail != "timeline" else []),
    ]
    meta = dict(
        purpose="diagnostic",
        protocol="hip-rgp-decode-v1",
        model=PROFILE.model,
        provider="hip",
        target=PROFILE.target,
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        qualification_run_id=proof["id"],
        graphs=os.environ.get("AKAS_HIP_RGP_GRAPHS") == "1",
        auto_start=auto_start,
        detail=detail,
        flags=flags,
        panel_sha256=digest(panel),
    )
    recorder = Recorder(
        root,
        meta,
        dependency_sources=dependency_sources(),
        change="Capture SQTT and SPM during a qualified HIP decode step",
    )
    print("Radeon HIP capture", recorder.id, flush=True)
    capture = recorder.directory / "decode.rgp"
    log = recorder.directory / "panel.log"
    trace = recorder.directory / "worker.log"
    meta["worker_options"] = _counter_environment(trace)
    row = dict(case=dict(batch=1, prompt=512, generated=5), status="error", samples=[])
    try:
        with (
            log.open("wb") as out,
            subprocess.Popen(
                [str(panel), *flags, "--output", str(capture)],
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                # The driver looks for a running panel when HIP first creates
                # its context. Allow attachment before opening the device.
                recorder.program(bundle)
                assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                else:
                    pytest.fail("Developer Panel exited before HIP initialization")
                assert b"Capture API initialized successfully" in log.read_bytes()
                _counter_replay(process, bundle, expected, meta, trace)
                row["bitwise"] = True
            finally:
                try:
                    process.communicate(b"q\n", timeout=10)
                except subprocess.TimeoutExpired:
                    meta["panel_timeout"] = True
                    process.kill()
                    process.communicate()
                meta["panel_exit_code"] = process.returncode
        assert capture.is_file() and capture.stat().st_size > 0, (
            "RGP produced no capture"
        )
        row["bytes"] = capture.stat().st_size
        assert f"(PID: {meta['worker_pid']})" in log.read_text(errors="replace")
        row["chunks"] = _capture_chunks(capture)
        assert {"CodeObject", "SqttData", "SpmCounterData"} <= row["chunks"].keys()
        row["status"] = "ok"
    except BaseException as error:
        meta["error"] = repr(error)
        raise
    finally:
        driver_logs = []
        if "worker_pid" in meta and "AMD_LOG_LEVEL_FILE" in meta["worker_options"]:
            driver_logs.append(trace.with_name(f"clr.log_{meta['worker_pid']}"))
        for file in (log, trace, capture, *driver_logs):
            if file.exists():
                recorder.artifact(file, file.name)
        result = recorder.update(
            dict(schema="akas.benchmark.v1", metadata=meta, results=[row]), final=True
        )
    assert result["status"] == "passed"


def _builder(device, data, recorder, stack, label, result):
    from dataclasses import asdict
    from tensor.compiler.hip.resources import inspect_artifact
    from akas.benchmarking.provenance import digest
    from akas.compilation.emit import build_artifact

    def build(suffix, text, values):
        source = recorder.directory / f"traces/{label}-{suffix}.py"
        source.parent.mkdir(exist_ok=True)
        source.write_text(text)
        binary = source.with_suffix(".tbin")
        build_artifact(source, binary, provider="hip", target=data["target"])
        for path in (source, binary):
            recorder.artifact(path, f"traces/{path.name}")
        isa = _retain_isa(binary, recorder, f"traces/{binary.stem}")
        kernel = stack.enter_context(device.load(binary))
        call = kernel.bind(*values)
        result["kernels"].append(
            dict(
                name=suffix,
                sha256=digest(binary),
                resources=asdict(inspect_artifact(binary)),
                launch=kernel.manifest["launch"],
                active_blocks=device.active_blocks(call),
            )
        )
        return binary, (kernel, call, label), isa

    return build


def _stage_pair(
    forward,
    data,
    bundle,
    recorder,
    stack,
    index,
    label,
    *,
    words=4096,
    interleave=False,
):
    """Compile one exact pair, and a second copy with block timestamps."""
    from math import prod
    from tensor.compiler.frontend.source import export_source
    from akas.artifacts.read import artifact_path
    from akas.benchmarking.provenance import digest
    from akas.ops.planning import graph_outputs

    device = forward.device
    calls = forward.definition.calls[index : index + 2]
    records = [data["kernels"][c.key] for c in calls]
    inputs = [
        (str(artifact_path(bundle, r)), r["sha256"], c.arguments)
        for r, c in zip(records, calls, strict=True)
    ]
    buffers = forward.buffers
    outputs = [graph_outputs(c, contract=forward.definition.contract) for c in calls]
    assert all(out == (c.arguments[-1],) for c, out in zip(calls, outputs, strict=True))
    assert calls[0].arguments[-1] == calls[1].arguments[0]
    weights = calls[1].arguments[1 : 3 if calls[1].kind == "ffn" else 2]
    for name in weights:
        assert forward.definition.buffers[name].role == "weight"
    names = list(dict.fromkeys(n for c in calls for n in c.arguments))
    # Staging only changes the time at which immutable weights are read.
    for w in weights:
        for other in names:
            if w != other:
                a, b = buffers[w], buffers[other]
                assert (
                    a.pointer + a.nbytes <= b.pointer
                    or b.pointer + b.nbytes <= a.pointer
                )
    prefixes = [(w, f"prefix{j}", words) for j, w in enumerate(weights)]
    scratch = [device.zeros(words, "uint32") for _ in weights]
    for buf in scratch:
        stack.callback(buf.release)
    args = [[buffers[n] for n in c.arguments] for c in calls]
    for w, s in zip(weights, scratch, strict=True):
        args[0].extend((buffers[w], s))
        args[1].append(s)
    result = dict(
        label=label,
        index=index,
        inputs=inputs,
        prefixes=prefixes,
        kernels=[],
        samples=[],
    )

    build = _builder(device, data, recorder, stack, label, result)
    pair = []
    for part in range(2):
        path, entry, _ = build(
            str(part),
            export_source(
                "akas.compilation.regions",
                "staged_kernel",
                inputs,
                prefixes,
                part,
                interleave,
                dependencies=(
                    "tensor.compiler.fusion",
                    "tensor.compiler.megakernel.staging",
                    "tensor.compiler.megakernel.horizontal",
                    "tensor.compiler.megakernel.pointwise",
                ),
            ),
            args[part],
        )
        pair.append(entry)
        if part == 0:
            launch = entry[0].manifest["launch"]
            blocks = prod(launch["grid"])
            producer = prod(forward.plan[index][0].manifest["launch"]["grid"])
            assert blocks == producer + len(weights) * (words // launch["block"][0])
            ticks = device.zeros(blocks * 2, "uint32")
            stack.callback(ticks.release)
            _, trace, isa = build(
                "trace",
                export_source(
                    "tensor.compiler.hip.resources",
                    "trace_blocks",
                    str(path),
                    digest(path),
                    dependencies=("tensor.compiler.megakernel.pointwise",),
                ),
                [*args[0], ticks],
            )
            assert (
                isa.count("s_memrealtime") == 2
                and trace[0].manifest["launch"] == launch
            )
            result.update(
                producer_blocks=producer,
                weight_blocks=(blocks - producer) // len(weights),
            )
    return result, pair, [trace, pair[1]], ticks, scratch


def _decode_replays(session, forward, inputs, recorder, stack, prompt):
    """Keep all model calls in the captured graph, including token feedback."""
    from hashlib import sha256
    import numpy as np
    from akas.execution.plan import ExecutionPlan
    from akas.tensor.executor import submit

    device = forward.device
    original = forward.graph
    controls = []
    for members in ((1, 5, 275), (6,)):
        graphs = []
        for variant in (1, 2):
            plan = ExecutionPlan(device, forward.plan, labeled=True)
            for i in members:
                plan[i : i + 2] = inputs[i][variant]
            graphs.append((members, plan))
        controls.append(graphs)

    # Collect each real intermediate immediately at its last write. Scratch
    # aliases elsewhere in the phase can overwrite it on subsequent calls.
    def snapshot(plan, members, target):
        def run():
            start = 0
            for i in members:
                for j in (i, i + 1):
                    submit(device, plan[start : j + 1])
                    start = j + 1
                    name = forward.definition.calls[j].arguments[-1]
                    target[name] = sha256(
                        forward.buffers[name].to_numpy().tobytes()
                    ).hexdigest()
            submit(device, plan[start:])

        return SimpleNamespace(launch=run)

    def begin():
        session.reset()
        token = session.prefill(prompt)
        assert (
            forward
            is session.executor.batch(
                1, 1, phase=session.executor.decode_phase(session.slots)
            ).forward
        )
        return token

    def step(tokens, graph):
        forward.graph = graph
        try:
            ids = session.step(tokens)
            logits = session.read_feature("logits")
            assert np.isfinite(logits).all()
            return ids, sha256(logits.tobytes()).hexdigest()
        finally:
            forward.graph = original

    golden = []
    tokens = begin()
    initial = list(tokens)
    for n in range(10):
        expected = {}
        graph = (
            snapshot(forward.plan, controls[n % 2][0][0], expected)
            if n < 4
            else original
        )
        tokens, logits = step(tokens, graph)
        golden.append(dict(tokens=tokens, logits=logits, intermediates=expected))
    graphs = [
        stack.enter_context(group[1][1].capture(resources=())) for group in controls
    ]
    tokens = begin()
    assert tokens == initial
    for n, reference in enumerate(golden):
        members, plan = controls[n % 2][int(n >= 2)]
        actual = {}
        graph = snapshot(plan, members, actual) if n < 4 else graphs[n % 2]
        tokens, logits = step(tokens, graph)
        assert tokens == reference["tokens"] and logits == reference["logits"]
        assert actual == reference["intermediates"]
        for i in members:
            result, _, _, ticks, scratch = inputs[i]
            if n < 4:
                for (name, _, count), s in zip(
                    result["prefixes"], scratch, strict=True
                ):
                    weight = forward.buffers[name]
                    view = weight.prefix(count)
                    try:
                        np.testing.assert_array_equal(s.to_numpy(), view.to_numpy())
                    finally:
                        view.release()
                continue
            raw = ticks.to_numpy().reshape(-1, 2)
            origin = int(raw[0, 0])
            times = (raw.astype(np.int64) - origin + 2**31) % 2**32 - 2**31
            assert np.all(times[:, 1] > times[:, 0])
            cut = result["producer_blocks"]
            overlap = [
                _intersecting_blocks(window, times[:cut])
                for window in np.split(times[cut:], len(scratch))
            ]
            file = recorder.directory / f"{result['label']}-{n}.npz"
            np.savez_compressed(file, ticks=raw)
            recorder.artifact(file, file.name)
            result["samples"].append(
                dict(
                    step=n,
                    raw=file.name,
                    origin=origin,
                    overlapping_weight_blocks=overlap,
                    bitwise=True,
                )
            )
            print(result["label"], n, overlap, flush=True)
    return initial, golden


def _chains(graph):
    """Match complete RMS→Q4 projection and RMS→gate/up→down chains."""
    from akas.ops.planning import graph_outputs

    for i, first in enumerate(graph.calls[:-1]):
        if first.kind != "rms":
            continue
        second = graph.calls[i + 1]
        if second.kind not in ("linear", "ffn") or second.parameters.get("type") != 2:
            continue
        calls = graph.calls[i : i + (3 if second.kind == "ffn" else 2)]
        if second.kind == "ffn":
            assert calls[-1].kind == "linear_add"
        for a, b in zip(calls, calls[1:]):
            assert b.parameters["r"] == 1 and b.parameters["type"] == 2
            assert a.arguments[-1] == b.arguments[0]
        for c in calls:
            assert graph_outputs(c, contract=graph.contract) == (c.arguments[-1],)
            assert not c.bindings
            assert len(set(map(graph.storage_owner, c.arguments))) == len(c.arguments)
            assert all(
                graph.buffers[n].role not in ("journal", "state") for n in c.arguments
            )
        yield i, calls


def _chain_plans(forward, data, bundle, recorder, stack, row):
    """Reuse each exact image across layers, retaining a separate clock per grid."""
    from math import prod
    from tensor.compiler.frontend.source import export_source
    from akas.artifacts.read import artifact_path
    from akas.benchmarking.provenance import digest
    from akas.execution.plan import ExecutionPlan

    device = forward.device
    graph = forward.definition
    normal, traced = (
        ExecutionPlan(device, forward.plan, labeled=True) for _ in range(2)
    )
    images, times, checks = {}, {}, {}
    row["chains"] = []
    blocks = 8

    def zeros(size):
        buf = device.zeros(size, "uint32")
        stack.callback(buf.release)
        return buf

    for i, calls in _chains(graph):
        records = [data["kernels"][c.key] for c in calls]
        inputs = [
            (str(artifact_path(bundle, r)), r["sha256"], c.arguments)
            for r, c in zip(records, calls, strict=True)
        ]
        key = tuple(r["sha256"] for r in records)
        stages = []
        args = [[forward.buffers[n] for n in c.arguments] for c in calls]
        launches = [
            forward.plan[i + j][0].manifest["launch"] for j in range(len(calls))
        ]
        for j, c in enumerate(calls[1:]):
            paired = c.kind == "ffn"
            weights = c.arguments[1 : 3 if paired else 2]
            width = prod(launches[j + 1]["block"])
            lanes = 16 if paired and row["phase"] == "decode_long" else 32
            depth = c.parameters["k"]
            assert depth % (lanes * 8) == 0
            count = blocks * width * (depth // (lanes * 8))
            specs = [(n, f"stage{j}_{k}", count) for k, n in enumerate(weights)]
            stages.append((specs, blocks))
            for n in weights:
                assert graph.buffers[n].role == "weight"
                w = forward.buffers[n]
                for call in calls:
                    for other in call.arguments:
                        if n != other:
                            buf = forward.buffers[other]
                            assert (
                                w.pointer + w.nbytes <= buf.pointer
                                or buf.pointer + buf.nbytes <= w.pointer
                            )
            group = [zeros(count) for _ in weights]
            args[j].extend(forward.buffers[n] for n in weights)
            args[j].extend(group)
            args[j + 1].extend(group)
            checks[i + j] = (weights, group, blocks, width, lanes, depth)
        if key not in images:
            label = f"{row['phase']}-{i}"
            info = dict(label=label, inputs=inputs, stages=stages, kernels=[])
            row["regions"].append(info)
            build = _builder(device, data, recorder, stack, label, info)
            compiled = []
            for j, values in enumerate(args):
                path, entry, _ = build(
                    str(j),
                    export_source(
                        "akas.compilation.regions",
                        "staged_expressions_kernel",
                        inputs,
                        stages,
                        j,
                        dependencies=(
                            "tensor.compiler.fusion",
                            "tensor.compiler.megakernel.prologue",
                            "tensor.compiler.megakernel.horizontal",
                            "tensor.compiler.megakernel.pointwise",
                            "tensor.compiler.transforms.prefetch",
                            "tensor.compiler.transforms.tiles",
                        ),
                    ),
                    values,
                )
                kernel = entry[0]
                trace = None
                if j < len(stages):
                    grid = prod(kernel.manifest["launch"]["grid"])
                    assert grid == prod(launches[j]["grid"]) + (
                        blocks * prod(launches[j + 1]["block"])
                        + prod(launches[j]["block"])
                        - 1
                    ) // prod(launches[j]["block"])
                    _, logged, isa = build(
                        f"{j}-trace",
                        export_source(
                            "tensor.compiler.hip.resources",
                            "trace_blocks",
                            str(path),
                            digest(path),
                            dependencies=("tensor.compiler.megakernel.pointwise",),
                        ),
                        [*values, zeros(2 * grid)],
                    )
                    trace = logged[0]
                    assert isa.count("s_memrealtime") == 2
                    assert trace.manifest["launch"] == kernel.manifest["launch"]
                compiled.append((kernel, trace))
            images[key] = label, compiled
        label, compiled = images[key]
        row["chains"].append(
            dict(
                index=i,
                region=label,
                arguments=[c.arguments for c in calls],
                producer_blocks=[prod(l["grid"]) for l in launches[:-1]],
            )
        )
        for j, ((kernel, trace), values) in enumerate(zip(compiled, args, strict=True)):
            normal[i + j] = kernel, kernel.bind(*values), label
            if trace is None:
                traced[i + j] = normal[i + j]
            else:
                grid = prod(trace.manifest["launch"]["grid"])
                ticks = zeros(grid * 2)
                traced[i + j] = trace, trace.bind(*values, ticks), label
                times[i + j] = ticks, prod(launches[j]["grid"])
    assert len(images) == 3 and len(times) == len(checks) == 90
    assert len(row["chains"]) == 60
    return normal, traced, times, checks


def _check_staged_values(forward, check):
    """Decode bytes directly, independent of the generated word alignment."""
    from hashlib import sha256
    import numpy as np

    weights, scratch, blocks, width, lanes, depth = check
    steps = depth // (lanes * 8)
    bx, tile, tx = np.indices((blocks, steps, width))
    row = bx * (width // lanes) + tx // lanes
    index = row * (depth // 32) + tile * (lanes // 4) + (tx % lanes) // 4
    offset = index * 18
    packed = len(weights) == 2
    if packed:
        offset += 2 + tx % 4 * 4
    hashes = {}
    for n, buf in zip(weights, scratch, strict=True):
        view = forward.buffers[n].prefix(int((row.max() + 1) * (depth // 32) * 18 // 4))
        try:
            raw = view.to_numpy().view(np.uint8)
            expected = sum(
                raw[offset + k].astype(np.uint32) << (8 * k)
                for k in range(4 if packed else 2)
            )
            actual = buf.to_numpy()
            np.testing.assert_array_equal(actual, expected.ravel())
            hashes[n] = sha256(actual.tobytes()).hexdigest()
        finally:
            view.release()
    return hashes


def _prefill_intervals(intervals, producer, weight, cycles, tail_cycles):
    """Reconstruct ownership after lane packing and up to two interleaves."""
    import numpy as np

    if (
        producer % cycles
        or weight % (cycles * tail_cycles)
        or intervals.shape != (producer + 2 * weight, 2)
    ):
        raise ValueError("invalid grid partition")
    a, rest = np.split(intervals.reshape(cycles, -1, 2), [producer // cycles], axis=1)
    b, c = np.split(rest.reshape(cycles * tail_cycles, -1, 2), 2, axis=1)
    return tuple(x.reshape(-1, 2) for x in (a, b, c))


def test_nested_block_ownership():
    import numpy as np

    for cycles, inner in ((1, 1), (2, 1), (2, 2), (4, 6)):
        ticks = np.arange(52 * 2).reshape(52, 2)
        groups = _prefill_intervals(ticks, 4, 24, cycles, inner)
        owners = (
            [0] * (4 // cycles)
            + ([1] * (24 // cycles // inner) + [2] * (24 // cycles // inner)) * inner
        ) * cycles
        for j, g in enumerate(groups):
            np.testing.assert_array_equal(g, ticks[np.array(owners) == j])
    with pytest.raises(ValueError, match="partition"):
        _prefill_intervals(ticks, 4, 24, 4, 4)


def _nested_candidate(folder, phase, params):
    """Require the exact qualified search result, even for an ordered publication."""
    import json
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.history import load_record
    from akas.benchmarking.provenance import digest

    bundle = folder / "historical-overlap-nested"
    rid = json.loads(bundle.with_suffix(".json").read_text())
    proof = load_record("build/hip-dispatch-history", rid)
    assert proof["status"] == "passed"
    assert proof["metadata"]["program_sha256"] == digest(bundle / "program.json")
    entry = next(
        p
        for p in read_program(bundle)["phases"]
        if p["phase"] == phase and p["chunk"] == 512
    )
    data = read_forward(bundle / entry["path"])
    (key,) = data["region_partitions"]
    decision = data["region_partitions"][key]
    op = decision.get("rejected_search") or next(
        o for o in data["tuning"]["operations"] if o["key"] == key
    )
    assert op["parameters"] == dict(params, nested=True)
    (candidate,) = [
        c
        for c in op["candidates"]
        if c["status"] == "passed"
        and c["parameters"] == dict(op["parameters"], tail_cycles=168)
    ]
    assert set(candidate["bitwise_outputs"]) == {"arg4", "arg6", "arg8"}
    assert all(x["bitwise"] for x in candidate["bitwise_outputs"].values())
    return bundle, candidate, rid


def _prefill_grid(session, bundle, recorder, stack, phase, interleave):
    """Rebind one phase to an independently checked search image and its trace."""
    from math import gcd, prod
    import numpy as np
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.provenance import digest
    from akas.execution.plan import ExecutionPlan

    entry = next(
        p
        for p in read_program(bundle)["phases"]
        if p["phase"] == phase and p["chunk"] == 512
    )
    data = read_forward(bundle / entry["path"])
    forward = session.executor.batches.select(1, 512, phase=phase).forward
    calls = forward.definition.calls
    indices = [j for j, c in enumerate(calls) if c.kind == "parallel_unpack"]
    assert len(indices) == (29 if phase.startswith("prefill_long") else 27)
    (key,) = {calls[j].key for j in indices}
    published = data["kernels"][key]
    assert not published["schedule"]["interleave"]
    assert not data.get("dispatch")
    unlogged = ExecutionPlan(forward.device, forward.plan, labeled=True)
    source = bundle
    tail_cycles = 1
    proof = None
    if os.environ.get("AKAS_HIP_DECODE_TRACE") == "nested":
        source, candidate, proof = _nested_candidate(
            bundle.parent, phase, published["parameters"]
        )
        tail_cycles = candidate["parameters"]["tail_cycles"]
    elif interleave:
        op = next(o for o in data["tuning"]["operations"] if o["key"] == key)
        (candidate,) = [
            c
            for c in op["candidates"]
            if c["status"] == "passed"
            and c["identifier"] == published["schedule"]["implementation"]
            and c["parameters"] == dict(published["parameters"], interleave=True)
        ]
    if interleave:
        path = next(
            f
            for f in sorted((source / "search-kernels").glob("*.tbin"))
            if digest(f) == candidate["sha256"]
        )
        recorder.artifact(path, f"traces/{phase}-interleaved.tbin")
        data["kernels"][key] = dict(
            published,
            sha256=candidate["sha256"],
            path=path.relative_to(source).as_posix(),
            schedule=dict(
                implementation=candidate["identifier"], tail_cycles=tail_cycles
            )
            if proof
            else dict(published["schedule"], interleave=True),
        )
        kernel = stack.enter_context(forward.device.load(path))
        if proof:
            assert kernel.manifest["files"]["kernel.hsaco"] == candidate["image_sha256"]
        for j in indices:
            original = forward.plan[j][0]
            for field in ("arguments", "launch"):
                assert kernel.manifest[field] == original.manifest[field]
            args = [forward.buffers[n] for n in calls[j].arguments]
            unlogged[j] = kernel, kernel.bind(*args), calls[j].label
    plan, options, ticks = _instrument_blocks(
        forward, data, source, recorder, stack, indices
    )
    metadata = {}
    for j in indices:
        c = calls[j]
        kernel = data["kernels"][c.key]
        launch = plan[j][0].manifest["launch"]
        count = c.parameters["unpack_rows"] * c.parameters["o"] // prod(launch["block"])
        cut = prod(launch["grid"]) - count * 2
        assert cut == 512 and count == 86016
        metadata[str(j)] = dict(
            arguments=c.arguments,
            sha256=kernel["sha256"],
            producer_blocks=cut,
            unpack_blocks=count,
        )
    cycles = gcd(cut, count) if interleave else 1
    tails = []
    # The final layers consume raw packed weights directly. Intermediate
    # state-only chunks stop at the last convolution, before the final FFN.
    for j, c in enumerate(calls):
        if c.kind != "ffn" or c.parameters.get("type") != 2:
            continue
        i = j - 1
        assert calls[i].kind in ("linear_half_input", "rms")
        result, pair, logged, clock, scratch = _stage_pair(
            forward,
            data,
            bundle,
            recorder,
            stack,
            i,
            f"{phase}-tail-{i}",
            words=1024,
            interleave=interleave,
        )
        unlogged[i : j + 1] = pair
        plan[i : j + 1] = logged
        ticks[i] = clock
        result["cycles"] = (
            gcd(result["producer_blocks"], result["weight_blocks"]) if interleave else 1
        )
        tails.append((result, scratch))
    assert len(ticks) == (29 if phase.endswith("_state") else 30)
    normal = stack.enter_context(unlogged.capture(resources=()))
    capture = stack.enter_context(plan.capture(resources=(), **options))
    info = dict(
        phase=phase,
        chunk=512,
        calls=metadata,
        cycles=cycles,
        tail_cycles=tail_cycles,
        candidate_qualification_run_id=proof,
        published_sha256=published["sha256"],
        tails=[t for t, _ in tails],
        samples=[],
    )
    splits = {j: (cut, count, cycles) for j in indices}
    for t, _ in tails:
        splits[t["index"]] = (t["producer_blocks"], t["weight_blocks"], t["cycles"])

    def replay():
        capture.launch()
        samples, overlap = {}, {}
        coverage = {}
        for j, buf in ticks.items():
            raw = buf.to_numpy().reshape(-1, 2)
            samples[str(j)] = raw
            intervals = (raw.astype(np.int64) - int(raw[0, 0]) + 2**31) % 2**32 - 2**31
            assert np.all(intervals[:, 1] > intervals[:, 0])
            # Tensor assigns equal portions of each grid to every cycle.
            producer, weight, repetitions = splits[j]
            a, b, c = _prefill_intervals(
                intervals,
                producer,
                weight,
                repetitions,
                tail_cycles if j in indices else 1,
            )
            overlap[str(j)] = [_intersecting_blocks(part, a) for part in (b, c)]
            coverage[str(j)] = _interval_coverage(a, b, c)
        for t, buffers in tails:
            for (name, _, size), buf in zip(t["prefixes"], buffers, strict=True):
                view = forward.buffers[name].prefix(size)
                try:
                    np.testing.assert_array_equal(buf.to_numpy(), view.to_numpy())
                finally:
                    view.release()
        file = recorder.directory / f"{phase}-unpack-{len(info['samples'])}.npz"
        np.savez(file, **samples)
        recorder.artifact(file, file.name)
        info["samples"].append(
            dict(
                raw=file.name,
                overlapping_blocks=overlap,
                interval_ticks=coverage,
                three_way={k: v["common"] > 0 for k, v in coverage.items()},
            )
        )

    return forward, normal, SimpleNamespace(launch=replay), info


def _prefill_trace(session, bundle, recorder, stack, row):
    """Retain every intermediate chunk's clocks before the next replay."""
    phase = "prefill_long" if row["phase"] == "decode_long" else "prefill"
    interleave = os.environ["AKAS_HIP_DECODE_TRACE"] in ("interleaved", "nested")
    chunks, tail = divmod(row["case"]["prompt"], 512)
    assert not tail and chunks >= 1
    repeats = {phase: 1}
    if chunks > 1:
        repeats[phase + "_state"] = chunks - 1
    grids = [
        _prefill_grid(session, bundle, recorder, stack, name, interleave)
        for name in repeats
    ]
    row["prefill_grids"] = [g[-1] for g in grids]

    def prefill(mode):
        original = [f.graph for f, *_ in grids]
        try:
            for f, normal, traced, _ in grids:
                if mode != "original":
                    f.graph = traced if mode == "traced" else normal
            tokens = session.prefill(row["prompt_ids"])
        finally:
            for (f, *_), graph in zip(grids, original, strict=True):
                f.graph = graph
        if mode == "traced":
            for info in row["prefill_grids"]:
                assert len(info["samples"]) == repeats[info["phase"]]
                pairs = [
                    p for s in info["samples"] for p in s["overlapping_blocks"].values()
                ]
                print(
                    info["phase"],
                    "both unpacks overlapped",
                    sum(min(p) > 0 for p in pairs),
                    "of",
                    len(pairs),
                    flush=True,
                )
        return tokens

    return prefill


def _chain_replays(session, forward, data, bundle, recorder, stack, row):
    from hashlib import sha256
    import numpy as np
    from akas.tensor.executor import submit

    normal, traced, times, checks = _chain_plans(
        forward, data, bundle, recorder, stack, row
    )
    original = forward.graph
    changed = {j for i in times for j in (i, i + 1)}
    assert len(changed) == 150
    golden = []
    row["samples"] = []
    trace_prefill = _prefill_trace(session, bundle, recorder, stack, row)
    for mode, plan in (
        ("original", forward.plan),
        ("staged", normal),
        ("traced", traced),
    ):
        session.reset()
        tokens = trace_prefill(mode)
        logits = session.read_feature("logits")
        assert np.isfinite(logits).all()
        checksum = sha256(logits.tobytes()).hexdigest()
        assert checksum == row.setdefault("prefill_logits", checksum)
        assert (
            forward
            is session.executor.batch(
                1, 1, phase=session.executor.decode_phase(session.slots)
            ).forward
        )
        assert tokens == row.setdefault("prefill_ids", list(tokens))
        graph = (
            original
            if mode == "original"
            else stack.enter_context(plan.capture(resources=()))
        )
        outputs = {}

        def snapshot(plan=plan, outputs=outputs):
            for j, entry in enumerate(plan):
                submit(forward.device, [entry])
                if j in changed:
                    name = forward.definition.calls[j].arguments[-1]
                    outputs[j] = sha256(
                        forward.buffers[name].to_numpy().tobytes()
                    ).hexdigest()

        for step in range(4):
            forward.graph = graph if step else SimpleNamespace(launch=snapshot)
            try:
                tokens = session.step(tokens)
                logits = session.read_feature("logits")
                assert np.isfinite(logits).all()
            finally:
                forward.graph = original
            sample = dict(
                step=step,
                tokens=list(tokens),
                logits=sha256(logits.tobytes()).hexdigest(),
                intermediates=outputs if not step else {},
            )
            if mode == "original":
                golden.append(sample)
                continue
            assert sample == golden[step], (
                mode,
                step,
                [j for j in outputs if outputs[j] != golden[0]["intermediates"][j]],
            )
            if not step:
                assert len(outputs) == 150
                scratch = {
                    str(j): _check_staged_values(forward, check)
                    for j, check in checks.items()
                }
                assert row.setdefault("scratch", scratch) == scratch
            result = dict(**sample, mode=mode, bitwise=True)
            row["samples"].append(result)
            if mode != "traced" or not step:
                continue
            raw, overlap, coverage = {}, {}, {}
            for j, (ticks, cut) in times.items():
                values = ticks.to_numpy().reshape(-1, 2)
                raw[str(j)] = values
                intervals = (
                    values.astype(np.int64) - int(values[0, 0]) + 2**31
                ) % 2**32 - 2**31
                assert np.all(intervals[:, 1] > intervals[:, 0])
                overlap[str(j)] = _intersecting_blocks(intervals[cut:], intervals[:cut])
                coverage[str(j)] = _interval_coverage(intervals[:cut], intervals[cut:])
            file = recorder.directory / f"{row['phase']}-{step}.npz"
            np.savez_compressed(file, **raw)
            recorder.artifact(file, file.name)
            result.update(
                raw=file.name, overlapping_blocks=overlap, interval_ticks=coverage
            )
            print(
                row["phase"],
                step,
                "overlapping boundaries",
                sum(n > 0 for n in overlap.values()),
                "of",
                len(times),
                flush=True,
            )
    row.update(reference=golden, status="ok", bitwise=True)


@pytest.mark.skipif(
    os.environ.get("AKAS_HIP_DECODE_TRACE")
    not in ("1", "expressions", "interleaved", "nested"),
    reason="local HIP trace",
)
def test_decode_prefix_overlap():
    from contextlib import ExitStack
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.session import Session
    from akas.optimization.context import dependency_sources
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for, prompts

    root = Path("build/hip-dispatch-history")
    expressions = os.environ["AKAS_HIP_DECODE_TRACE"] in (
        "expressions",
        "interleaved",
        "nested",
    )
    bundle = Path("build/hip-pdl-projections") / (
        "historical-unpack" if expressions else "historical-tiles-prefetch"
    )
    qualification = load_record(
        root,
        "20261231211759092869-b8115056"
        if expressions
        else "20270101031357829937-b4801fdd",
    )
    assert qualification["status"] == "passed"
    assert qualification["metadata"]["program_sha256"] == digest(
        bundle / "program.json"
    )
    assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    meta = dict(
        purpose="diagnostic",
        protocol="hip-model-expression-trace-v3"
        if os.environ["AKAS_HIP_DECODE_TRACE"] == "nested"
        else "hip-model-expression-trace-v2"
        if expressions
        else "hip-decode-prefix-trace-v1",
        provider="hip",
        target=PROFILE.target,
        model=PROFILE.model,
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        qualification_run_id=qualification["id"],
    )
    recorder = Recorder(
        root,
        meta,
        dependency_sources=dependency_sources(),
        change="Trace independent packed expressions across all decode layers"
        if expressions
        else "Trace staged weights on recurrent, FFN and vocabulary decode boundaries",
    )
    print("decode staging", recorder.id, flush=True)
    rows = []
    try:
        recorder.program(bundle)
        program = read_program(bundle)
        with (
            device_for(PROFILE) as device,
            PROFILE.model_class(
                PROFILE.checkpoint,
                bundle,
                device,
                checkpoint_options={"tokenizer": False},
                graphs=True,
            ) as model,
            Session(model, batch=1, chunk=512, timeout=900) as session,
        ):
            meta["device"] = dict(device.info)
            for phase, prefix in (
                ("decode", 512),
                ("decode_long", program["decode_phases"]["threshold"]),
            ):
                prompt = prompts(prefix, PROFILE.vocab)
                row = dict(
                    case=dict(
                        batch=1, prompt=prefix, generated=5 if expressions else 11
                    ),
                    status="error",
                    phase=phase,
                    regions=[],
                    prompt_ids=prompt,
                )
                rows.append(row)
                data = read_forward(
                    bundle
                    / next(p["path"] for p in program["phases"] if p["phase"] == phase)
                )
                forward = model.batch(1, 1, phase=phase).forward
                with ExitStack() as stack:
                    if expressions:
                        _chain_replays(
                            session, forward, data, bundle, recorder, stack, row
                        )
                        continue
                    pairs = {}
                    for index in (1, 5, 6, 275):
                        pairs[index] = _stage_pair(
                            forward,
                            data,
                            bundle,
                            recorder,
                            stack,
                            index,
                            f"{phase}-{index}",
                        )
                        row["regions"].append(pairs[index][0])
                    row["prefill_ids"], row["samples"] = _decode_replays(
                        session, forward, pairs, recorder, stack, prompt
                    )
                    row.update(status="ok", bitwise=True)
    except BaseException as exc:
        meta["error"] = repr(exc)
        raise
    finally:
        record = recorder.update(
            dict(schema="akas.benchmark.v1", metadata=meta, results=rows),
            final=True,
            status="failed" if "error" in meta else None,
        )
    assert record["status"] == "passed"
