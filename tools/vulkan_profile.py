"""Attribute a compiled WebGPU phase using synchronized prepared call groups.

These isolated hot-buffer timings diagnose bottlenecks; they are not additive
end-to-end inference measurements. No generated model state is used as a quality
reference. Keep each original kernel and buffer binding intact.
"""

import argparse
from collections import Counter
from pathlib import Path

from akas.benchmarking.provenance import digest, write
from akas.execution.plan import ExecutionPlan
from akas.models.lfm2.model import LFM2
from tools.context_sweep import vulkan_device


def profile_vision(args):
    """Profile the exact retained fixed-forward program, not a recomposition."""
    import json
    import traceback
    import numpy as np
    from tensor.compiler.tuning import measure
    from akas.benchmarking.history import Recorder
    from akas.models.loopdvr import LoopDVR
    from akas.tensor.device import vulkan_device as vision_device

    index = args.program / "vision.json"
    manifest = json.loads(index.read_text())
    phase = args.program / manifest["phases"]["predict"]["1"]["path"]
    meta = dict(
        model=manifest["model_id"],
        runtime="akas",
        provider="webgpu",
        protocol="prepared-kernel-diagnostic-v1",
        weight_format="f32",
        program_sha256=digest(index),
        checkpoint_sha256=digest(args.checkpoint),
        scope="synchronized prepared graph and isolated hot-buffer calls; diagnostic, not additive",
    )
    recorder = Recorder(
        args.history,
        meta,
        kind="diagnostic",
        change="Fixed forward prepared graph and kernel attribution",
    )
    result = dict(metadata=meta, kernels=[])
    status = "failed"
    try:
        recorder.artifact(index, "program/vision.json")
        recorder.artifact(phase, "program/forward.json")
        with (
            vision_device() as device,
            LoopDVR(
                LoopDVR.checkpoint_type(args.checkpoint), args.program, device
            ) as model,
        ):
            meta["device"] = dict(device.info)
            image = (
                np.random.default_rng(17)
                .uniform(-2, 2, (640, 640, 3))
                .astype("float32")
            )
            model.predict(image)
            forward = model._forward
            result["dispatches"] = len(forward.plan)
            result["prepared_forward"] = measure(
                device, forward.run, warmup=2, samples=5, repeats=3
            )
            print("Complete prepared forward:", result["prepared_forward"], flush=True)
            counts = Counter(call.key for call in forward.definition.calls)
            seen = set()
            for call, entry in zip(forward.definition.calls, forward.plan):
                if call.key in seen or (args.kinds and call.kind not in args.kinds):
                    continue
                seen.add(call.key)
                plan = ExecutionPlan(device, [entry] * args.dispatches, labeled=True)
                prepared = plan.capture(
                    resources=tuple(forward.buffers.values()) + (entry[0],)
                )
                try:
                    timing = measure(
                        device, prepared.launch, warmup=2, samples=5, repeats=1
                    )
                finally:
                    prepared.close()
                row = dict(
                    kind=call.kind,
                    parameters=call.parameters,
                    count=counts[call.key],
                    timing=timing,
                    dispatches_per_plan=args.dispatches,
                    weighted_seconds=counts[call.key]
                    * timing["median_seconds"]
                    / args.dispatches,
                )
                result["kernels"].append(row)
                print(
                    row["kind"],
                    row["parameters"],
                    row["count"],
                    round(1000 * row["weighted_seconds"], 3),
                    flush=True,
                )
            status = "passed"
    except BaseException:
        result["error"] = traceback.format_exc()
        raise
    finally:
        result["kernels"].sort(key=lambda row: row["weighted_seconds"], reverse=True)
        write(args.out, result)
        recorder.artifact(args.out, "profile.json")
        recorder.update(
            dict(schema="akas.benchmark.v1", metadata=meta, results=[]),
            final=True,
            status=status,
        )
        print("Recorded diagnostic:", recorder.id, flush=True)


def profile(args):
    from tensor.compiler.tuning import measure
    import numpy as np
    from akas.memory.transfer import write as transfer

    result = dict(
        program_sha256=digest(args.program / "program.json"),
        chunk=args.chunk,
        context_position=args.position,
        scope="isolated hot-buffer prepared kernels; diagnostic only",
        kernels=[],
    )
    with vulkan_device() as device:
        with LFM2(
            args.checkpoint,
            args.program,
            device,
            graphs=True,
            checkpoint_options={"tokenizer": False},
        ) as model:
            slot = model.admit()
            frame = model.batches.select(1, args.chunk)
            positions = [args.position]
            frame.prepare([slot], [[1] * args.chunk], positions)
            transfer(
                device, frame.buffers["positions"], np.array(positions, dtype="int32")
            )
            frame.forward.run()
            device.synchronize()
            counts = Counter(call.key for call in frame.forward.definition.calls)
            seen = set()
            for graph_call, entry in zip(
                frame.forward.definition.calls, frame.forward.plan
            ):
                if graph_call.key in seen:
                    continue
                seen.add(graph_call.key)
                plan = ExecutionPlan(device, [entry] * 16)
                prepared = plan.capture(
                    resources=tuple(frame.buffers.values()) + (entry[0],)
                )
                try:
                    timing = measure(
                        device, prepared.launch, warmup=2, samples=5, repeats=1
                    )
                finally:
                    prepared.close()
                row = dict(
                    kind=graph_call.kind,
                    parameters=graph_call.parameters,
                    count=counts[graph_call.key],
                    timing=timing,
                )
                row["dispatches_per_plan"] = 16
                row["weighted_seconds"] = (
                    counts[graph_call.key] * timing["median_seconds"] / 16
                )
                result["kernels"].append(row)
                write(args.out, result)
            result["device"] = device.info
    result["kernels"].sort(key=lambda r: r["weighted_seconds"], reverse=True)
    write(args.out, result)
    for row in result["kernels"]:
        print(
            row["kind"],
            row["parameters"],
            row["count"],
            round(row["weighted_seconds"] * 1000, 3),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--position", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--vision",
        action="store_true",
        help="profile a retained fixed-image forward bundle",
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        help="limit vision attribution to these operation families",
    )
    parser.add_argument("--dispatches", type=int, default=16)
    parser.add_argument("--history", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    if args.dispatches < 1:
        parser.error("--dispatches must be positive")
    (profile_vision if args.vision else profile)(args)
