"""Compare the routed expert chain with and without contiguous FP8 packing."""

from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import tensor
from tensor.compiler.search import ScheduleProfile
from tensor.compiler.tuning import cuda_working_set, measure_cuda_sequence

from akas.artifacts.read import artifact_path
from akas.benchmarking.history import Recorder
from akas.compilation.compile import plan
from akas.compilation.emit import compile_kernel
from akas.execution.plan import ExecutionPlan
from akas.graph import Graph


def routed_graph(rows, packed):
    graph = Graph(contract="block-fp8", phase="prefill")
    experts, top, block_m = 256, 8, 32 if rows <= 2048 else 64
    depth, inner = 2048, 512
    from akas.ops.moe.definition import tile_capacity, tile_layouts

    layout = {"max_block_m": block_m}
    tile_count = tile_capacity(rows, top, experts, block_m)
    tile_shape = (tile_count,)
    if packed:
        tile_shape = (tile_layouts(layout), (rows * top + 3) // 4 + experts)

    def buffer(name, shape, dtype="uint8"):
        return graph.buffer(name, shape, dtype)

    routes = dict(
        counts=buffer("counts", (experts,), "int32"),
        routes=buffer("routes", (experts, rows), "int32"),
        tile_experts=buffer("tile_experts", tile_shape, "int32"),
        tile_offsets=buffer("tile_offsets", tile_shape, "int32"),
    )
    x = buffer("x", (rows, depth))
    xsc = buffer("xsc", (rows, depth // 128), "float32")
    common = dict(r=rows, top=top, experts=experts, block_m=block_m, compact=True)
    if packed:
        tiling = {key: common[key] for key in ("r", "top", "experts")} | layout
        graph(
            "expert_tile_map", tiling, routes["counts"], routes["tile_experts"],
            routes["tile_offsets"],
        )
        px = buffer("px", (tile_count * block_m, depth))
        ps = buffer("ps", (tile_count * block_m, depth // 128), "float32")
        offsets = buffer("offsets", (experts,), "int32")
        graph("expert_pack", dict(tiling, k=depth), x=x, activation_scales=xsc,
              **routes, packed=px, packed_scales=ps, expert_offsets=offsets)
        x, xsc = px, ps
        routes["expert_offsets"] = offsets
        common.update(tile_map=True, packed_input=True, **layout)
        down_shape = (tile_count * block_m,)
    else:
        graph("expert_tiles", common, routes["counts"], routes["tile_experts"],
              routes["tile_offsets"])
        down_shape = (rows, top)
    w = buffer("w", (experts, inner, depth))
    w2 = buffer("w2", w.shape)
    ws = buffer("ws", (experts, inner // 128, depth // 128), "bfloat16")
    ws2 = buffer("ws2", ws.shape, "bfloat16")
    mid = buffer("mid", (*down_shape, inner))
    scale = buffer("ms", (*down_shape, inner // 128), "float32")
    graph(
        "fp8_expert_swiglu", dict(common, k=depth, o=inner, routed_input=False,
                                 partitions=1, product_dtype="bfloat16",
                                 activation_dtype="bfloat16",
                                 **({"packed_output": True} if packed else {})),
        x=x, activation_scales=xsc, w=w, scales=ws, w2=w2, scales2=ws2,
        **routes, out=mid, output_scales=scale,
    )
    down = buffer("down", (experts, depth, inner))
    ds = buffer("ds", (experts, depth // 128, inner // 128), "bfloat16")
    out = buffer("out", (rows, top, depth), "bfloat16")
    graph(
        "expert_partial", dict(common, k=inner, o=depth, routed_input=True,
                               partitions=1, output_dtype="bfloat16"),
        x=mid, activation_scales=scale, w=down, scales=ds, **routes, out=out,
    )
    return graph


def setup(folder, graph, device, inputs, stack):
    from akas.compilation.validate import kernel_bindings

    target = "sm_89"
    profile = ScheduleProfile(dict(
        schema="tensor.schedule-profile.v1", provider="cuda", target=target,
        entries=[
            dict(operation=kind, parameters=p, schedule={
                "fp8_expert_swiglu": dict(threads=256, stages=2, reuse_partial=True),
                "expert_partial": dict(columns=64, threads=128, stages=1, activation_vector=16),
            }.get(kind, {}))
            for kind, p in graph.requirements().values()
        ],
    ))
    built = plan(graph, target=target, schedules=profile)
    graph = Graph.from_metadata(built.manifest["forward"])
    binaries = {}
    for kernel in built.kernels:
        descriptor = compile_kernel(folder, kernel, target=target)
        exe = device.load(artifact_path(folder, descriptor))
        stack.callback(exe.release)
        binaries[kernel.key] = exe
    buffers = {}
    for name, spec in graph.buffers.items():
        if name in inputs:
            value = device.from_numpy(inputs[name], dtype="bfloat16" if spec.dtype == "bfloat16" else None)
        else:
            value = device.empty(spec.shape, spec.dtype)
        stack.callback(value.release)
        buffers[name] = value
    sequence = []
    for call in graph.calls:
        exe = binaries[call.key]
        signature = exe.manifest["arguments"]
        kernel_bindings(graph, call.key, signature)
        names = call.arguments or tuple(call.bindings[row["name"]] for row in signature)
        args = tuple(buffers[name] for name in names)
        execution = ExecutionPlan(device)
        execution.bind(exe, args)
        graph_launch = execution.capture(resources=(exe, *args))
        stack.callback(graph_launch.close)
        sequence.append(graph_launch.launch)
    return sequence, buffers["out"]


def inputs(rows):
    rng = np.random.default_rng(421)
    experts, inner, cols, top = 256, 512, 2048, 8
    counts = np.zeros(experts, dtype="int32")
    routes = np.full((experts, rows), -1, "int32")
    for row in range(rows - 1):
        for rank, expert in enumerate(rng.choice(experts, top, replace=False)):
            routes[expert, counts[expert]] = row * top + rank
            counts[expert] += 1
    bits = np.array([56, 64, 184, 192], "uint8")

    def scales(shape):
        return np.full(shape, 0.0625, "float32")

    def random_fp8(shape):
        return bits[rng.integers(0, len(bits), shape, dtype="uint8")]

    return dict(
        counts=counts, routes=routes, x=random_fp8((rows, cols)),
        xsc=scales((rows, cols // 128)), w=random_fp8((experts, inner, cols)),
        w2=random_fp8((experts, inner, cols)),
        ws=scales((experts, inner // 128, cols // 128)),
        ws2=scales((experts, inner // 128, cols // 128)),
        down=random_fp8((experts, cols, inner)),
        ds=scales((experts, cols // 128, inner // 128)),
    )


def main():
    info = {"protocol": "qwen4-expert-pack-cuda-sequence", "target": "sm_89"}
    run = Recorder("/tmp/opencode/qwen4-l4-checks", info, kind="diagnostic",
                   dependency_sources={"tensor": Path("/tmp/opencode/qwen4-tensor-dependency")})
    run.artifact(__file__, "probe.py")
    status = "failed"
    try:
        rows = 2048
        values = inputs(rows)
        measurements, outputs = {}, {}
        with tensor.Device() as dev, cuda_working_set(
            dev, 128 << 20, target="sm_89", out=run.directory / "working-set",
        ) as (flush, working_set):
            for packed in (False, True):
                tag = "packed" if packed else "unpacked"
                with ExitStack() as scope:
                    callbacks, out = setup(run.directory / tag, routed_graph(rows, packed), dev, values, scope)
                    measured = measure_cuda_sequence(dev, callbacks, warmup=2, samples=4, reset=flush)
                    outputs[tag] = out.to_numpy()[:-1].copy()
                    measurements[tag] = measured
                    print(tag, measured, flush=True)
        a, b = outputs["packed"], outputs["unpacked"]
        info.update(rows=rows, measurements=measurements, working_set=working_set,
                    exact_fraction=float(np.mean(a == b)),
                    max_abs=float(np.max(np.abs(a - b))))
        np.testing.assert_allclose(a, b, rtol=0.002, atol=0.002)
        status = "passed"
    finally:
        run.update({"metadata": info, "results": []}, final=True, status=status)
        print("PACKED EXPERT CHAIN", run.id, status, flush=True)


if __name__ == "__main__":
    main()
