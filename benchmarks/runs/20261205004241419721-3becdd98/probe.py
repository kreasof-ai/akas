"""Offline check of generic Tensor TMA lowering for BF16 panels on SM120."""

import json
from pathlib import Path
import subprocess
import sys


def tma_bf16(spec, schedule):
    """Use TileLang's TMA loader with SM120's fixed register allocation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    rows, depth, columns = (spec.parameters[name] for name in ("r", "k", "o"))
    m, n, k = schedule.get("tile", (64, 128, 64))
    threads = schedule.get("threads", 128)
    stages = schedule.get("stages", 3)

    @kernel
    def compute(
        x: Tensor((rows, depth), "bfloat16"),
        w: Tensor((columns, depth), "bfloat16"),
    ) -> Tensor((rows, columns), "float32"):
        out = output((rows, columns), "float32")
        with T.Kernel(T.ceildiv(columns, n), T.ceildiv(rows, m), threads=threads) as (
            column, row,
        ):
            T.disable_warp_group_reg_alloc()
            T.use_swizzle(8)
            lhs = T.alloc_shared((m, k), "bfloat16")
            rhs = T.alloc_shared((n, k), "bfloat16")
            accum = T.alloc_fragment((m, n), "float32")
            T.clear(accum)
            for block in T.Pipelined(depth // k, num_stages=stages):
                T.copy(x[row * m : row * m + m, block * k : block * k + k], lhs)
                T.copy(w[column * n : column * n + n, block * k : block * k + k], rhs)
                T.gemm(lhs, rhs, accum, transpose_B=True)
            T.copy(accum, out[row * m : row * m + m, column * n : column * n + n])
        return out

    return compute


def compile_case(directory, rows, depth, columns, mode, *, schedule=None):
    from akas.compilation.emit import build_artifact
    from akas.compilation.source import export_kernel
    from akas.kernels.spec import KernelSpec
    from tensor.artifacts.format import read_artifact
    from tensor.compiler.cuda import lowering

    defaults = lowering.lowering_options

    def options(target, kernel=None):
        config = defaults(target, kernel)
        if target == "sm_120" and mode != "async":
            config.update({"tl.disable_tma_lower": False,
                           "tl.disable_warp_specialized": mode == "tma"})
        return config

    spec = KernelSpec("bf16_linear", dict(r=rows, k=depth, o=columns), "block-fp8", "prefill")
    if schedule is None:
        schedule = dict(tile=(64, 128, 64), stages=3, threads=128)
    source = Path(directory) / f"{rows}-{depth}-{columns}-{mode}.py"
    module, factory = (
        ("qwen4_tma_trial", "tma_bf16")
        if mode == "tma-static" else ("akas.ops.linear.cuda", "streamed_bf16")
    )
    source.write_text("from akas.kernels.spec import KernelSpec\n" + export_kernel(
        module, factory, spec, schedule
    ))
    target = source.with_suffix(".tbin")
    lowering.lowering_options = options
    try:
        build_artifact(source, target, target="sm_120")
    finally:
        lowering.lowering_options = defaults
    metadata, _ = read_artifact(target)
    print(json.dumps(dict(mode=mode, rows=rows, launch=metadata["launch"],
                          descriptors=list(metadata.get("cuda_tensor_maps", {})))))
    return target


def compare_prefill(bundle, history):
    """Qualify and time representative BF16 panels against the measured phase binaries."""
    from contextlib import ExitStack

    import numpy as np
    import tensor
    from tensor.compiler.tuning import cuda_working_set, measure_cuda

    from akas.artifacts.read import artifact_path, read_program
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.execution.plan import ExecutionPlan
    from akas.ops.planning import validation

    bundle = Path(bundle)
    program = read_program(bundle)
    target = program["target"]
    if target != "sm_120":
        raise ValueError("SM120 BF16 TMA probe requires a Blackwell program")
    metadata = dict(protocol="qwen4-sm120-bf16-tma-operation", target=target,
                    program_sha256=digest(bundle / "program.json"), checks=[])
    recorder = Recorder(
        history, metadata, kind="diagnostic",
        dependency_sources={"tensor": Path(tensor.__file__).resolve().parents[1]},
    )
    recorder.artifact(__file__, "probe.py")
    status = "failed"
    try:
        with tensor.Device() as device, cuda_working_set(
            device, 128 << 20, target=target, out=recorder.directory / "working-set",
        ) as (flush, working_set):
            metadata["working_set"] = working_set
            for phase in program["phases"]:
                if phase["phase"] != "prefill":
                    continue
                manifest = json.loads(artifact_path(bundle, phase).read_text())
                for entry in manifest["kernels"].values():
                    p = entry["parameters"]
                    if entry["kind"] != "bf16_linear" or (p["k"], p["o"]) not in (
                        (2048, 8192), (4096, 2048),
                    ):
                        continue
                    report = dict(parameters=p, seed_sha256=entry["sha256"])
                    binary = compile_case(
                        recorder.directory, p["r"], p["k"], p["o"], "tma-static",
                        schedule={k: v for k, v in (entry.get("schedule") or {}).items()
                                  if k in ("tile", "stages", "threads")},
                    )
                    report["tma_sha256"] = digest(binary)
                    with ExitStack() as resources:
                        base = device.load(artifact_path(bundle, entry))
                        candidate = device.load(binary)
                        for exe in (base, candidate):
                            resources.callback(exe.release)
                        arguments = base.manifest["arguments"]
                        if arguments != candidate.manifest["arguments"]:
                            raise ValueError("TMA changes the dense projection ABI")
                        case = validation("bf16_linear", p, arguments)
                        buffers = []
                        for arg in arguments:
                            value = device.from_numpy(
                                case.arguments[arg["name"]],
                                dtype="bfloat16" if arg["dtype"] == "bfloat16" else None,
                            )
                            buffers.append(value)
                            resources.callback(value.release)
                        for label, exe in (("seed", base), ("tma", candidate)):
                            exe.launch(*buffers)
                            np.testing.assert_allclose(
                                buffers[-1].to_numpy(), case.expected["out"],
                                rtol=case.rtol, atol=case.atol,
                            )
                            plan = ExecutionPlan(device)
                            plan.bind(exe, buffers)
                            graph = plan.capture(resources=(exe, *buffers))
                            resources.callback(graph.close)
                            report[label] = measure_cuda(
                                device, graph.launch, reset=flush, warmup=3, samples=7, repeats=2,
                            )
                    report["validated"] = True
                    metadata["checks"].append(report)
                    print("TMA QUALIFIED OPERATION", p, report["seed"]["median_gpu_seconds"],
                          report["tma"]["median_gpu_seconds"], flush=True)
        if not metadata["checks"]:
            raise ValueError("no requested BF16 prefill projection in the bundle")
        status = "passed"
    finally:
        recorder.update({"metadata": metadata, "results": []}, final=True, status=status)
        print("TMA OPERATION RUN", recorder.id, status, flush=True)


def main():
    from akas.benchmarking.history import Recorder

    meta = {"protocol": "qwen4-sm120-bf16-tma-feasibility", "target": "sm_120"}
    recorder = Recorder(
        "/tmp/opencode/qwen4-l4-checks", meta, kind="diagnostic",
        dependency_sources={"tensor": Path("/tmp/opencode/qwen4-tensor-dependency")},
    )
    recorder.artifact(__file__, "prototype.py")
    status = "failed"
    try:
        checks = []
        for rows in (2048, 8192):
            for mode in ("tma-static",):
                task = subprocess.run(
                    [sys.executable, __file__, "compile", str(recorder.directory),
                     str(rows), "2048", "8192", mode],
                    capture_output=True, text=True, timeout=90,
                )
                print(mode, rows, task.returncode, task.stdout[-1200:], task.stderr[-1200:],
                      flush=True)
                checks.append(dict(mode=mode, rows=rows, returncode=task.returncode,
                                   output=task.stdout[-1200:], error=task.stderr[-2400:]))
        meta["checks"] = checks
        status = "passed" if all(not row["returncode"] for row in checks) else "failed"
    finally:
        recorder.update({"metadata": meta, "results": []}, final=True, status=status)
        print("TMA OFFLINE", recorder.id, status, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compile"]:
        directory, rows, depth, columns, mode = sys.argv[2:]
        compile_case(directory, int(rows), int(depth), int(columns), mode)
    else:
        main()
