"""Isolated DP/TP/EP/PP communication profile for prefill and decode shapes.

This is a communication diagnostic, not a model benchmark. It uses Tensor's
runtime and Tensor-native NCCL and P2P providers; no framework or model kernels.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
import threading

from tensor.runtime.communication import (
    BoundCommunication,
    CommunicationPlan,
    Movement,
)
from tensor.runtime.dtypes import dtype as dtype_info


@dataclass(frozen=True)
class Shape:
    hidden: int = 4096
    prefill_tokens: int = 2048
    decode_tokens: int = 16
    experts: int = 8
    top_k: int = 2
    dtype: str = "bfloat16"
    dp_bytes: int = 64 << 20

    def tokens(self, phase):
        if phase == "prefill":
            return self.prefill_tokens
        if phase == "decode":
            return self.decode_tokens
        raise ValueError("phase must be prefill or decode")


def _activation_bytes(shape, tokens):
    return tokens * shape.hidden * dtype_info(shape.dtype).itemsize


def phase_movements(shape, phase, world_size):
    """Return strategy -> operation -> Movement for one phase and shape."""
    if world_size < 2:
        raise ValueError("communication profile needs at least two ranks")
    tokens = shape.tokens(phase)
    activation = _activation_bytes(shape, tokens)
    expert = activation * shape.top_k
    if expert % world_size:
        raise ValueError("expert traffic must split evenly across ranks")
    splits = (expert // world_size,) * world_size
    return {
        "DP": {
            "state_all_reduce": Movement(
                "all_reduce", shape.dp_bytes, shape.dtype, world_size
            )
        },
        "TP": {
            "all_reduce": Movement("all_reduce", activation, shape.dtype, world_size),
            "all_gather": Movement("all_gather", activation, shape.dtype, world_size),
            "reduce_scatter": Movement(
                "reduce_scatter", activation, shape.dtype, world_size
            ),
        },
        "EP": {
            "dispatch": Movement(
                "all_to_all",
                expert,
                shape.dtype,
                world_size,
                split_bytes=splits,
            ),
            "combine": Movement(
                "all_to_all",
                expert,
                shape.dtype,
                world_size,
                split_bytes=splits,
            ),
        },
        "PP": {
            "send_recv": Movement(
                "send_recv",
                activation,
                shape.dtype,
                world_size,
                source=0,
                destination=world_size - 1,
            )
        },
    }


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _allocate(device, nbytes, dtype):
    itemsize = dtype_info(dtype).itemsize
    if nbytes % itemsize:
        raise ValueError("movement bytes must contain whole elements")
    return device.empty(nbytes // itemsize, dtype)


def _calls(bound, movement, devices, *, backend="nccl"):
    calls = []
    if bound:
        begin = getattr(bound[0], "begin_call", None)
        if callable(begin):
            begin()
    for rank, (device, endpoint) in enumerate(zip(devices, bound)):
        current = movement
        if movement.kind == "all_reduce":
            buffers = (_allocate(device, movement.bytes, movement.dtype),)
        elif movement.kind == "all_gather":
            buffers = (
                _allocate(device, movement.bytes, movement.dtype),
                _allocate(device, movement.bytes * len(devices), movement.dtype),
            )
        elif movement.kind == "reduce_scatter":
            buffers = (
                _allocate(device, movement.bytes * len(devices), movement.dtype),
                _allocate(device, movement.bytes, movement.dtype),
            )
        elif movement.kind == "all_to_all":
            buffers = (
                _allocate(device, movement.bytes, movement.dtype),
                _allocate(device, movement.bytes, movement.dtype),
            )
        elif movement.kind == "send_recv":
            current = replace(
                movement,
                source=(rank - 1) % len(devices),
                destination=(rank + 1) % len(devices),
            )
            buffers = (
                _allocate(device, movement.bytes, movement.dtype),
                _allocate(device, movement.bytes, movement.dtype),
            )
        else:
            raise ValueError(f"unsupported profile movement: {movement.kind}")
        calls.append(
            BoundCommunication(
                endpoint,
                current,
                CommunicationPlan(backend, "auto"),
                buffers,
            )
        )
    return calls


def _measure(devices, calls, *, warmup, samples):
    from tensor.compiler.tuning import measure_cuda

    endpoints = []
    for call in calls:
        if call.communicator not in endpoints:
            endpoints.append(call.communicator)
    grouped = all(
        hasattr(endpoint, "group_start") and hasattr(endpoint, "group_end")
        for endpoint in endpoints
    )

    def invoke():
        started = []
        try:
            if grouped:
                for endpoint in endpoints:
                    endpoint.group_start()
                    started.append(endpoint)
            for call in calls:
                call.submit()
        finally:
            for endpoint in reversed(started):
                endpoint.group_end()
        for device in devices:
            device.synchronize()
        devices[0]._check()

    def setup_concurrently():
        errors = []

        def submit(call):
            try:
                call.submit()
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=submit, args=(call,)) for call in calls]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        if any(thread.is_alive() for thread in threads):
            raise RuntimeError("concurrent communication setup did not complete")
        if errors:
            raise errors[0]
        for device in devices:
            device.synchronize()
        devices[0]._check()

    devices[0]._check()
    if any(getattr(call.communicator, "concurrent_submit", False) for call in calls):
        setup_concurrently()
    timing = measure_cuda(
        devices[0],
        invoke,
        warmup=warmup,
        samples=samples,
        repeats=1,
    )
    return timing["completed_seconds"]


def _provider_factory(provider):
    if provider == "nccl":
        from tensor.providers.cuda.communication import NCCLCommunicator

        return NCCLCommunicator
    if provider == "p2p":
        from tensor.providers.cuda.p2p import P2PCommunicator

        return P2PCommunicator
    raise ValueError("provider must be nccl or p2p")


def _release(calls):
    for call in calls:
        for buffer in call.buffers:
            if not getattr(buffer, "_released", False):
                buffer.release()


def measure_primitives(
    world_size,
    shape,
    *,
    provider,
    sizes,
    warmup=3,
    samples=20,
    communicator_factory=None,
):
    """Measure isolated primitives for the analytical communication model."""
    import tensor as tx
    from tensor.compiler.communication import Observation
    from tensor.runtime.communication import Topology

    factory = communicator_factory or _provider_factory(provider)
    topology = Topology.full(
        world_size,
        bandwidth_gbps=0,
        latency_us=0,
        name=f"{provider}-{world_size}",
    )
    observations = []
    rows = {}
    with ExitStack() as resources:
        devices = [
            resources.enter_context(tx.Device(ordinal)) for ordinal in range(world_size)
        ]
        communicator = factory(tuple(devices))
        resources.callback(communicator.close)
        endpoints = [communicator.bind(device) for device in devices]
        for size in sizes:
            if size % world_size:
                continue
            size_rows = {}
            for kind in (
                "all_reduce",
                "all_gather",
                "reduce_scatter",
                "all_to_all",
                "send_recv",
            ):
                if kind == "send_recv":
                    movement = Movement(
                        kind,
                        size,
                        shape.dtype,
                        world_size,
                        source=0,
                        destination=1,
                    )
                elif kind == "all_to_all":
                    movement = Movement(
                        kind,
                        size,
                        shape.dtype,
                        world_size,
                        split_bytes=(size // world_size,) * world_size,
                    )
                else:
                    movement = Movement(kind, size, shape.dtype, world_size)
                calls = _calls(endpoints, movement, devices, backend=provider)
                try:
                    timings = _measure(devices, calls, warmup=warmup, samples=samples)
                    seconds = median(timings)
                    size_rows[kind] = {
                        "bytes": size,
                        "median_seconds": seconds,
                        "p95_seconds": _percentile(timings, 0.95),
                        "p99_seconds": _percentile(timings, 0.99),
                    }
                    observations.append(
                        Observation(
                            topology,
                            movement,
                            CommunicationPlan(provider, "auto"),
                            seconds,
                        )
                    )
                except Exception as error:
                    size_rows[kind] = {
                        "bytes": size,
                        "status": "error",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                finally:
                    _release(calls)
            rows[str(size)] = size_rows
    return topology, observations, rows


def profile(
    world_size,
    shape,
    *,
    provider="nccl",
    warmup=3,
    samples=20,
    phases=("prefill", "decode"),
    primitive_sizes=None,
    communicator_factory=None,
):
    import tensor as tx

    factory = communicator_factory or _provider_factory(provider)
    model = None
    topology = None
    if primitive_sizes:
        from tensor.compiler.communication import CommunicationModel

        topology, observations, primitive_rows = measure_primitives(
            world_size,
            shape,
            provider=provider,
            sizes=primitive_sizes,
            warmup=warmup,
            samples=samples,
            communicator_factory=communicator_factory,
        )
        try:
            model = CommunicationModel(observations)
        except ValueError:
            model = None
    result = {
        "scope": "isolated communication only; no model or compute kernels",
        "timing": "completed host-observed all-rank latency",
        "provider": provider,
        "world_size": world_size,
        "shape": asdict(shape),
        "phases": {},
    }
    if primitive_sizes:
        result["primitive_sweep"] = primitive_rows
        result["analytical_model"] = model is not None
    if provider == "p2p":
        result["provider_backend"] = "tensor-cuda-peer-copy"
        result["provider_algorithms"] = [
            "fused peer-read/peer-write kernels for small messages",
            "CUDA graph replay for repeated calls",
            "peer-copy/reduction-kernel fallback for large messages",
        ]
        result["stock_nccl_fallback"] = False
    with ExitStack() as resources:
        devices = [
            resources.enter_context(tx.Device(ordinal)) for ordinal in range(world_size)
        ]
        communicator = factory(tuple(devices))
        resources.callback(communicator.close)
        supported = getattr(communicator, "supported_movements", None)
        if supported is not None:
            result["supported_movements"] = sorted(supported)
        library_path = getattr(communicator, "library_path", None)
        if library_path:
            result["provider_library"] = library_path
        version = getattr(communicator, "version", None)
        if version:
            result["provider_version"] = version
        nccl_version = getattr(communicator, "nccl_version", None)
        if callable(nccl_version):
            result["backend_version"] = nccl_version()
        endpoints = [communicator.bind(device) for device in devices]
        for phase in phases:
            phase_result = {}
            for strategy, operations in phase_movements(
                shape, phase, world_size
            ).items():
                strategy_result = {}
                for name, movement in operations.items():
                    base = {
                        "bytes_per_rank": movement.bytes,
                        "kind": movement.kind,
                    }
                    if supported is not None and movement.kind not in supported:
                        strategy_result[name] = {
                            **base,
                            "status": "unsupported",
                            "reason": (
                                f"{provider} does not implement {movement.kind} "
                                "without a fallback backend"
                            ),
                        }
                        continue
                    calls = _calls(endpoints, movement, devices, backend=provider)
                    try:
                        timings = _measure(
                            devices, calls, warmup=warmup, samples=samples
                        )
                        seconds = median(timings)
                        row = {
                            **base,
                            "status": "measured",
                            "median_seconds": seconds,
                            "p95_seconds": _percentile(timings, 0.95),
                            "p99_seconds": _percentile(timings, 0.99),
                            "bandwidth_gbps": movement.bytes / seconds / 1e9,
                            "samples_seconds": timings,
                        }
                        if model is not None:
                            try:
                                predicted = model.predict(
                                    topology,
                                    movement,
                                    CommunicationPlan(provider, "auto"),
                                )
                                row["predicted_seconds"] = predicted
                                row["measured_to_predicted"] = seconds / predicted
                            except ValueError:
                                pass
                        strategy_result[name] = row
                    except Exception as error:
                        strategy_result[name] = {
                            **base,
                            "status": "error",
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    finally:
                        _release(calls)
                phase_result[strategy] = strategy_result
            result["phases"][phase] = phase_result
    return result


def compare_profiles(
    world_size,
    shape,
    *,
    providers=("nccl", "p2p"),
    warmup=3,
    samples=20,
    phases=("prefill", "decode"),
    primitive_sizes=None,
):
    """Measure providers in one process for a same-host comparison."""
    return {
        "scope": "same-process isolated communication comparison",
        "timing": "completed host-observed all-rank latency",
        "world_size": world_size,
        "shape": asdict(shape),
        "providers": {
            provider: profile(
                world_size,
                shape,
                provider=provider,
                warmup=warmup,
                samples=samples,
                phases=phases,
                primitive_sizes=primitive_sizes,
            )
            for provider in providers
        },
    }


def _utf8_stdio():
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def run_modal(args):
    import json
    import os

    _utf8_stdio()
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    import modal

    if world_cost(args.world_size, args.modal_gpu, args.modal_timeout) > args.budget:
        raise ValueError("estimated GPU cost exceeds budget")
    root = Path(__file__).resolve().parents[1]
    tensor_root = root.parent / "tensor"
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12"
        )
        .env(
            {
                "PYTHONPATH": "/workspace/tensor/src:/workspace/akas/src:/workspace/akas",
                "PYTHONUTF8": "1",
                "TENSOR_NCCL_LIBRARY": (
                    "/usr/local/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
                ),
            }
        )
        .uv_pip_install("numpy==2.5.3", "nvidia-nccl-cu13==2.30.7")
    )
    image = (
        image.add_local_dir(tensor_root / "src", "/workspace/tensor/src")
        .add_local_dir(root / "src", "/workspace/akas/src")
        .add_local_dir(root / "tools", "/workspace/akas/tools")
    )
    app = modal.App("akas-communication-profile")
    world_size = args.world_size
    shape = asdict(args.shape)
    warmup, samples = args.warmup, args.samples
    phases = ("prefill", "decode") if args.phase == "both" else (args.phase,)
    provider = args.provider
    compare = args.compare
    primitive_sizes = (
        (1 << 10, 4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20)
        if args.primitive_sweep
        else None
    )

    @app.function(
        image=image,
        gpu=f"{args.modal_gpu}:{world_size}",
        timeout=args.modal_timeout,
        cpu=8,
        memory=32768,
        scaledown_window=2,
        max_containers=1,
        serialized=True,
    )
    def execute_remote():
        if compare:
            return compare_profiles(
                world_size,
                Shape(**shape),
                providers=("nccl", "p2p"),
                warmup=warmup,
                samples=samples,
                phases=phases,
                primitive_sizes=primitive_sizes,
            )
        return profile(
            world_size,
            Shape(**shape),
            provider=provider,
            warmup=warmup,
            samples=samples,
            phases=phases,
            primitive_sizes=primitive_sizes,
        )

    with modal.enable_output(), app.run():
        result = execute_remote.remote()
    result["modal_gpu"] = args.modal_gpu
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def world_cost(world_size, gpu, seconds):
    rates = {
        "H100!": 4.29,
        "H100": 4.29,
        "H200": 4.99,
        "A100-80GB": 2.69,
        "A100-40GB": 2.19,
        "L40S": 1.99,
        "L4": 0.74,
        "A10": 0.99,
        "T4": 0.54,
    }
    if gpu not in rates:
        raise ValueError(f"no price for Modal GPU {gpu}")
    return rates[gpu] * world_size * seconds / 3600


def main(argv=None):
    from pathlib import Path

    _utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("nccl", "p2p"), default="nccl")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="measure NCCL and Tensor P2P in one process",
    )
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--prefill-tokens", type=int, default=2048)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--dp-bytes", type=int, default=64 << 20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument(
        "--phase", choices=("prefill", "decode", "both"), default="both"
    )
    parser.add_argument(
        "--primitive-sweep",
        action="store_true",
        help="measure primitive sizes and fit the analytical model before the use case",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("build/communication-profile.json")
    )
    parser.add_argument("--modal", action="store_true")
    parser.add_argument("--modal-gpu", default="H100!")
    parser.add_argument("--modal-timeout", type=int, default=300)
    parser.add_argument("--budget", type=float, default=8.0)
    args = parser.parse_args(argv)
    args.shape = Shape(
        hidden=args.hidden,
        prefill_tokens=args.prefill_tokens,
        decode_tokens=args.decode_tokens,
        experts=args.experts,
        top_k=args.top_k,
        dtype=args.dtype,
        dp_bytes=args.dp_bytes,
    )
    primitive_sizes = (
        (1 << 10, 4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20)
        if args.primitive_sweep
        else None
    )
    if args.modal:
        result = run_modal(args)
    else:
        phases = ("prefill", "decode") if args.phase == "both" else (args.phase,)
        if args.compare:
            result = compare_profiles(
                args.world_size,
                args.shape,
                providers=("nccl", "p2p"),
                warmup=args.warmup,
                samples=args.samples,
                phases=phases,
                primitive_sizes=primitive_sizes,
            )
        else:
            result = profile(
                args.world_size,
                args.shape,
                provider=args.provider,
                warmup=args.warmup,
                samples=args.samples,
                phases=phases,
                primitive_sizes=primitive_sizes,
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        import json

        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if "providers" in result:
        print(
            f"comparison, {result['world_size']} ranks, {args.shape.dtype}, "
            f"prefill={args.shape.prefill_tokens} tokens, "
            f"decode={args.shape.decode_tokens} tokens"
        )
        provider_results = result["providers"].items()
    else:
        provider_results = ((result["provider"], result),)
    for provider, provider_result in provider_results:
        print(f"[{provider}]")
        for phase, strategies in provider_result["phases"].items():
            for strategy, operations in strategies.items():
                for name, row in operations.items():
                    if row.get("status") != "measured":
                        print(
                            phase,
                            strategy,
                            name,
                            row.get("status", "unknown"),
                            row.get("reason", row.get("error", "")),
                        )
                        continue
                    print(
                        phase,
                        strategy,
                        name,
                        f"{row['median_seconds'] * 1e6:.1f} us",
                        f"{row['bandwidth_gbps']:.1f} GB/s",
                    )


if __name__ == "__main__":
    main()
