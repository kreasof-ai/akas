"""Optional upstream comparisons using the actual qualified CUDA fixture."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path


_FP8_SHA = "ffee39fb93658b6ddd783c0932b1445cc4a007a061c0de2a40ac2a3b1563cc00"
_LIBRARIES = {
    "matmul": "torch.mm",
    "linear": "torch.mm",
    "bf16_linear": "torch.mm",
    "projection_partial": "DeepSeek-V3.fp8_gemm",
    "fp8_linear": "DeepSeek-V3.fp8_gemm",
    "rms": "torch.rms_norm",
    "add_rms": "torch.add+rms_norm",
    "swiglu": "torch.nn.functional.silu+mul",
    "attention": "aten._scaled_dot_product_flash_attention",
}


def validate_operations(requested):
    if not isinstance(requested, dict) or requested.keys() - _LIBRARIES.keys():
        raise ValueError("unknown upstream operation or invalid upstream_relative map")


def identity(kind, provider):
    if provider != "cuda":
        raise ValueError("automatic upstream calibration requires CUDA")
    import torch

    library = _LIBRARIES[kind]
    info = dict(library=library, torch=str(torch.__version__), cuda=torch.version.cuda)
    if library == "torch.mm":
        info.update(
            blas=str(torch.backends.cuda.preferred_blas_library()),
            precision=torch.get_float32_matmul_precision(),
            tf32=torch.backends.cuda.matmul.allow_tf32,
            reduced_precision_reduction=False,
        )
    elif library == "DeepSeek-V3.fp8_gemm":
        import triton

        info.update(triton=triton.__version__, source_sha256=_FP8_SHA)
    return info


def _deepseek():
    """Load exactly the pinned upstream code. Its autotuner keys omit M,
    so give each geometry its own tuner, outside capture and timing.
    """
    path = os.environ.get("AKAS_DEEPSEEK_KERNEL")
    if not path:
        raise ValueError("set AKAS_DEEPSEEK_KERNEL to the pinned DeepSeek-V3 kernel.py")
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != _FP8_SHA:
        raise ValueError("DeepSeek-V3 kernel.py SHA256 mismatch")
    namespace = {"__name__": "deepseek_v3_kernel", "__file__": path}
    exec(compile(source, path, "exec"), namespace)
    return namespace["fp8_gemm"], namespace["fp8_gemm_kernel"]


def _compatible(kind, p, types):
    """Refuse partial comparisons, in particular cache reads vs dense SDPA."""
    floating = {"float16", "bfloat16", "float32"}
    if types.get("out") not in floating:
        return False
    if kind == "attention":
        staged = p.get("staged_mixed", False)
        kv = "float16" if staged else "float32"
        expected = dict(
            q="float32",
            keys=kv,
            values=kv,
            positions="int32",
            enabled="int32",
            out="float32",
        )
        if not staged:
            expected.update(unused0="int32", unused1="int32")
        return (
            p.get("kv_dtype") == "sealkv"
            and (staged or p.get("dense_prefill", False))
            and types == expected
        )
    if kind in ("projection_partial", "fp8_linear"):
        return (
            p.get("partitions", 1) == 1
            and p["k"] % 128 == 0
            and types
            == dict(
                x="uint8",
                w="uint8",
                scales="bfloat16",
                activation_scales="float32",
                out="float32",
            )
        )
    if not set(types.values()) <= floating:
        return False
    if kind in ("matmul", "linear", "bf16_linear"):
        return (
            types.keys() == {"x", "w", "out"}
            and types["x"] == types["w"]
            and types["out"] == "float32"
            and not p.get("ggml")
            and p.get("output_stride", p["o"]) == p["o"]
            and not p.get("output_offset")
        )
    if kind == "rms":
        return types.keys() in ({"x", "w", "out"}, {"residual", "w", "out"})
    if kind == "add_rms":
        return types.keys() in (
            {"x", "residual", "w", "out"},
            {"x", "mixed", "residual", "w", "out"},
        )
    return (
        kind == "swiglu"
        and p.get("partitions", 1) == 1
        and types.keys() in ({"x", "out"}, {"x", "y", "out"})
    )


@contextmanager
def _precision(torch, dtype):
    backend = torch.backends.cuda.matmul
    if dtype == "float32":
        if torch.get_float32_matmul_precision() != "highest" or backend.allow_tf32:
            raise ValueError("upstream FP32 matmul requires IEEE FP32 without TF32")
        yield
        return
    name = (
        "allow_fp16" if dtype == "float16" else "allow_bf16"
    ) + "_reduced_precision_reduction"
    previous = getattr(backend, name)
    if hasattr(backend, name + "_split_k"):
        previous = (previous, getattr(backend, name + "_split_k"))
    try:
        setattr(backend, name, False)
        yield
    finally:
        setattr(backend, name, previous)


def _flash(torch, p, inputs, positions, details):
    import numpy as np

    chunk, h, kh, d = (p[k] for k in ("chunk", "h", "kh", "d"))
    batch = p["r"] // chunk
    q = inputs["q"].view(batch, chunk, h, d).transpose(1, 2)
    k, v = inputs["keys"], inputs["values"]
    if not p.get("staged_mixed"):
        k, v = (x.view(batch, chunk, kh, d).transpose(1, 2) for x in (k, v))
    pos = positions.reshape(batch, chunk)
    ends = (pos[:, -1] + 1).tolist()
    if (
        min(ends) < chunk
        or max(ends) > k.size(2)
        or not np.array_equal(pos, pos[:, :1] + np.arange(chunk))
    ):
        raise ValueError("FlashAttention requires consecutive lower-right causal rows")
    details.update(kv_lengths=ends, causal="lower_right", compute_dtype="float16")
    enabled = inputs["enabled"].view(batch, chunk, 1, 1)
    # Unlike SDPA's is_causal=True, this FlashAttention entry point aligns
    # unequal lengths at the bottom right. Never materialize a Q x K mask.
    flash = torch.ops.aten._scaled_dot_product_flash_attention.default
    groups = (
        [(slice(None), ends[0])]
        if len(set(ends)) == 1
        else [(slice(i, i + 1), end) for i, end in enumerate(ends)]
    )

    def run():
        rows = [
            flash(q[s].half(), k[s, :, :end].half(), v[s, :, :end].half(), 0.0, True)[0]
            for s, end in groups
        ]
        output = rows[0] if len(rows) == 1 else torch.cat(rows)
        return dict(
            out=output.transpose(1, 2)
            .contiguous()
            .float()
            .masked_fill_(enabled == 0, 0)
        )

    return run


def _prepare(torch, kind, p, inputs, types, case, details):
    out = getattr(torch, types["out"])
    if kind == "attention":
        return _flash(torch, p, inputs, case.arguments["positions"], details)
    x = inputs.get("x", inputs.get("residual"))
    if kind in ("fp8_linear", "projection_partial"):
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("DeepSeek-V3 fp8_gemm requires default FP32 output")
        gemm, tuner = _deepseek()
        a, b = (inputs[n].view(torch.float8_e4m3fn) for n in ("x", "w"))
        details.update(compute_dtype="float8_e4m3fn", block_size=128)

        def fp8():
            result = gemm(a, inputs["activation_scales"], b, inputs["scales"])
            details["config"] = str(tuner.best_config)
            return dict(out=result)

        return fp8
    if kind in ("matmul", "linear", "bf16_linear"):
        x = x.view(p["r"], p["k"])
        w = inputs["w"].view(p["o"], p["k"]).T
        if x.dtype == torch.float32:
            return lambda: dict(out=torch.mm(x, w))
        return lambda: dict(out=torch.mm(x, w, out_dtype=torch.float32))
    if kind == "swiglu":
        if "y" in inputs:
            gate, up = x, inputs["y"]
        else:
            gate, up = x.view(-1, 2 * p["c"]).chunk(2, dim=1)
        rounding = getattr(torch, p.get("round_dtype", types["out"]))

        def swiglu():
            a, b = gate, up
            if p.get("round_inputs"):
                a, b = a.to(rounding), b.to(rounding)
            return dict(out=(torch.nn.functional.silu(a.float()) * b.float()).to(out))

        return swiglu

    def rms():
        outputs = {}
        value = x.float()
        if kind == "add_rms":
            if p.get("round_inputs"):
                value = value.to(out).float()
            other = inputs.get("mixed", inputs["residual"])
            residual = (value + other.float()).to(getattr(torch, types["residual"]))
            outputs["residual"] = residual
            value = residual.float()
        weight = inputs["w"].float().view(p["c"])
        if p.get("zero_centered"):
            weight = weight + 1
        outputs["out"] = torch.rms_norm(
            value.view(-1, p["c"]), (p["c"],), weight, p["eps"]
        ).to(out)
        return outputs

    return rms


def calibrate(device, kind, parameters, arguments, case, settings, condition):
    """Replay the whole equivalent op, including casts, layout and epilogues."""
    from contextlib import nullcontext
    import numpy as np
    import torch
    from tensor.compiler.tuning import measure

    types = {arg["name"]: arg["dtype"] for arg in arguments}
    details = dict(library=_LIBRARIES[kind], arguments=arguments)
    if not _compatible(kind, parameters, types):
        return dict(
            **details, status="unsupported", reason="no equivalent upstream ABI"
        )
    stream = torch.cuda.ExternalStream(device.stream.value, device=device.ordinal)
    precision = (
        _precision(torch, types["x"])
        if details["library"] == "torch.mm"
        else nullcontext()
    )
    with (
        torch.cuda.device(device.ordinal),
        torch.cuda.stream(stream),
        precision,
        torch.autocast("cuda", enabled=False),
    ):
        inputs = {
            name: torch.as_tensor(
                value, dtype=getattr(torch, types[name]), device=stream.device
            )
            for name, value in case.arguments.items()
            if name != "out"
        }
        run = _prepare(torch, kind, parameters, inputs, types, case, details)
        run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()

        def reset():
            for value in outputs.values():
                value.zero_()
            if condition is not None:
                condition()

        timing = measure(
            device,
            graph.replay,
            reset=reset,
            warmup=settings.warmup,
            samples=settings.samples,
            repeats=settings.repeats,
        )
        for name, value in outputs.items():
            expected = case.expected[name]
            if value.dtype != getattr(torch, types[name]) or not value.is_contiguous():
                raise ValueError(f"{kind} upstream output ABI mismatch: {name}")
            actual = value.float().cpu().numpy().reshape(expected.shape)
            if name in case.comparators:
                case.comparators[name](actual, expected)
            else:
                np.testing.assert_allclose(
                    actual, expected, rtol=case.rtol, atol=case.atol, equal_nan=False
                )
    return dict(**details, **timing, status="passed", execution="cuda-graph")
