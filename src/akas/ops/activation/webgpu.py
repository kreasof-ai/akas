"""WebGPU specializations and shared bindings for activation."""

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple((choice for choice in _CHOICES if choice.provider == "webgpu"))


def capped_expert_activation_f32(spec, schedule):
    """Float32 WebGPU handoff of the reference's BF16-rounded capped activation."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, top, width = (p[name] for name in ("r", "top", "c"))
    gate_cap, up_cap = p["gate_cap"], p["up_cap"]

    from akas.quantization.storage.rounding import round_values

    rounded = round_values("bfloat16")

    @kernel
    def compute(
        x: Tensor((rows, top, 2 * width), "float32"),
        weights: Tensor((rows, top), "float32"),
    ) -> Tensor((rows, top, width), "float32"):
        out = output((rows, top, width), "float32")
        with T.Kernel(rows * top, T.ceildiv(width, 128), threads=128) as (route, tile):
            for lane in T.Parallel(128):
                col = tile * 128 + lane
                if col < width:
                    row, rank = route // top, route % top
                    gate = rounded(x[row, rank, 2 * col])
                    up = rounded(x[row, rank, 2 * col + 1])
                    capped_gate = gate_cap * T.tanh(gate / gate_cap)
                    capped_up = up_cap * T.tanh(up / up_cap)
                    value = (
                        capped_gate
                        / (1 + T.exp(-gate))
                        * capped_up
                        * weights[row, rank]
                    )
                    out[row, rank, col] = rounded(value)
        return out

    return compute


def capped_expert_activation_split(spec, schedule):
    """Capped SwiGLU for separately decoded native gate and up banks."""
    import tilelang.language as T
    from akas.kernels.kernel import Tensor, kernel, output

    p = {**spec.parameters, **schedule}
    rows, top, width = (p[name] for name in ("r", "top", "c"))
    gate_cap, up_cap = p["gate_cap"], p["up_cap"]

    from akas.quantization.storage.rounding import round_values

    rounded = round_values("bfloat16")

    @kernel
    def compute(
        gate: Tensor((rows, top, width), "float32"),
        up: Tensor((rows, top, width), "float32"),
        weights: Tensor((rows, top), "float32"),
    ) -> Tensor((rows, top, width), "float32"):
        out = output((rows, top, width), "float32")
        with T.Kernel(rows * top, T.ceildiv(width, 128), threads=128) as (route, tile):
            for lane in T.Parallel(128):
                col = tile * 128 + lane
                if col < width:
                    row, rank = route // top, route % top
                    gate_value = rounded(gate[row, rank, col])
                    up_value = rounded(up[row, rank, col])
                    capped_gate = gate_cap * T.tanh(gate_value / gate_cap)
                    capped_up = up_cap * T.tanh(up_value / up_cap)
                    value = (
                        capped_gate
                        / (1 + T.exp(-gate_value))
                        * capped_up
                        * weights[row, rank]
                    )
                    out[row, rank, col] = rounded(value)
        return out

    return compute
