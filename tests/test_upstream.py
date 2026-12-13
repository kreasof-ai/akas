"""Reference dispatch and numerical contracts independent of the CUDA timer."""

from types import SimpleNamespace

import numpy as np
import pytest

from akas.compilation import upstream
from akas.compilation.tuning import SearchSettings
from akas.ops.planning import validation


def test_per_operation_references():
    settings = SearchSettings(
        matmul_relative=0.95, upstream_relative={"rms": 0.8, "projection_partial": 0.9}
    )
    assert settings.references() == {
        "rms": 0.8,
        "projection_partial": 0.9,
        "matmul": 0.95,
    }
    for invalid in ({"conv": 1}, {"rms": True}, {"attention": 0}, {"linear": np.nan}):
        with pytest.raises(ValueError):
            SearchSettings(upstream_relative=invalid)
    with pytest.raises(ValueError, match="duplicate"):
        SearchSettings(matmul_relative=0.8, upstream_relative={"matmul": 1})


def test_only_equivalent_projections_are_compared():
    types = dict(
        x="uint8",
        w="uint8",
        scales="bfloat16",
        activation_scales="float32",
        out="float32",
    )
    assert upstream._compatible("projection_partial", dict(k=256), types)
    assert not upstream._compatible(
        "projection_partial", dict(k=256, partitions=2), types
    )
    assert not upstream._compatible("fp8_linear", dict(k=256), dict(types, x="float16"))
    assert not upstream._compatible("linear", dict(o=128), types)
    for dtype in ("float16", "float32", "bfloat16"):
        typed = dict(x=dtype, w=dtype, out="float32")
        assert upstream._compatible("linear", dict(o=128), typed)
        assert not upstream._compatible("linear", dict(o=128, output_stride=256), typed)
        assert not upstream._compatible("linear", dict(o=128), dict(typed, bias=dtype))


def test_unpinned_upstream_never_executes(tmp_path, monkeypatch):
    source = tmp_path / "kernel.py"
    source.write_text("raise AssertionError('unexpected import')")
    monkeypatch.setenv("AKAS_DEEPSEEK_KERNEL", str(source))
    with pytest.raises(ValueError, match="SHA256"):
        upstream._deepseek()


@pytest.mark.parametrize("kind", ["rms", "add_rms", "swiglu"])
def test_low_precision_outputs_and_residual_rounding(kind):
    torch = pytest.importorskip("torch")
    p = dict(r=16, c=32, round_inputs=True, zero_centered=True, eps=1e-5)
    shapes = {"x": (16, 32), "out": (16, 32)}
    if kind == "swiglu":
        shapes["x"] = (16, 64)
    else:
        shapes["w"] = (32,)
    if kind == "add_rms":
        shapes.update(mixed=(16, 32), residual=(16, 32))
    types = {k: "bfloat16" if k in ("out", "residual") else "float32" for k in shapes}
    case = validation(
        kind, p, [dict(name=k, shape=s, dtype=types[k]) for k, s in shapes.items()]
    )
    args = {
        k: torch.tensor(v, dtype=getattr(torch, types[k]))
        for k, v in case.arguments.items()
        if k != "out"
    }
    result = upstream._prepare(torch, kind, p, args, types, case, {})()
    assert set(result) == ({"out", "residual"} if kind == "add_rms" else {"out"})
    for name, value in result.items():
        assert value.dtype == torch.bfloat16
        np.testing.assert_allclose(
            value.float().numpy(), case.expected[name], rtol=case.rtol, atol=case.atol
        )


def test_ragged_causal_reference_slices_each_history():
    torch = pytest.importorskip("torch")
    p = dict(r=8, chunk=4, h=4, kh=2, d=8, staged_mixed=True)
    lengths = []

    def flash(q, k, v, dropout, causal):
        assert causal and not dropout and q.dtype == k.dtype == v.dtype == torch.float16
        lengths.append(k.size(2))
        return (torch.ones_like(q),)

    module = SimpleNamespace(
        ops=SimpleNamespace(
            aten=SimpleNamespace(
                _scaled_dot_product_flash_attention=SimpleNamespace(default=flash)
            )
        ),
        cat=torch.cat,
    )
    inputs = dict(
        q=torch.empty(8, 32),
        keys=torch.empty(2, 2, 16, 8),
        values=torch.empty(2, 2, 16, 8),
        enabled=torch.tensor([1] * 7 + [0]),
    )
    pos = np.array([5, 6, 7, 8, 10, 11, 12, 13])
    result = upstream._flash(module, p, inputs, pos, {})()["out"]
    assert lengths == [9, 14]
    assert result.shape == (2, 4, 4, 8)
    assert result[-1, -1].count_nonzero() == 0 and result.sum() == 7 * 4 * 8
    pos[-1] -= 1
    with pytest.raises(ValueError, match="consecutive"):
        upstream._flash(module, p, inputs, pos, {})
