"""HIP specializations and shared bindings.

The HIP provider registers portable implementations from kernel.py. Provider-
specific specializations remain in this module.
"""

from . import kernel as _kernel
from .definition import (
    IMPLEMENTATIONS as _CHOICES,
    SHARED_KERNELS as _SHARED_KERNELS,
)


def __getattr__(name):
    if name.startswith("_kernel_"):
        return getattr(_kernel, name.removeprefix("_kernel_"))
    if name in _SHARED_KERNELS:
        return getattr(_kernel, _SHARED_KERNELS[name])
    try:
        return getattr(_kernel, name)
    except AttributeError:
        pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def msvc_expf(T):
    """MSVCRT/UCRT single-precision exp, including its non-CR rounding."""
    import builtins
    import math

    table = [math.exp2(j / 64) for j in builtins.range(64)]

    def select(j, lo, hi):
        if lo == hi:
            return T.float64(table[lo])
        mid = (lo + hi) // 2
        return T.if_then_else(j <= mid, select(j, lo, mid), select(j, mid + 1, hi))

    @T.macro
    def exp(value):
        xf = T.cast(value, "float32")
        result = T.alloc_var("float32")
        if xf > T.float32(88.7228394):
            result = T.cast(T.exp(T.cast(xf, "float64")), "float32")
        elif xf < T.float32(-104.0):
            result = T.float32(0.0)
        else:
            x = T.cast(xf, "float64")
            scaled = T.call_extern(
                "float64", "__dmul_rn", x, T.float64(64 / math.log(2))
            )
            n = T.cast(T.call_extern("float64", "rint", scaled), "int32")
            dn = T.cast(n, "float64")
            r = T.call_extern(
                "float64",
                "fma",
                -dn,
                T.float64(math.log(2) / 64),
                x,
            )
            j = n & 63
            m = n >> 6
            z = T.call_extern("float64", "__dmul_rn", r, r)
            t1 = T.call_extern(
                "float64", "fma", r, T.float64(1.0 / 6.0), T.float64(0.5)
            )
            p = T.call_extern("float64", "fma", t1, z, r)
            tj = T.alloc_var("float64")
            tj = T.float64(table[0])
            tj = select(j, 0, 63)
            q = T.call_extern("float64", "fma", tj, p, tj)
            exponent = (T.cast(m, "int64") + 1023) << 52
            two_m = T.reinterpret("float64", exponent)
            result = T.cast(T.call_extern("float64", "__dmul_rn", two_m, q), "float32")
        return result

    return exp


def sleef_exp(T):
    """SLEEF single-precision exp_u10 arithmetic used by ATen CPU vectors."""

    def pow2i(exponent):
        m = T.max(exponent + 127, 0)
        m = T.min(m, 255)
        return T.reinterpret("float32", m << 23)

    @T.macro
    def exp_u10(value):
        scaled = T.call_extern(
            "float32",
            "__fmul_rn",
            value,
            T.float32(1.4426950408889634),
        )
        q = T.cast(T.call_extern("float32", "rintf", scaled), "int32")
        qf = T.cast(q, "float32")
        s = T.ieee_fmaf(qf, T.float32(-0.693145751953125), value)
        s = T.ieee_fmaf(qf, T.float32(-1.428606765330187e-06), s)
        u = T.float32(0.00019852761761285365)
        u = T.ieee_fmaf(u, s, T.float32(0.0013930435525253415))
        u = T.ieee_fmaf(u, s, T.float32(0.0083333607763052))
        u = T.ieee_fmaf(u, s, T.float32(0.041666485369205475))
        u = T.ieee_fmaf(u, s, T.float32(0.1666666716337204))
        u = T.ieee_fmaf(u, s, T.float32(0.5))
        square = T.call_extern("float32", "__fmul_rn", s, s)
        u = T.float32(1.0) + T.ieee_fmaf(square, u, s)
        first = q >> 1
        second = q - first
        u = T.call_extern("float32", "__fmul_rn", u, pow2i(first))
        u = T.call_extern("float32", "tensor_round_f32", u)
        u = T.call_extern("float32", "__fmul_rn", u, pow2i(second))
        u = T.if_then_else(value < -104.0, T.float32(0.0), u)
        u = T.if_then_else(value > 100.0, T.infinity("float32"), u)
        return u

    return exp_u10


def sleef_gelu(T):
    """Match ATen's vectorized exact GELU (A&S erf + SLEEF exp)."""
    exp_u10 = sleef_exp(T)

    @T.macro
    def gelu(value):
        scaled = value * T.float32(0.7071067811865476)
        magnitude = T.abs(scaled)
        denominator = T.ieee_fmaf(T.float32(0.3275911), magnitude, T.float32(1.0))
        t = T.float32(1.0) / denominator
        poly = T.ieee_fmaf(T.float32(1.061405429), t, T.float32(-1.453152027))
        poly = T.ieee_fmaf(poly, t, T.float32(1.421413741))
        poly = T.ieee_fmaf(poly, t, T.float32(-0.284496736))
        poly = T.ieee_fmaf(poly, t, T.float32(0.254829592))
        square = T.call_extern("float32", "__fmul_rn", scaled, scaled)
        exp_value = exp_u10(-square)
        scaled_exp = T.call_extern("float32", "__fmul_rn", -exp_value, t)
        erf = T.ieee_fmaf(scaled_exp, poly, T.float32(1.0))
        erf = T.if_then_else(scaled < 0, -erf, erf)
        return (value * T.float32(0.5)) * (T.float32(1.0) + erf)

    return gelu


def onednn_gelu(T):
    """Match oneDNN's non-AVX512 erf GELU approximation."""
    exp_u10 = onednn_exp(T)

    @T.macro
    def gelu(value):
        scaled = value * T.float32(0.7071067690849304)
        magnitude = T.abs(scaled)
        denominator = T.ieee_fmaf(
            T.float32(0.32759109139442444), magnitude, T.float32(1.0)
        )
        t = T.float32(1.0) / denominator
        poly = T.ieee_fmaf(
            T.float32(1.0614054203033447), t, T.float32(-1.453152060508728)
        )
        poly = T.ieee_fmaf(poly, t, T.float32(1.421413779258728))
        poly = T.ieee_fmaf(poly, t, T.float32(-0.2844967246055603))
        poly = T.ieee_fmaf(poly, t, T.float32(0.2548295855522156))
        square = T.call_extern("float32", "__fmul_rn", scaled, scaled)
        exp_value = exp_u10(-square)
        scaled_exp = T.call_extern("float32", "__fmul_rn", -exp_value, t)
        erf = T.ieee_fmaf(scaled_exp, poly, T.float32(1.0))
        erf = T.if_then_else(scaled < 0, -erf, erf)
        half_value = value * T.float32(0.5)
        return T.ieee_fmaf(erf, half_value, half_value)

    return gelu


def onednn_exp(T):
    """Match oneDNN's non-AVX512 vector exp approximation."""

    @T.macro
    def exp(value):
        clamped = T.min(
            T.max(value, T.float32(-87.3365478515625)),
            T.float32(88.72283935546875),
        )
        scaled = T.call_extern(
            "float32",
            "__fmul_rn",
            clamped,
            T.float32(1.4426950216305256),
        )
        scaled = T.call_extern("float32", "__fadd_rn", scaled, T.float32(0.5))
        integer = T.floor(scaled)
        remainder = T.ieee_fmaf(-integer, T.float32(0.6931471824645996), clamped)
        exponent = T.cast(integer, "int32") - 1
        number = (exponent + 127) << 23
        power = T.reinterpret("float32", number)
        power = T.if_then_else(
            value < T.float32(-87.3365478515625), T.float32(0.0), power
        )
        poly = T.float32(0.008289290596067429)
        poly = T.ieee_fmaf(poly, remainder, T.float32(0.0418978214263916))
        poly = T.ieee_fmaf(poly, remainder, T.float32(0.16667652124619484))
        poly = T.ieee_fmaf(poly, remainder, T.float32(0.4999915063381195))
        poly = T.ieee_fmaf(poly, remainder, T.float32(0.9999997019767761))
        poly = T.ieee_fmaf(poly, remainder, T.float32(1.0))
        result = T.call_extern("float32", "__fmul_rn", poly, power)
        result = T.call_extern("float32", "tensor_round_f32", result)
        return T.call_extern("float32", "__fmul_rn", result, T.float32(2.0))

    return exp


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
