"""Independent NumPy references for diffusion primitives."""

import numpy as np

from akas.validation import ValidationCase, sample_arguments


def _case(values, out, rtol=2e-4, atol=2e-5):
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"] = out.astype("float32")
    return ValidationCase(values, expected, rtol=rtol, atol=atol)


def conv2d_validation(kind, p, signature):
    values = sample_arguments(signature)
    x = values["x"].astype("float64")
    w = values["weight"].astype("float64")
    b = values["bias"].astype("float64")
    h, width, c = x.shape
    oc, _, kh, kw = w.shape
    stride, pad = p.get("stride", 1), p.get("padding", kh // 2)
    oh, ow = (h + 2 * pad - kh) // stride + 1, (width + 2 * pad - kw) // stride + 1
    out = np.empty((oh, ow, oc), dtype="float64")
    for y in range(oh):
        for xx in range(ow):
            for n in range(oc):
                total = b[n]
                for ky in range(kh):
                    for kx in range(kw):
                        iy, ix = y * stride + ky - pad, xx * stride + kx - pad
                        if 0 <= iy < h and 0 <= ix < width:
                            total += np.dot(x[iy, ix], w[n, :, ky, kx])
                if p.get("activation") == "silu":
                    total = total / (1 + np.exp(-total))
                elif p.get("activation") == "gelu":
                    from math import erf

                    total = total * 0.5 * (1 + erf(total / np.sqrt(2)))
                out[y, xx, n] = total
    return _case(values, out)


def group_norm_validation(kind, p, signature):
    values = sample_arguments(signature)
    x = values["x"].astype("float64")
    h, w, c = x.shape
    groups = p["groups"]
    grouped = x.reshape(h * w, groups, c // groups)
    mean = grouped.mean(axis=(0, 2), keepdims=True)
    var = grouped.var(axis=(0, 2), keepdims=True)
    out = ((grouped - mean) / np.sqrt(var + p.get("eps", 1e-6))).reshape(h, w, c)
    out = out * values["scale"] + values["bias"]
    return _case(values, out)


def attention_validation(kind, p, signature):
    values = sample_arguments(signature)
    r, h, kh, d = (p[k] for k in ("r", "h", "kh", "d"))
    q = values["q"].astype("float64").reshape(r, h, d)
    k = values["k"].astype("float64").reshape(r, kh, d)
    v = values["v"].astype("float64").reshape(r, kh, d)
    scale = p.get("scale", d**-0.5)
    out = np.empty((r, h, d), dtype="float64")
    for head in range(h):
        source = head // (h // kh)
        scores = q[:, head] @ k[:, source].T * scale
        if p.get("causal", False):
            scores = np.where(
                np.tril(np.ones((r, r), dtype=bool)), scores, -1e30
            )
        scores -= scores.max(axis=1, keepdims=True)
        prob = np.exp(scores)
        prob /= prob.sum(axis=1, keepdims=True)
        out[:, head] = prob @ v[:, source]
    return _case(values, out.reshape(r, h * d))


def diffusion_rope_validation(kind, p, signature):
    values = sample_arguments(signature)
    x = values["x"].astype("float64")
    cos, sin = values["cosine"].astype("float64"), values["sine"].astype("float64")
    r, h, d = x.shape
    rotary = p.get("rotary", d)
    half, pairs = d // 2, rotary // 2
    out = np.empty_like(x)
    if p.get("interleaved", False):
        left, right = x[..., 0::2], x[..., 1::2]
        out[..., 0::2] = left
        out[..., 1::2] = right
        out[..., 0 : 2 * pairs : 2] = (
            left[..., :pairs] * cosine[:, None, :pairs]
            - right[..., :pairs] * sine[:, None, :pairs]
        )
        out[..., 1 : 2 * pairs : 2] = (
            left[..., :pairs] * sine[:, None, :pairs]
            + right[..., :pairs] * cosine[:, None, :pairs]
        )
    else:
        left, right = x[..., :half], x[..., half:]
        out[..., :half] = left
        out[..., half:] = right
        out[..., :pairs] = (
            left[..., :pairs] * cosine[:, None, :pairs]
            - right[..., :pairs] * sine[:, None, :pairs]
        )
        out[..., half : half + pairs] = (
            left[..., :pairs] * sine[:, None, :pairs]
            + right[..., :pairs] * cosine[:, None, :pairs]
        )
    return _case(values, out)


def modulate_validation(kind, p, signature):
    values = sample_arguments(signature)
    index = values["index"]
    x = values["x"].astype("float64")
    if kind == "modulate_indexed":
        out = x * (1 + values["scale"][index].astype("float64")) + values[
            "shift"
        ][index].astype("float64")
    else:
        gate = values["gate"][index].astype("float64")
        if p.get("tanh_gate", False):
            gate = np.tanh(gate)
        out = x + values["update"].astype("float64") * gate
    return _case(values, out)


def timestep_validation(kind, p, signature):
    values = sample_arguments(signature)
    dim, hidden = p["dim"], p["hidden"]
    half = dim // 2
    t = float(values["timestep"][0])
    freq = np.exp(-np.log(p.get("max_period", 10000)) * np.arange(half) / half)
    features = np.concatenate((np.cos(t * freq), np.sin(t * freq)))
    h = features @ values["weight1"].astype("float64").T + values["bias1"]
    h = h / (1 + np.exp(-h))
    out = h @ values["weight2"].astype("float64").T + values["bias2"]
    return _case(values, out)


def gelu_tanh_validation(kind, p, signature):
    values = sample_arguments(signature)
    x = values["x"].astype("float64")
    out = 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))
    return _case(values, out)


def situ_validation(kind, p, signature):
    values = sample_arguments(signature)
    hidden = values["hidden"].astype("float64")
    gate = values["gate"].astype("float64")
    a = 4 * np.tanh(gate * 0.25) / (1 + np.exp(-gate))
    b = 25 * np.tanh(hidden / 25)
    return _case(values, a * b)


def dup_up_validation(kind, p, signature):
    values = sample_arguments(signature)
    x = values["x"]
    channels = values["channels"]
    h, w, _ = x.shape
    cout = channels.shape[0]
    out = np.empty((2 * h, 2 * w, cout), dtype=x.dtype)
    for y in range(2 * h):
        for xx in range(2 * w):
            phase = (y % 2) * 2 + xx % 2
            for c in range(cout):
                out[y, xx, c] = x[y // 2, xx // 2, channels[c, phase]]
    return _case(values, out)


def pixel_shuffle_validation(kind, p, signature):
    values = sample_arguments(signature)
    x = values["x"]
    h, w, c4 = x.shape
    c = c4 // 4
    out = np.empty((h * 2, w * 2, c), dtype=x.dtype)
    for dy in range(2):
        for dx in range(2):
            out[dy::2, dx::2] = x[:, :, dy * 2 + dx :: 4]
    return _case(values, out)


VALIDATIONS = {
    "conv2d": conv2d_validation,
    "group_norm": group_norm_validation,
    "full_attention": attention_validation,
    "diffusion_rope": diffusion_rope_validation,
    "modulate_indexed": modulate_validation,
    "gated_add_indexed": modulate_validation,
    "timestep_embedding": timestep_validation,
    "gelu_tanh": gelu_tanh_validation,
    "situ": situ_validation,
    "pixel_shuffle": pixel_shuffle_validation,
    "dup_up": dup_up_validation,
}