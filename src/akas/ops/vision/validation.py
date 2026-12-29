"""Independent NumPy references for dense vision primitives."""

import numpy as np

from akas.validation import ValidationCase, sample_arguments


def _bilinear(x, coords, *, border=False):
    h, w, _ = x.shape
    xy = coords * np.array([w, h]) - 0.5
    if border:
        xy = np.clip(xy, 0, [w - 1, h - 1])
    base = np.floor(xy).astype("int64")
    frac = xy - base
    out = np.zeros((*coords.shape[:-1], x.shape[-1]), dtype="float64")
    for dy in (0, 1):
        for dx in (0, 1):
            xx, yy = base[..., 0] + dx, base[..., 1] + dy
            valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            factor = (frac[..., 0] if dx else 1 - frac[..., 0]) * (
                frac[..., 1] if dy else 1 - frac[..., 1]
            )
            out += (
                x[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
                * (factor * valid)[..., None]
            )
    return out


def _unary(x, p):
    kind = p["operation"]
    if kind == "sigmoid":
        return 1 / (1 + np.exp(-x))
    if kind == "silu":
        return x / (1 + np.exp(-x))
    if kind == "relu":
        return np.maximum(x, 0)
    if kind == "clamp":
        return np.clip(x, p.get("lo", -65504), p.get("hi", 65504))
    if kind == "logit":
        z = np.clip(x, 0, 1)
        eps = p.get("eps", 1e-5)
        return np.log(np.maximum(z, eps) / np.maximum(1 - z, eps))
    return x * p.get("scale", 1) + p.get("offset", 0)


def _spatial(kind, p, v):
    x = v["x"]
    if kind == "resize":
        y, z = np.meshgrid(np.arange(p["oh"]), np.arange(p["ow"]), indexing="ij")
        if p["nearest"]:
            return x[y * p["h"] // p["oh"], z * p["w"] // p["ow"]]
        return _bilinear(
            x,
            np.stack(((z + 0.5) / p["ow"], (y + 0.5) / p["oh"]), axis=-1),
            border=True,
        )
    if kind == "sample":
        return _bilinear(x, v["coords"])
    stride = p["stride"]
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))[
        ::stride, ::stride
    ]
    return np.einsum("hwcij,cij->hwc", windows, v["weight"]) + v["bias"]


def _deform(p, v):
    refs = v["reference"]
    refs[:, :2] = np.clip(refs[:, :2] + 0.5, 0, 1)
    if p["refs"] == 4:
        refs[:, 2:] = np.abs(refs[:, 2:])
    scores = v["logits"].astype("float64")
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    result = np.zeros_like(v["out"], dtype="float64")
    site, point = 0, 0
    for side, count in zip(p["sizes"], p["points"]):
        block = v["memory"][site : site + side * side].reshape(
            side, side, p["h"], p["d"]
        )
        for head in range(p["h"]):
            delta = v["offsets"][:, head, point : point + count]
            if p["refs"] == 4:
                scale = (
                    v["point_scale"][point : point + count]
                    if "point_scale" in v
                    else np.full(count, 1 / count)
                )
                delta = delta * refs[:, None, 2:] * scale[None, :, None] / 2
            else:
                delta = delta / side
            samples = _bilinear(block[:, :, head], refs[:, None, :2] + delta)
            result[:, head] += np.sum(
                samples * weights[:, head, point : point + count, None], axis=1
            )
        site += side * side
        point += count
    return result


def _reference(kind, p, v):
    x = v.get("x")
    if kind == "broadcast_binary":
        indices = np.indices(p["shape"], sparse=True)
        a = x[sum(i * s for i, s in zip(indices, p["xs"]))]
        b = v["y"][sum(i * s for i, s in zip(indices, p["ys"]))]
        operation = {"add": np.add, "multiply": np.multiply, "subtract": np.subtract}[
            p["operation"]
        ]
        return np.broadcast_to(operation(a, b), p["shape"]).reshape(-1)
    if kind == "scaled_residual":
        return x * np.resize(v["first"], x.shape) + v["y"] * np.resize(
            v["second"], x.shape
        )
    if kind == "reindex":
        indices = np.indices(p["shape"], sparse=True)
        return x[
            p["offset"] + sum(i * s for i, s in zip(indices, p["strides"]))
        ].reshape(-1)
    if kind == "concat":
        return np.concatenate((x, v["y"]), axis=1)
    if kind == "bias_gelu_bf16":
        value = x + v["bias"]
        if p.get("approximate", "tanh") == "tanh":
            result = (
                0.5
                * value
                * (1 + np.tanh(0.7978845608028654 * (value + 0.044715 * value**3)))
            )
        else:
            from math import erf

            result = 0.5 * value * (1 + np.vectorize(erf)(value * 0.7071067811865476))
        from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

        return decode_bfloat16(encode_bfloat16(result.astype("float32")))
    if kind == "bias_add":
        return x + v["bias"] + v["residual"]
    if kind == "attention":
        patches, rows, heads, d = (p[k] for k in ("r", "rows", "heads", "d"))
        qb = v["q"].reshape(rows, patches, heads, d).astype("float64")
        kb = v["k"].reshape(rows, patches, heads, d).astype("float64")
        vb = v["v"].reshape(rows, patches, heads, d).astype("float64")
        result = np.empty_like(qb)
        for batch in range(rows):
            for head in range(heads):
                scores = qb[batch, :, head] @ kb[batch, :, head].T * d**-0.5
                probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                result[batch, :, head] = probabilities @ vb[batch, :, head]
        from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

        result = decode_bfloat16(encode_bfloat16(result.astype("float32")))
        return result.reshape(-1)
    if kind == "unary":
        return _unary(x, p)
    if kind in ("resize", "depthwise", "sample"):
        return _spatial(kind, p, v)
    if kind == "rotary":
        a, b = np.split(x, 2, axis=-1)
        return (
            x * v["cos"][:, None] + np.concatenate((-b, a), axis=-1) * v["sin"][:, None]
        )
    if kind == "reduce":
        return (np.mean if p["mean"] else np.max)(x, axis=1)
    if kind == "gather":
        v["indices"][:] = np.arange(p["k"]) % p["r"]
        return x[v["indices"]]
    if kind == "topk":
        return np.argsort(-x, kind="stable")[: p["k"]]
    if kind == "topk_reference":
        import torch

        return torch.from_numpy(x).topk(p["k"]).indices.numpy()
    if kind in ("topstats", "expectation"):
        y = x.astype("float64")
        if kind == "expectation" or p["softmax"]:
            y = np.exp(y - y.max(axis=1, keepdims=True))
            y /= y.sum(axis=1, keepdims=True)
        if kind == "expectation":
            return y @ v["bins"]
        top = np.sort(y, axis=1)[:, -4:][:, ::-1]
        return np.concatenate((top, top.mean(axis=1, keepdims=True)), axis=1)
    if kind in ("deformable", "deformable_scaled"):
        if "point_scale" in v:
            v["point_scale"][:] = np.concatenate(
                [
                    np.full(count, (1 / count) * 0.99985, dtype="float32")
                    for count in p["points"]
                ]
            )
        return _deform(p, v)
    if kind == "pose_position":
        v["frequencies"][:] = 10000 ** (
            2 * (np.arange(p["d"] // 2) // 2) / (p["d"] // 2)
        )
        angles = x[:, ::-1, None] * (2 * np.pi) / v["frequencies"]
        angles[..., ::2] = np.sin(angles[..., ::2])
        angles[..., 1::2] = np.cos(angles[..., 1::2])
        return angles.reshape(p["r"], p["d"])
    if kind == "refine_boxes":
        half = x[:, 2:] / p["scale"]
        a = x[:, :2] - (0.5 * p["scale"] + v["delta"][:, :2]) * half
        b = x[:, :2] + (0.5 * p["scale"] + v["delta"][:, 2:]) * half
        return np.concatenate(((a + b) / 2, b - a), axis=1)
    raise ValueError(f"unknown vision operation {kind}")


def validation(kind, p, signature):
    if kind == "vision_rgb_patches":
        from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

        rows, side = p["rows"], p["side"]
        grid = side // 32
        rgb = np.random.default_rng(17).integers(
            0, 256, (rows, side, side, 3), dtype=np.uint8
        )
        pixels = rgb.astype(np.float32) / 127.5 - 1
        tiles = pixels.reshape(rows, grid, 2, 16, grid, 2, 16, 3)
        patches = tiles.transpose(0, 1, 4, 2, 5, 7, 3, 6)
        packed = np.repeat(patches[..., None, :, :], 2, axis=-3).reshape(-1, 1536)
        result = decode_bfloat16(encode_bfloat16(packed))
        return ValidationCase(
            {"rgb": rgb, "out": np.zeros_like(result)},
            {"rgb": rgb, "out": result},
            rtol=0,
            atol=0,
        )
    values = sample_arguments(signature)
    if kind == "vision_linear_residual":
        result = np.empty_like(values["out"])
        for begin in range(0, p["r"], 512):
            rows = slice(begin, begin + 512)
            x = values["x"][rows] @ values["w"].T
            result[rows] = x + values["bias"] + values["residual"][rows]
        return ValidationCase(values, {**values, "out": result}, rtol=2e-3, atol=2e-3)
    if kind in ("vision_qkv_rotary", "vision_qkv_rotary_bias"):
        r = p["r"]
        h = p.get("h", p.get("heads"))
        d = p["d"]
        q, k, v = np.split(values["x"], 3, axis=-1)
        if kind == "vision_qkv_rotary_bias":
            bias = values["bias"]
            q, k, v = (
                q + bias[: h * d],
                k + bias[h * d : 2 * h * d],
                v + bias[2 * h * d :],
            )

        cosine = values["cosine" if "cosine" in values else "cos"]
        sine = values["sine" if "sine" in values else "sin"]
        if cosine.shape[-1] * 2 == d:
            cosine = np.concatenate((cosine, cosine), axis=-1)
            sine = np.concatenate((sine, sine), axis=-1)

        def rotate(x):
            x = x.reshape(r, h, d)
            a, b = np.split(x, 2, axis=-1)
            return (
                x * cosine[:, None] + np.concatenate((-b, a), axis=-1) * sine[:, None]
            ).reshape(r, h * d)

        if kind == "vision_qkv_rotary_bias":
            from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

            def rounded(value):
                return decode_bfloat16(encode_bfloat16(value.astype("float32")))

            return ValidationCase(
                values,
                {
                    **values,
                    "q": rounded(rotate(q).reshape(-1)),
                    "k": rounded(rotate(k).reshape(-1)),
                    "v": rounded(v.reshape(-1)),
                },
                2e-3,
                2e-3,
            )
        return ValidationCase(
            values, {**values, "q": rotate(q), "k": rotate(k), "v": v}, 2e-4, 2e-5
        )
    result = _reference(
        kind.removeprefix("vision_").removesuffix("_reference"), p, values
    )
    expected = {key: value.copy() for key, value in values.items()}
    expected["out"][:] = result
    if kind in ("vision_bias_gelu_bf16", "vision_attention"):
        return ValidationCase(values, expected, rtol=2e-3, atol=2e-3)
    if kind == "vision_topk_reference":
        # ids/work/stack are implementation scratch for the CPU-compatible
        # selection. The semantic result is checked exactly through out and the
        # selected prefix of ids; scratch storage only has an ABI contract.
        k = p["k"]

        def selected_ids(actual, target):
            np.testing.assert_array_equal(actual[:k], result)

        def scratch(actual, target):
            assert actual.shape == target.shape
            assert actual.dtype == target.dtype

        return ValidationCase(
            values,
            expected,
            rtol=0,
            atol=0,
            comparators={"ids": selected_ids, "work": scratch, "stack": scratch},
        )
    return ValidationCase(values, expected, rtol=2e-4, atol=2e-5)
