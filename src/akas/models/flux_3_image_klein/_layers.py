"""Graph-building helpers for diffusion transformers and autoencoders."""

from __future__ import annotations

from math import prod


class Builder:
    def __init__(self, graph, weights, *, derived=None):
        self.graph = graph
        self.weights = weights
        self.derived = derived

    def constant(self, name, value, *, dtype=None):
        if self.derived is None:
            raise ValueError("derived constants require an ArrayWeights source")
        if dtype is None:
            dtype = "int32" if getattr(value, "dtype", None) == "int32" else "float32"
        self.derived._constants[name] = value
        return self.derived.constant(self.graph, name, dtype=dtype)

    def weight(self, name):
        return self.weights.constant(self.graph, name)

    def buffer(self, name, shape, dtype="float32", *, role="scratch"):
        return self.graph.buffer(name, shape, dtype, role=role)

    def linear(self, x, name, *, bias=None, activation=None, out=None):
        from akas.ops.linear.definition import project

        rows, depth = prod(x.shape[:-1]), x.shape[-1]
        flat = x if len(x.shape) == 2 else x.view((rows, depth))
        weight = self.weights.linear(self.graph, name)
        result = project(
            self.graph,
            flat,
            weight,
            width=depth,
            name=out or (name + ".out"),
        )
        columns = result.shape[-1]
        if bias is not None:
            b = self.weights.constant(self.graph, bias)
            biased = self.graph.buffer(
                (out or (name + ".out")) + ".bias", (rows, columns), "float32"
            )
            self.graph("column_bias", dict(r=rows, c=columns), result, b, biased)
            result = biased
        if activation == "silu":
            activated = self.graph.buffer(
                (out or (name + ".out")) + ".act", (rows, columns), "float32"
            )
            self.graph("silu", dict(r=rows, c=columns), result, activated)
            result = activated
        elif activation in ("gelu", "gelu_tanh"):
            activated = self.graph.buffer(
                (out or (name + ".out")) + ".act", (rows, columns), "float32"
            )
            kind = "gelu_tanh" if activation == "gelu_tanh" else "gelu"
            self.graph(kind, dict(r=rows, c=columns), result, activated)
            result = activated
        elif activation is not None:
            raise ValueError(f"unknown activation {activation}")
        return result if len(x.shape) == 2 else result.view((*x.shape[:-1], columns))

    def rms(self, x, weight, *, eps, name):
        rows, width = x.shape
        flat = x.view((rows * width,))
        w = self.weight(weight) if isinstance(weight, str) else weight
        out = self.graph.buffer(name, (rows * width,), "float32")
        params = dict(r=rows, c=width, eps=eps)
        if getattr(w, "dtype", None) is not None:
            params["weight_dtype"] = w.dtype
        self.graph(
            "rms",
            params,
            flat,
            w,
            out,
        )
        return out.view((rows, width))

    def layer_norm(self, x, *, eps, name, scale=None, bias=None):
        rows, width = x.shape
        w = (
            self.weight(scale)
            if isinstance(scale, str)
            else scale
            if scale is not None
            else self.constant(
                f"derived.ones.{width}", __import__("numpy").ones(width, "float32")
            )
        )
        b = (
            self.weight(bias)
            if isinstance(bias, str)
            else bias
            if bias is not None
            else self.constant(
                f"derived.zeros.{width}", __import__("numpy").zeros(width, "float32")
            )
        )
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph(
            "affine_layer_norm",
            dict(r=rows, c=width, eps=eps),
            x,
            w,
            b,
            out,
        )
        return out

    def group_norm(self, x, *, groups, eps, name, scale, bias):
        h, w, c = x.shape
        out = self.graph.buffer(name, (h, w, c), "float32")
        self.graph(
            "group_norm",
            dict(h=h, w=w, c=c, groups=groups, eps=eps),
            x,
            self.weight(scale),
            self.weight(bias),
            out,
        )
        return out

    def conv(
        self,
        x,
        name,
        *,
        bias=None,
        stride=1,
        padding=1,
        activation=None,
        scale=1.0,
    ):
        h, w, c = x.shape
        info = self.weights.info(name)
        oc = info.shape[0]
        weight = self.weight(name)
        b = (
            self.weight(bias)
            if bias
            else self.constant(
                f"derived.zeros.{oc}", __import__("numpy").zeros(oc, "float32")
            )
        )
        kh, kw = info.shape[2:]
        oh = (h + 2 * padding - kh) // stride + 1
        ow = (w + 2 * padding - kw) // stride + 1
        out = self.graph.buffer(
            name.replace(".weight", "") + ".conv", (oh, ow, oc), "float32"
        )
        self.graph(
            "conv2d",
            dict(
                h=h,
                w=w,
                c=c,
                oc=oc,
                kh=kh,
                kw=kw,
                stride=stride,
                padding=padding,
                activation=activation or "identity",
                scale=scale,
            ),
            x,
            weight,
            b,
            out,
        )
        return out

    def swiglu(self, gate, up, *, name):
        rows, width = gate.shape
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph(
            "swiglu",
            dict(r=rows, c=width),
            gate.view((rows * width,)),
            up.view((rows * width,)),
            out.view((rows * width,)),
        )
        return out

    def swiglu_packed(self, packed, *, name):
        rows, double = packed.shape
        width = double // 2
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph(
            "swiglu",
            dict(r=rows, c=width, packed=True, flat=False),
            packed,
            out,
        )
        return out

    def situ(self, hidden, gate, *, name):
        rows, width = hidden.shape
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph("situ", dict(r=rows, c=width), hidden, gate, out)
        return out

    def pixel_shuffle(self, x, *, name):
        h, w, c4 = x.shape
        out = self.graph.buffer(name, (h * 2, w * 2, c4 // 4), "float32")
        self.graph(
            "pixel_shuffle",
            dict(h=h, w=w, c=c4 // 4),
            x,
            out,
        )
        return out

    def upsample(self, x, *, name):
        h, w, c = x.shape
        out = self.graph.buffer(name, (h * 2, w * 2, c), "float32")
        self.graph(
            "vision_resize",
            dict(h=h, w=w, c=c, oh=h * 2, ow=w * 2, nearest=True),
            x,
            out,
        )
        return out

    def dup_up(self, x, channels, *, name):
        h, w, c = x.shape
        cout = channels.shape[0]
        out = self.graph.buffer(name, (2 * h, 2 * w, cout), "float32")
        self.graph(
            "dup_up",
            dict(h=h, w=w, cin=c, cout=cout),
            x,
            channels,
            out,
        )
        return out

    def silu(self, x, *, name):
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph("silu", dict(r=x.shape[0], c=x.shape[1]), x, out)
        return out

    def sigmoid_mul(self, x, gate, *, name):
        n = prod(x.shape)
        sigmoid = self.graph.buffer(name + ".sigmoid", x.shape, "float32")
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph(
            "vision_unary",
            dict(n=n, operation="sigmoid"),
            gate.view((n,)),
            sigmoid.view((n,)),
        )
        self.graph(
            "elementwise_binary",
            dict(n=n, operation="multiply"),
            x.view((n,)),
            sigmoid.view((n,)),
            out.view((n,)),
        )
        return out

    def attention(
        self,
        q,
        k,
        v,
        *,
        heads,
        kv_heads,
        name,
        causal=False,
        scale=None,
        key_rows=None,
    ):
        rows = q.shape[0]
        d = q.shape[-1] // heads
        out = self.graph.buffer(name, (rows, heads * d), "float32")
        params = dict(r=rows, h=heads, kh=kv_heads, d=d, causal=causal)
        if key_rows is not None and key_rows != rows:
            params["kr"] = key_rows
        if scale is not None:
            params["scale"] = scale
        self.graph("diffusion_attention", params, q, k, v, out)
        return out

    def rope(self, x, cos, sin, *, interleaved, name):
        r, h, d = x.shape
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph(
            "diffusion_rope",
            dict(
                r=r,
                h=h,
                d=d,
                interleaved=interleaved,
                rotary=cos.shape[-1] * 2,
            ),
            x,
            cos,
            sin,
            out,
        )
        return out

    def modulate(self, x, scale, shift, index, *, name):
        r, c = x.shape
        rows = scale.shape[0]
        out = self.graph.buffer(name, (r, c), "float32")
        self.graph(
            "modulate_indexed",
            dict(r=r, c=c, rows=rows),
            x,
            scale,
            shift,
            index,
            out,
        )
        return out

    def gated_add(self, x, update, gate, index, *, name, tanh_gate=False):
        r, c = x.shape
        rows = gate.shape[0]
        out = self.graph.buffer(name, (r, c), "float32")
        self.graph(
            "gated_add_indexed",
            dict(r=r, c=c, rows=rows, tanh_gate=tanh_gate),
            x,
            update,
            gate,
            index,
            out,
        )
        return out

    def add(self, x, y, *, name):
        n = prod(x.shape)
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph("add", dict(r=n, c=1), x.view((n,)), y.view((n,)), out.view((n,)))
        return out

    def slice(self, x, start, length, *, name=None):
        rows, width = x.shape
        out = self.graph.buffer(name or f"{x.name}.slice", (length, width), "float32")
        self.graph(
            "vision_reindex",
            dict(
                size=rows * width,
                shape=(length, width),
                strides=(width, 1),
                offset=start * width,
            ),
            x.view((rows * width,)),
            out.view((length * width,)),
        )
        return out

    def reindex(self, x, shape, strides, offset=0, *, name=None):
        size = prod(x.shape)
        out = self.graph.buffer(name or f"{x.name}.reindex", (prod(shape),), "float32")
        self.graph(
            "vision_reindex",
            dict(size=size, shape=shape, strides=strides, offset=offset),
            x.view((size,)),
            out,
        )
        return out.view(shape)

    def split_columns(self, x, start, width, *, name=None):
        rows, columns = x.shape
        return self.reindex(
            x,
            (rows, width),
            (columns, 1),
            start,
            name=name or f"{x.name}.cols{start}",
        )

    def concat(self, left, right, *, name):
        rows_l, width = left.shape
        rows_r = right.shape[0]
        out = self.graph.buffer(name, (rows_l + rows_r, width), "float32")
        self.graph(
            "concatenate",
            dict(r=1, left=rows_l * width, right=rows_r * width),
            left.view((rows_l * width,)),
            right.view((rows_r * width,)),
            out.view(((rows_l + rows_r) * width,)),
        )
        return out

    def flatten_tokens(self, x, *, name):
        h, w, c = x.shape
        return x.view((h * w, c))

    def reshape_tokens(self, x, h, w, *, name):
        return x.view((h, w, x.shape[-1]))


def api():
    from types import SimpleNamespace

    return SimpleNamespace(Builder=Builder)
