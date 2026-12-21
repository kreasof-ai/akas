"""Shared row-major graph composition helpers for LoopDVR."""

from math import prod

import numpy as np

from akas.graph import Graph


def _strides(shape):
    return tuple(prod(shape[i + 1 :]) for i in range(len(shape)))


def _broadcast_strides(source, shape):
    source = (1,) * (len(shape) - len(source)) + source
    if any(a != 1 and a != b for a, b in zip(source, shape)):
        raise ValueError(f"cannot broadcast {source} to {shape}")
    return tuple(0 if a == 1 else s for a, s in zip(source, _strides(source)))


class Builder:
    def __init__(
        self,
        checkpoint,
        *,
        decoder_arithmetic="native",
        attention_algorithm="native",
        projection_mode="f32",
    ):
        self.checkpoint = checkpoint
        self.config = checkpoint.config
        self.graph = Graph(contract="reference")
        self.decoder_arithmetic = decoder_arithmetic
        self.attention_algorithm = attention_algorithm
        self.projection_mode = projection_mode

    def allocate(self, shape, name=None, *, dtype="float32", role="scratch"):
        return self.graph.buffer(
            name or f"tmp.{len(self.graph.buffers)}", shape, dtype, role=role
        )

    def weight(self, name, shape):
        return self.checkpoint.parameter(self.graph, name, shape)

    def constant(self, name, array):
        return self.checkpoint.constant(self.graph, name, array)

    def op(
        self, kind, params, shape, *args, dtype="float32", name=None, role="scratch"
    ):
        out = self.allocate(shape, name, dtype=dtype, role=role)
        self.graph(kind, params, *args, out)
        return out

    def reindex(self, x, shape, strides, offset=0):
        return self.op(
            "vision_reindex",
            dict(size=prod(x.shape), shape=shape, strides=strides, offset=offset),
            (prod(shape),),
            x.view((prod(x.shape),)),
        ).view(shape)

    def transpose(self, x, axes):
        strides = _strides(x.shape)
        return self.reindex(
            x, tuple(x.shape[i] for i in axes), tuple(strides[i] for i in axes)
        )

    def slice(self, x, axis, start, end):
        shape = list(x.shape)
        shape[axis] = end - start
        strides = _strides(x.shape)
        return self.reindex(x, tuple(shape), strides, start * strides[axis])

    def broadcast(self, x, shape):
        if x.shape == shape:
            return x
        return self.reindex(x, shape, _broadcast_strides(x.shape, shape))

    def concat(self, x, y, axis=0):
        a, b = prod(x.shape[axis:]), prod(y.shape[axis:])
        r = prod(x.shape[:axis])
        shape = (*x.shape[:axis], x.shape[axis] + y.shape[axis], *x.shape[axis + 1 :])
        return self.op(
            "vision_concat",
            dict(r=r, a=a, b=b),
            (r, a + b),
            x.view((r, a)),
            y.view((r, b)),
        ).view(shape)

    def binary(self, x, y, kind="add"):
        shape = np.broadcast_shapes(x.shape, y.shape)
        n = prod(shape)
        if x.shape != y.shape:
            nx, ny = prod(x.shape), prod(y.shape)
            return self.op(
                "vision_broadcast_binary",
                dict(
                    shape=shape,
                    nx=nx,
                    ny=ny,
                    xs=_broadcast_strides(x.shape, shape),
                    ys=_broadcast_strides(y.shape, shape),
                    operation=kind,
                ),
                (n,),
                x.view((nx,)),
                y.view((ny,)),
            ).view(shape)
        if kind == "add":
            out = self.op("add", dict(r=n, c=1), (n,), x.view((n,)), y.view((n,)))
        else:
            out = self.op(
                "elementwise_binary",
                dict(n=n, operation=kind),
                (n,),
                x.view((n,)),
                y.view((n,)),
            )
        return out.view(shape)

    def unary(self, x, operation, **options):
        n = prod(x.shape)
        return self.op(
            "vision_unary",
            dict(n=n, operation=operation, **options),
            (n,),
            x.view((n,)),
        ).view(x.shape)

    def affine(
        self,
        x,
        w,
        b,
        activation="identity",
        *,
        serial_k=False,
        bias_first=False,
        bias_last=False,
        k_block=0,
    ):
        k, o = x.shape[-1], w.shape[0]
        r = prod(x.shape[:-1])
        assert prod(w.shape) == o * k
        fused_kinds = (
            ("identity", "gelu", "relu", "silu")
            if self.projection_mode != "f32"
            else ("identity", "gelu")
        )
        fused = activation if activation in fused_kinds else "identity"
        parameters = dict(r=r, k=k, o=o, activation=fused)
        if serial_k:
            parameters["serial_k"] = True
        if bias_first:
            parameters["bias_first"] = True
        if bias_last:
            parameters["bias_last"] = True
        if k_block:
            parameters["k_block"] = k_block
        if not serial_k and o <= 8 and k % 4 == 0:
            parameters["mkl_small_n"] = True
        if (
            self.projection_mode == "w16a16"
            and w.role == "weight"
            and r >= 400
            and k % 16 == 0
            and o % 2 == 0
        ):
            w = self.checkpoint.half_weight(self.graph, w.name)
            parameters["weight_dtype"] = "float16"
        result = self.op(
            "linear_bias_activation",
            parameters,
            (r * o,),
            x.view((r * k,)),
            w.view((o * k,)),
            b,
        ).view((*x.shape[:-1], o))
        return (
            self.unary(result, activation) if activation not in fused_kinds else result
        )

    def linear(self, x, prefix, columns, activation="identity"):
        return self.affine(
            x,
            self.weight(prefix + ".weight", (columns, x.shape[-1])),
            self.weight(prefix + ".bias", (columns,)),
            activation,
        )

    def norm(self, x, prefix, eps=1e-5):
        c = x.shape[-1]
        r = prod(x.shape[:-1])
        return self.op(
            "affine_layer_norm",
            dict(r=r, c=c, eps=eps),
            (r, c),
            x.view((r, c)),
            self.weight(prefix + ".weight", (c,)),
            self.weight(prefix + ".bias", (c,)),
        ).view(x.shape)

    def batch_norm(self, x, prefix, width):
        alpha, beta = self.checkpoint.batch_norm(self.graph, prefix, width)
        return self.binary(self.binary(x, alpha, "multiply"), beta, "add")

    def _onednn_conv(self, h, w, c, o, kernel, stride):
        if kernel == 3 and (c, o, h, w, stride) in {
            (32, 32, 20, 20, 1),
            (32, 24, 20, 20, 1),
        }:
            return False
        return True

    def conv(
        self,
        x,
        prefix,
        columns,
        *,
        kernel=1,
        stride=1,
        normalized=False,
        activation="identity",
        depthwise=False,
        reparameterize=False,
    ):
        h, w, c = x.shape
        shape = (columns, 1 if depthwise else c, kernel, kernel)
        if reparameterize:
            first = self.conv(
                x,
                prefix + ".conv1",
                columns,
                kernel=3,
                stride=stride,
                normalized=True,
            )
            second = self.conv(
                x,
                prefix + ".conv2",
                columns,
                kernel=1,
                stride=stride,
                normalized=True,
            )
            result = self.binary(first, second)
            return (
                self.unary(result, activation) if activation != "identity" else result
            )
        weights, bias = self.checkpoint.convolution(
            self.graph,
            prefix,
            shape,
            normalized=normalized,
            depthwise=depthwise,
            fused=not normalized,
            k_order="onednn"
            if self._onednn_conv(h, w, c, columns, kernel, stride)
            else "thnn",
        )
        oh, ow = (h - 1) // stride + 1, (w - 1) // stride + 1
        if depthwise:
            out = self.op(
                "vision_depthwise",
                dict(h=h, w=w, c=c, stride=stride),
                (oh, ow, c),
                x,
                weights,
                bias,
            )
            if normalized:
                out = self.batch_norm(out, prefix, c)
            return self.unary(out, activation) if activation != "identity" else out
        if kernel == 1 and stride == 1:
            patches = x.view((h * w, c))
        else:
            patches = self.op(
                "image_patches",
                dict(
                    width=h,
                    height=w,
                    channels=c,
                    kernel=kernel,
                    stride=stride,
                    padding=kernel // 2,
                    order="onednn"
                    if self._onednn_conv(h, w, c, columns, kernel, stride)
                    else "thnn",
                ),
                (oh * ow, c * kernel * kernel),
                x,
            )
        result = self.affine(
            patches,
            weights,
            bias,
            "identity" if normalized else activation,
            serial_k=True,
            bias_first=self._onednn_conv(h, w, c, columns, kernel, stride),
            k_block=128
            if kernel == 1
            else (0 if self._onednn_conv(h, w, c, columns, kernel, stride) else 144),
        ).view((oh, ow, columns))
        if normalized:
            result = self.batch_norm(result, prefix, columns)
            return (
                self.unary(result, activation) if activation != "identity" else result
            )
        return result

    def resize(self, x, side, nearest=False):
        h, w, c = x.shape
        if h == w == side:
            return x
        return self.op(
            "vision_resize",
            dict(h=h, w=w, c=c, oh=side, ow=side, nearest=nearest),
            (side, side, c),
            x,
        )

    def attention(self, q, k, v, heads, chunk):
        width = q.shape[-1]
        rows = prod(q.shape[:-1])
        if self.attention_algorithm == "flash_exact" and width // heads == 64:
            return self.op(
                "full_attention_reference_flash",
                dict(r=rows, h=heads, d=64, chunk=chunk),
                (rows, width),
                q.view((rows, width)),
                k.view((rows, width)),
                v.view((rows, width)),
            ).view(q.shape)
        if self.attention_algorithm == "flash" and chunk > 512:
            params = dict(r=rows, h=heads, d=width // heads, chunk=chunk, splits=4)
            data = (rows, width)
            partial = self.allocate((4, rows, width))
            stats = self.allocate((4, rows, heads, 2))
            self.graph(
                "full_attention_flash_partial",
                params,
                q.view(data),
                k.view(data),
                v.view(data),
                partial,
                stats,
            )
            return self.op(
                "full_attention_flash_merge", params, data, partial, stats
            ).view(q.shape)
        if self.attention_algorithm == "matrix" and chunk > 512:
            parameters = dict(r=rows, h=heads, d=width // heads, chunk=chunk)
            data = (rows, width)
            matrix = (rows // chunk * heads, chunk, chunk)
            scores = self.op(
                "full_attention_matrix",
                {**parameters, "product": "qk"},
                matrix,
                q.view(data),
                k.view(data),
            )
            probabilities = self.op(
                "full_attention_softmax", parameters, matrix, scores
            )
            return self.op(
                "full_attention_matrix",
                {**parameters, "product": "pv"},
                data,
                probabilities,
                v.view(data),
            ).view(q.shape)
        if self.attention_algorithm == "matrix_exact" and chunk > 512:
            parameters = dict(r=rows, h=heads, d=width // heads, chunk=chunk)
            data = (rows, width)
            matrix = (rows // chunk * heads, chunk, chunk)
            scores = self.op(
                "full_attention_matrix",
                {**parameters, "product": "qk"},
                matrix,
                q.view(data),
                k.view(data),
            )
            probabilities = self.allocate(matrix)
            stats = self.allocate(
                (rows // chunk * heads, chunk, (chunk + 511) // 512, 2)
            )
            self.graph(
                "full_attention_softmax_stats",
                parameters,
                scores,
                probabilities,
                stats,
            )
            return self.op(
                "full_attention_matrix_pv_stats",
                {**parameters, "product": "pv"},
                data,
                probabilities,
                stats,
                v.view(data),
            ).view(q.shape)
        return self.op(
            "full_attention",
            dict(r=rows, h=heads, d=width // heads, chunk=chunk),
            (rows, width),
            q.view((rows, width)),
            k.view((rows, width)),
            v.view((rows, width)),
        ).view(q.shape)

    def mha(self, q, v, prefix, heads, chunk, *, bias_last=False):
        width = q.shape[-1]
        w, b = self.checkpoint.mha(self.graph, prefix, width, "q")
        query = self.affine(q, w, b, bias_last=bias_last)
        w, b = self.checkpoint.mha(self.graph, prefix, width, "k")
        key = self.affine(q, w, b, bias_last=bias_last)
        w, b = self.checkpoint.mha(self.graph, prefix, width, "v")
        value = self.affine(v, w, b, bias_last=bias_last)
        return self.linear(
            self.attention(query, key, value, heads, chunk), prefix + ".out_proj", width
        )

    def adapter(self, x, prefix, hidden):
        update = self.norm(x, prefix + ".norm1", 1e-6)
        update = self.linear(update, prefix + ".mlp.fc1", hidden, "gelu")
        update = self.linear(update, prefix + ".mlp.fc2", x.shape[-1])
        return self.scaled_residual(
            x,
            update,
            self.weight(prefix + ".coefficient2.bias", (1,)),
            self.weight(prefix + ".coefficient1.bias", (1,)),
        )

    def scaled_residual(self, x, y, second, first=None):
        if first is None:
            first = self.constant("derived.one", np.ones(1, dtype="float32"))
        n = prod(x.shape)
        return self.op(
            "vision_scaled_residual",
            dict(n=n, a=first.shape[0], b=second.shape[0]),
            (n,),
            x.view((n,)),
            y.view((n,)),
            first,
            second,
        ).view(x.shape)

    def split_qkv(self, x, heads):
        r, width = x.shape
        c = width // 3
        q, k = (self.allocate((r * c,)) for _ in range(2))
        v = self.allocate((r, c))
        self.graph(
            "qkv_split",
            dict(r=r, h=heads, kh=heads, d=c // heads),
            x.view((r * width,)),
            q,
            k,
            v,
        )
        return q.view((r, c)), k.view((r, c)), v

    def split_rotary(self, x, heads, rope):
        r, width = x.shape
        c, d = width // 3, width // (3 * heads)
        parameters = dict(r=r, h=heads, d=d)
        if self.projection_mode == "f32-fused":
            outputs = tuple(self.allocate((r, c)) for _ in range(3))
            self.graph("vision_qkv_rotary", parameters, x, *rope, *outputs)
            return outputs
        q, k, v = self.split_qkv(x, heads)
        q, k = [
            self.op(
                "vision_rotary", parameters, (r, heads, d), t.view((r, heads, d)), *rope
            ).view((r, c))
            for t in (q, k)
        ]
        return q, k, v

    def mlp(self, x, prefix, hidden, columns, layers, activation):
        for i in range(layers):
            x = self.linear(
                x,
                f"{prefix}.layers.{i}",
                columns if i == layers - 1 else hidden,
                "identity" if i == layers - 1 else activation,
            )
        return x

    def reduce(self, x, mean=False):
        r, c = prod(x.shape[:-1]), x.shape[-1]
        return self.op(
            "vision_reduce", dict(r=r, c=c, mean=mean), (r,), x.view((r, c))
        ).view(x.shape[:-1])

    def gather(self, x, indices):
        r, c = x.shape
        k = indices.shape[0]
        return self.op("vision_gather", dict(r=r, c=c, k=k), (k, c), x, indices)

    def topk(self, x, k):
        n = x.shape[0]
        out = self.allocate((k,), dtype="int32")
        ids = self.allocate((n,), dtype="int32")
        work = self.allocate((32,), dtype="int32")
        stack = self.allocate((384,), dtype="int32")
        self.graph(
            "vision_topk_reference",
            dict(n=n, k=k),
            x,
            out,
            ids,
            work,
            stack,
        )
        return out

    def output(self, x, name):
        n = prod(x.shape)
        out = self.allocate(x.shape, name, role="output")
        self.graph(
            "copy_buffer", dict(n=n, dtype="float32"), x.view((n,)), out.view((n,))
        )
        return out
