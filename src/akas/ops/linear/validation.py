"""Independent numerical and state qualification for linear."""


def projection_validation(kind, p, signature):
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.weights.ggml.kernel import repack_host
    from akas.quantization.weights.ggml.validation import sample_weight
    from akas.quantization.host import restore_order

    values = sample_arguments(signature)
    depth = p["k"]
    weights = []
    for index, part in enumerate(p["weight_parts"]):
        name = "w" if index == 0 else f"weight{index}"
        options = part["options"]
        encoding = options["encoding"]
        decoded = sample_weight(values[name], encoding, seed=31 + index).reshape(
            part["rows"], depth
        )
        if options.get("layout") == "planar":
            raw = values[name].view("uint8").reshape(-1)
            raw[:] = repack_host(raw, encoding=encoding)
        decoded = restore_order(decoded, 0, part.get("row_order"))
        decoded = restore_order(decoded, 1, part.get("column_order"))
        weights.append(decoded)
    x = values["x"]
    expected = {
        name: value.copy() if name == "out" else value for name, value in values.items()
    }
    webgpu_gemv = p["r"] == 1 and any(row["dtype"] == "uint32" for row in signature)
    x_f = x.astype("float16").astype("float64")
    col = 0
    for weight in weights:
        rows = weight.shape[0]
        for start in range(0, rows, 4096):
            stop = min(rows, start + 4096)
            w_slice = weight[start:stop]
            w_part = (
                w_slice.astype("float64")
                if webgpu_gemv
                else w_slice.astype("float16").astype("float64")
            )
            expected["out"][:, col + start : col + stop] = x_f @ w_part.T
        col += rows
    return ValidationCase(values, expected, rtol=0.002, atol=0.002)


def staged_projection_validation(kind, p, signature):
    from math import erf, sqrt
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    r, k, o = (p[name] for name in ("r", "k", "o"))
    x = values["x"].reshape(r, k)
    w = values["w"].reshape(o, k).astype("float64")
    out = np.empty((r, o), dtype="float32")
    activation = p.get("activation", "identity")
    bias = values.get("bias", 0)
    half = values["w"].dtype == np.float16
    inv_sqrt2 = 1 / sqrt(2)
    for start in range(0, r, 512):
        stop = min(start + 512, r)
        lhs = x[start:stop]
        if half:
            lhs = lhs.astype("float16")
        result = lhs.astype("float64") @ w.T + bias
        if activation == "gelu":
            factors = np.fromiter(
                (erf(v * inv_sqrt2) for v in result.flat),
                dtype="float64",
                count=result.size,
            ).reshape(result.shape)
            result *= 0.5 * (1 + factors)
        elif activation == "softplus":
            result = np.logaddexp(0, result)
        elif activation == "relu":
            result = np.maximum(result, 0)
        elif activation == "silu":
            result /= 1 + np.exp(-result)
        out[start:stop] = result
    return ValidationCase(values, {**values, "out": out.reshape(-1)}, 2e-4, 2e-5)


def pipeline_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments
    from akas.ops.linear.validation import validation as reference
    from akas.quantization.host import decode_storage

    if kind == "projection_merge":
        values = sample_arguments(signature)
        expected = {name: value.copy() for name, value in values.items()}
        output = np.zeros_like(values["out"])
        for part in range(p["partitions"]):
            output += values["partial"][:, part]
        expected["out"] = output
        return ValidationCase(values, expected, rtol=0, atol=0)
    adapted = [
        dict(spec, shape=[p["r"], p["o"]]) if spec["name"] == "out" else spec
        for spec in signature
    ]
    baseline = reference("fp8_linear", p, adapted)
    values = baseline.arguments
    if p["partitions"] == 1:
        return baseline
    x = decode_storage(values["x"]).astype("float64")
    x *= np.repeat(values["activation_scales"], 128, axis=1)
    weight = decode_storage(values["w"]).astype("float64")
    weight *= np.repeat(np.repeat(values["scales"], 128, axis=0), 128, axis=1)[
        : p["o"], : p["k"]
    ]
    shape = (p["r"], p["partitions"], p["o"])
    values["out"] = np.zeros(shape, dtype="float32")
    expected = {name: value.copy() for name, value in values.items()}
    span = p["k"] // p["partitions"]
    for part in range(p["partitions"]):
        segment = slice(part * span, (part + 1) * span)
        expected["out"][:, part] = x[:, segment] @ weight[:, segment].T
    return ValidationCase(values, expected)


def fp8_swiglu_validation(kind, p, signature):
    """Decode both matrices independently before applying BF16 SwiGLU."""
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.quantization.host import decode_storage, encode_storage
    from akas.validation import ValidationCase, sample_arguments

    def rounded(x):
        return decode_bfloat16(encode_bfloat16(x))

    values = sample_arguments(signature)
    rng = np.random.default_rng(31)
    for name in ("x", "gate", "up"):
        values[name][:] = encode_storage(rng.normal(size=values[name].shape))
    for name in ("activation_scales", "gate_scales", "up_scales"):
        values[name][:] = np.exp2(rng.integers(-5, -2, size=values[name].shape))
    x = decode_storage(values["x"]) * values["activation_scales"].repeat(128, axis=1)

    def project(name):
        weight = decode_storage(values[name]).astype("float64")
        weight *= values[name + "_scales"].repeat(128, axis=0).repeat(128, axis=1)
        return rounded(x.astype("float64") @ weight.T)

    gate, up = project("gate"), project("up")
    out = rounded(gate / (1 + np.exp(-gate.astype("float64"))) * up)
    return ValidationCase(values, {**values, "out": out})


def validation(kind, p, signature):
    if p.get("signed_q8_input"):
        return q8_signed_projection_validation(kind, p, signature)
    if p.get("q16") or kind in ("linear_q16", "ffn_q16"):
        return q16_projection_validation(kind, p, signature)
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    expected = {
        name: value.copy() if name == "out" else value for name, value in values.items()
    }
    r, k, o = (p["r"], p["k"], p["o"])
    exact_rows = (
        p.get("exact_rows", False)
        and p.get("type") == 2
        and 2 <= r <= 16
        and p["k"] % 256 == 0
        and p.get("weight_layout", "raw") == "raw"
    )
    if (
        p.get("ggml", False) or p.get("type", 0) not in (0, 1)
    ) and "scales" not in values:
        from akas.quantization.weights.ggml.validation import sample_weight, decode_rows

        x = values["x"].reshape(r, k)
        sample_weight(values["w"], p["type"], decode=False)
        if r > 1 and not exact_rows:
            x = x.astype("float16").astype("float32")
        if kind == "ffn":
            sample_weight(values["w2"], p["type"], seed=32, decode=False)
        x = x.astype("float64")
        out = np.empty((r, o), dtype="float64")
        half = p.get("half_accum", False)
        if half:
            # Eight F16 FMAs per even/odd lane, then a F32 complete-K sum.
            # Cover both permitted F16 rounding directions, plus subnormal
            # absolute error. Ordinary F32 projections keep their old gate.
            half_gamma = 8 * 2**-10 / (1 - 8 * 2**-10)
            total_gamma = ((k + 15) // 16) * 2**-23
            bounds = np.empty((r, o), dtype="float64")
            absolute_x = np.abs(x)
        for start in range(0, o, 128):
            stop = min(o, start + 128)
            weight = decode_rows(values["w"], p["type"], k, start, stop)
            if r > 1 and not exact_rows:
                weight = weight.astype("float16")
            section = x @ weight.astype("float64").T
            if half:
                error = (half_gamma + total_gamma) * (
                    absolute_x @ np.abs(weight.astype("float64")).T
                ) + k * 2**-24
            if kind == "ffn":
                other = decode_rows(values["w2"], p["type"], k, start, stop)
                if r > 1:
                    other = other.astype("float16")
                up = x @ other.astype("float64").T
                if half:
                    up_error = (half_gamma + total_gamma) * (
                        absolute_x @ np.abs(other.astype("float64")).T
                    ) + k * 2**-24
                    error = (
                        1.1 * np.abs(up) * error
                        + np.abs(section / (1 + np.exp(-section))) * up_error
                        + 1.1 * error * up_error
                    )
                section = section / (1 + np.exp(-section)) * up
            elif kind == "linear_add":
                section += values["residual"].reshape(r, o)[:, start:stop]
                if half:
                    error += np.abs(section) * 2**-23
            out[:, start:stop] = section
            if half:
                bounds[:, start:stop] = error + np.abs(section) * 2**-21
        expected["out"][:] = out.reshape(values["out"].shape)
        if p.get("weight_layout", "raw") == "planar":
            if p["type"] != 2:
                raise ValueError("planar dense validation requires Q4_0")
            from akas.quantization.weights.ggml.kernel import repack_host

            for name in ("w", "w2") if kind == "ffn" else ("w",):
                raw = values[name].view("uint8").reshape(-1)
                raw[:] = repack_host(raw)
        if half:

            def check_short_half(actual, wanted):
                a, w = actual.astype("float64"), wanted.astype("float64")
                assert np.isfinite(a).all()
                assert np.all(np.abs(a - w) <= bounds.reshape(w.shape))
                # The worst-case per-element cancellation bound alone is too
                # permissive for a broken shader. Retain a separate RMS gate.
                assert (
                    np.linalg.norm(a - w) / max(float(np.linalg.norm(w)), 1e-30) < 0.005
                )

            return ValidationCase(
                values, expected, comparators={"out": check_short_half}
            )
        return ValidationCase(values, expected)
    if "scales" in values:
        from akas.quantization.host import decode_storage, encode_storage

        rng = np.random.default_rng(31)
        values["w"][:] = encode_storage(rng.normal(0, 1, values["w"].shape))
        values["scales"][:] = np.float32(0.125)
        weight = decode_storage(values["w"]).astype("float64")
        weight *= np.repeat(np.repeat(values["scales"], 128, axis=0), 128, axis=1)[
            :o, :k
        ]
        if "activation_scales" in values:
            values["x"][:] = encode_storage(rng.normal(0, 1, values["x"].shape))
            values["activation_scales"][:] = np.float32(0.125)
            x = decode_storage(values["x"]) * np.repeat(
                values["activation_scales"], 128, axis=1
            )
        else:
            blocks = values["x"].reshape(r, k // 128, 128)
            scales = np.maximum(
                np.max(np.abs(blocks), axis=2, keepdims=True), np.float32(1e-12)
            ) / np.float32(448)
            x = (decode_storage(encode_storage(blocks / scales)) * scales).reshape(r, k)
        expected = {name: value.copy() for name, value in values.items()}
        expected["out"][:] = x.astype("float64") @ weight.T
        if p.get("bf16_output"):
            from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

            expected["out"][:] = decode_bfloat16(encode_bfloat16(expected["out"]))
        return ValidationCase(values, expected)
    if kind == "split_merge":
        out = np.zeros((r, o), dtype="float32")
        for part in range(p["parts"]):
            out += values["x"][:, part]
        expected["out"][:] = out
        return ValidationCase(values, expected, rtol=0, atol=0)
    if kind == "split_linear":
        block = p["bk"]
        span = ((k + block - 1) // block + p["parts"] - 1) // p["parts"] * block
        compute_dtype = "float32" if max(r * k, o * k) > 4194304 else "float64"
        for part in range(p["parts"]):
            begin, end = (part * span, min(k, (part + 1) * span))
            expected["out"][:, part] = (
                values["x"][:, begin:end].astype(compute_dtype)
                @ values["w"][:, begin:end].astype(compute_dtype).T
            )
        return ValidationCase(values, expected)
    compute_dtype = "float32" if max(r * k, o * k) > 4194304 else "float64"
    x = values["x"].reshape(r, k).astype(compute_dtype)
    w = values["w"].reshape(o, k).astype(compute_dtype)
    out = x @ w.T
    if kind == "ffn":
        up = x @ values["w2"].reshape(o, k).astype(compute_dtype).T
        out = out / (1 + np.exp(-out)) * up
    elif kind == "linear_add":
        out += values["residual"].reshape(r, o)
    stride, offset = (p.get("output_stride", o), p.get("output_offset", 0))
    expected["out"].reshape(r, stride)[:, offset : offset + o] = out
    return ValidationCase(values, expected, rtol=0.02, atol=0.002)


VALIDATIONS = {
    name: validation
    for name in (
        "linear",
        "gemv",
        "ffn",
        "linear_add",
        "bf16_linear",
        "fp8_linear",
        "split_linear",
        "split_merge",
    )
}


VALIDATIONS["fp8_swiglu"] = fp8_swiglu_validation


def quantized_validation(kind, parameters, signature):
    """Check encoded operands independently, including explicit FP16 staging."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.host import encode_storage, decode_storage
    from akas.quantization.activations.q16.validation import (
        encode as encode_q16,
        decode as decode_q16,
    )
    from akas.quantization.weights.ggml.validation import sample_weight
    from tensor.runtime.dtypes import encode_bfloat16, decode_bfloat16

    p = parameters
    rows, depth, columns = p["r"], p["k"], p["o"]
    values = sample_arguments(signature)
    rng = np.random.default_rng(71)
    activation = p.get("activation_format")
    source = rng.normal(0, 0.15, (rows, depth)).astype("float32")
    if activation in ("q8", "q16"):
        if activation == "q16":
            packed, scales, sums = encode_q16(source)
            x = decode_q16(packed, scales, rows=rows, depth=depth)
        else:
            blocks = source.reshape(-1, 32)
            scales = np.maximum(
                np.abs(blocks).max(-1) / np.float32(127), np.float32(1e-20)
            )
            quant = np.rint(blocks / scales[:, None]).astype("int8")
            packed = quant.reshape(-1).view("uint32")
            sums = quant.astype("int32").sum(-1, dtype="int32")
            x = (quant.astype("float32") * scales[:, None]).reshape(rows, depth)
        for name, data in [
            ("x", packed),
            ("activation_scales", scales),
            ("sums", sums),
        ]:
            if name in values:
                values[name][:] = data.reshape(values[name].shape)
    elif activation == "fp8":
        source = decode_bfloat16(encode_bfloat16(source))
        blocks = source.reshape(rows, depth // 128, 128)
        scales = np.maximum(np.abs(blocks).max(-1), np.float32(1e-12)) / np.float32(448)
        bits = encode_storage(blocks / scales[..., None])
        values["x"].view("uint8")[:] = bits.reshape(values["x"].view("uint8").shape)
        values["activation_scales"][:] = scales
        x = (decode_storage(bits) * scales[..., None]).reshape(rows, depth)
    else:
        values["x"][:] = source
        x = source
    if p.get("weight_format", "ggml") == "fp8":
        bits = rng.integers(0, 127, (columns, depth), dtype="uint8")
        values["w"].view("uint8")[:] = bits.reshape(values["w"].view("uint8").shape)
        scales = decode_bfloat16(
            encode_bfloat16(
                rng.uniform(0.001, 0.005, values["weight_scales"].shape).astype(
                    "float32"
                )
            )
        )
        values["weight_scales"][:] = scales
        if p.get("weight_options", {}).get("scale_layout") == "channel":
            factors = scales
        else:
            factors = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[
                :columns, :depth
            ]
        w = decode_storage(bits) * factors
    else:
        encoding = p.get("weight_options", {}).get("encoding", p.get("type"))
        w = sample_weight(values["w"], encoding).reshape(columns, depth)
    x = x.astype("float16").astype("float64")
    w = w.astype("float16").astype("float64")
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"][:] = x @ w.T
    # Channel-scaled matrices use the same F16 operands/F32 MMA arithmetic as
    # packed projections. Match their absolute tolerance for long reductions
    # near cancellation; block-scaled references keep the existing threshold.
    channel = p.get("weight_options", {}).get("scale_layout") == "channel"
    return ValidationCase(
        values, expected, rtol=0.002, atol=0.002 if channel else 0.0001
    )


def _sample_projection_weight(buffer, encoding, width, depth, *, aligned, seed=31):
    import numpy as np
    from akas.quantization.weights.ggml.validation import sample_weight

    if not aligned:
        return sample_weight(buffer, encoding, seed=seed).reshape(width, depth)
    from akas.quantization.weights.ggml import kernel as ggml_kernel

    raw = np.empty(width * depth // 32 * 34, "uint8")
    decoded = sample_weight(raw, encoding, seed=seed).reshape(width, depth)
    buffer[:] = ggml_kernel.resolve("q8_aligned_words")(raw)
    return decoded


def _q6_half_projection(raw, coefficients, scales, rows, depth):
    """Independent GGUF decode with the HIP Q6_K head's half reduction order."""
    import numpy as np
    from akas.quantization.weights.ggml.kernel import decode_host

    blocks = raw.reshape(-1, 210)
    factors = blocks[:, 208:].copy().view("float16") * blocks[:, 192:208].view("int8")
    # Decode unit-scale weights to recover signed six-bit coefficients even
    # when a superblock contains a zero subscale.
    unit = blocks.copy()
    unit[:, 192:208] = 1
    unit[:, 208:] = np.array([1], dtype="float16").view("uint8")
    weight = decode_host(unit.reshape(-1), 14).reshape(-1, depth // 32, 2, 2, 8)
    x = coefficients.reshape(rows, depth // 32, 2, 2, 8)
    dots = np.einsum("rbgti,obgti->robgt", x, weight, dtype="float32")
    groups = dots.astype("float16").sum(axis=-1, dtype="float16")
    groups *= scales.reshape(rows, 1, -1, 1).astype("float16")
    factors = factors.reshape(1, -1, depth // 32, 2)
    # gfx1031 contracts the second product and pair addition (v_pk_fma_f16).
    # A binary64 intermediate preserves the single rounding at the pair sum.
    first = groups[..., 0] * factors[..., 0]
    partial = (first + groups[..., 1].astype("float64") * factors[..., 1]).astype(
        "float16"
    )
    return np.cumsum(partial, axis=-1, dtype="float16")[:, :, -1]


def q8_signed_projection_validation(kind, parameters, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    rows, depth, width = (parameters[n] for n in ("r", "k", "o"))
    values = sample_arguments(signature)
    rng = np.random.default_rng(43)
    coefficients = rng.integers(-127, 128, size=(rows * depth // 32, 32), dtype="int8")
    scales = rng.uniform(1e-4, 2e-3, size=(rows * depth // 32,)).astype("float32")
    values["packed"][:] = coefficients.view("uint32").reshape(-1)
    if values["scales"].dtype == np.uint32:
        block_scales = scales.astype("float16")
        bias = -8 * coefficients.astype("int32").sum(axis=1)
        values["scales"][:] = block_scales.view("uint16").astype("uint32") | (
            (bias.astype("uint32") & 0xFFFF) << 16
        )
    else:
        values["scales"][:] = scales
        block_scales = values["scales"]
    activation = (coefficients.astype("float64") * block_scales[:, None]).reshape(
        rows, depth
    )
    if parameters.get("type") == 14:
        from akas.quantization.weights.ggml.validation import sample_weight

        # Decode canonical GGUF blocks independently of the HIP storage layout.
        interleave = parameters.get("q6_interleave") == 32
        blocks = depth // 256
        stride = 212 if interleave else 210
        storage = values["w"].view("uint8")[: width * blocks * stride]
        expected = np.empty((rows, width), dtype="float64")
        for start in range(0, width, 2048):
            stop = min(width, start + 2048)
            raw = np.empty((stop - start) * blocks * 210, dtype="uint8")
            sample_weight(raw, 14, seed=31 + start, decode=False)
            expected[:, start:stop] = _q6_half_projection(
                raw, coefficients, block_scales, rows, depth
            )
            destination = storage[start * blocks * stride : stop * blocks * stride]
            if interleave:
                padded = destination.reshape(-1, blocks, 32, 212)
                padded[..., :210] = raw.reshape(-1, 32, blocks, 210).swapaxes(1, 2)
                padded[..., 210:] = 0
            else:
                destination[:] = raw
        return ValidationCase(values, {**values, "out": expected.reshape(-1)})
    if parameters.get("type") == 2:
        weights = _sample_projection_weight(values["w"], 2, width, depth, aligned=False)
        result = activation @ weights.astype("float64").T
        stripe = parameters.get("q8_stripe")
        if stripe:
            for name in ("packed", "scales"):
                data = values[name].reshape(rows, depth // (32 * stripe), stripe, -1)
                values[name] = data.swapaxes(0, 1).copy().reshape(-1)
        if parameters.get("weight_layout") in ("planar", "planar8", "planar16"):
            from akas.quantization.weights.ggml.kernel import repack_host

            raw = values["w"]
            interleave = parameters.get("q4_interleave")
            if interleave:
                raw = (
                    raw.view("uint8")
                    .reshape(-1, interleave, depth // 32, 18)
                    .swapaxes(1, 2)
                )
            values["w"][:] = repack_host(raw, target="planar").view("uint32")
        return ValidationCase(values, {**values, "out": result.reshape(-1)})
    aligned = parameters.get("q8_aligned", False)
    expected = np.empty((rows, width), "float64")
    stride = depth // 32 * (36 if aligned else 34) // 4
    for start in range(0, width, 2048):
        stop = min(start + 2048, width)
        destination = values["w"][start * stride : stop * stride]
        weights = _sample_projection_weight(
            destination, 8, stop - start, depth, aligned=aligned, seed=31 + start
        )
        expected[:, start:stop] = activation @ weights.astype("float64").T
    if kind == "ffn":
        other = _sample_projection_weight(
            values["w2"], 8, width, depth, aligned=aligned, seed=44
        )
        up = activation @ other.astype("float64").T
        expected = expected / (1 + np.exp(-expected)) * up
    expected = expected.reshape(-1)
    if kind == "linear_add":
        expected += values["residual"]
    return ValidationCase(values, {**values, "out": expected.astype("float32")})


def q16_projection_validation(kind, parameters, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.activations.q16.validation import encode, decode

    values = sample_arguments(signature)
    rows, depth = parameters["r"], parameters["k"]
    rng = np.random.default_rng(43)
    packed, scales, sums = encode(
        rng.normal(0, 0.15, (rows, depth)).astype("float32"),
        fixed_residual=parameters.get("integer", {}).get("fixed_residual", False),
    )
    for name, value in (("packed", packed), ("scales", scales), ("sums", sums)):
        values[name][:] = value.reshape(values[name].shape)
    width = parameters["o"]
    encoding = parameters.get("type", 2)
    aligned = parameters.get("q8_aligned", False)
    weights = _sample_projection_weight(
        values["w"], encoding, width, depth, aligned=aligned
    )
    x = decode(values["packed"], values["scales"], rows=rows, depth=depth)
    out = x @ weights.astype("float64").T
    if kind in ("ffn", "ffn_q16"):
        other = _sample_projection_weight(
            values["w2"], encoding, width, depth, aligned=aligned, seed=44
        )
        up = x @ other.astype("float64").T
        out = out / (1 + np.exp(-out)) * up
    if parameters.get("weight_layout", "raw") == "planar":
        from akas.quantization.weights.ggml.kernel import repack_host

        for name in ("w", "w2") if kind in ("ffn", "ffn_q16") else ("w",):
            raw = values[name].view("uint8").reshape(-1)
            raw[:] = repack_host(raw)
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"][:] = out.reshape(expected["out"].shape)
    return ValidationCase(values, expected)


def half_input_validation(kind, parameters, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    edges = np.array(
        [
            0.0,
            -0.0,
            2**-25,
            -(2**-25),
            3 * 2**-25,
            2**-24,
            2**-14 - 2**-25,
            1 + 2**-11,
            1 + 3 * 2**-11,
            65504.0,
        ],
        "float32",
    )
    flat = values["x"].reshape(-1)
    flat[: min(flat.size, edges.size)] = edges[: min(flat.size, edges.size)]
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"][:] = values["x"].astype("float16")

    def exact(actual, reference):
        np.testing.assert_array_equal(actual.view("uint16"), reference.view("uint16"))

    return ValidationCase(values, expected, comparators={"out": exact})


def geglu_projection_validation(kind, p, signature):
    import math
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.weights.ggml.validation import sample_weight, decode_rows

    values = sample_arguments(signature)
    r, k, o = (p[n] for n in ("r", "k", "o"))
    for i, name in enumerate(("w", "w2")):
        sample_weight(values[name], p["type"], seed=31 + i, decode=False)
    x = values["x"].reshape(r, k).astype("float16").astype("float64")
    expected = dict(values)
    result = np.empty((r, o), dtype="float32")
    for start in range(0, o, 512):
        stop = min(o, start + 512)
        gate, up = [
            x
            @ decode_rows(values[n], p["type"], k, start, stop)
            .astype("float16")
            .astype("float64")
            .T
            for n in ("w", "w2")
        ]
        result[:, start:stop] = (
            0.5 * gate * (1 + np.vectorize(math.erf)(gate / 2**0.5)) * up
        )
    expected["out"] = result.reshape(values["out"].shape).astype(values["out"].dtype)
    return ValidationCase(values, expected, rtol=0.002, atol=0.002)


def q4_q8_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments
    from akas.quantization.weights.ggml.validation import sample_weight

    v = sample_arguments(signature)
    r, k, o = p["r"], p["k"], p["o"]
    rng = np.random.default_rng(83)
    signed = rng.integers(-127, 128, (r, k), dtype="int16").astype("int8")
    v["x"][:] = signed.reshape(-1).view("uint32")
    v["scales"][:] = rng.uniform(0.001, 0.003, v["scales"].shape)
    x = signed.astype("float64") * v["scales"].reshape(r, k // 32).repeat(32, axis=1)
    w = sample_weight(v["w"], 2).reshape(o, k).astype("float64")
    result = x @ w.T
    if p.get("paired", False):
        w2 = sample_weight(v["w2"], 2, seed=32).reshape(o, k).astype("float64")
        result = result / (1 + np.exp(-result)) * (x @ w2.T)
    if (
        p.get("weight_options", {}).get("layout", p.get("weight_layout", "raw"))
        == "planar"
    ):
        from akas.quantization.weights.ggml.kernel import repack_host

        for name in ("w", "w2") if p.get("paired", False) else ("w",):
            v[name][:] = repack_host(v[name], target="planar")
    return ValidationCase(
        v, {**v, "out": result.reshape(-1).astype("float32")}, rtol=0.002, atol=0.0002
    )


def q4_q8_ffn_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase

    r, o = p["r"], p["o"]
    projection_signature = [
        s for s in signature if s["name"] not in ("out", "out_scales")
    ]
    projection_signature.append(dict(name="out", shape=[r * o], dtype="float32"))
    base = q4_q8_validation(kind, {**p, "paired": True}, projection_signature)
    # The fused boundary rounds SwiGLU to F16 before independent Q8 encoding.
    f = base.expected["out"].astype("float16").astype("float32").reshape(-1, 32)
    scales = np.maximum(np.abs(f).max(axis=1) / np.float32(127), np.float32(1e-20))
    quantized = np.rint(f / scales[:, None]).astype("int8").reshape(-1).view("uint32")
    values = {
        **base.arguments,
        "out": np.zeros(r * o // 4, "uint32"),
        "out_scales": np.zeros(r * o // 32, "float32"),
    }

    def packed(actual, expected):
        # F64 reference vs F32 accumulation can straddle one rounding boundary.
        np.testing.assert_allclose(
            actual.view("int8"), expected.view("int8"), rtol=0, atol=1
        )

    return ValidationCase(
        values,
        {**values, "out": quantized, "out_scales": scales},
        rtol=0.002,
        atol=1e-9,
        comparators={"out": packed},
    )


def _unpack_outputs(values, expected, p, first, depth):
    import numpy as np
    from akas.quantization.weights.ggml.validation import decode_rows, sample_weight

    def exact(actual, reference):
        np.testing.assert_array_equal(actual.view("uint16"), reference.view("uint16"))

    checks = {}
    for i in (first, first + 2):
        weight = values[f"arg{i}"]
        sample_weight(weight, 2, seed=31 + i, decode=False)
        out = f"arg{i + 1}"
        result = np.empty_like(values[out])
        for start in range(0, p["unpack_rows"], 512):
            stop = min(start + 512, p["unpack_rows"])
            result[start:stop] = decode_rows(weight, 2, depth, start, stop)
        expected[out] = result
        checks[out] = exact
    return checks


def parallel_validation(kind, p, signature):
    import numpy as np
    from akas.quantization.weights.ggml.validation import decode_rows, sample_weight
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    expected = dict(values)
    if kind == "cast_unpack":
        case = half_input_validation(
            "linear_half_input",
            p,
            [dict(signature[4], name="x"), dict(signature[5], name="out")],
        )
        values["arg4"] = expected["arg4"] = case.arguments["x"]
        values["arg5"] = case.arguments["out"]
        expected["arg5"] = case.expected["out"]
        checks = _unpack_outputs(values, expected, p, 0, p["k"])
        checks["arg5"] = case.comparators["out"]
        return ValidationCase(values, expected, comparators=checks)
    if kind in ("parallel_q16", "parallel_unpack"):
        from akas.quantization.activations.q16.validation import encode, decode

        rows, depth = p["r"], p["k"]
        source = (
            np.random.default_rng(43).normal(0, 0.15, (rows, depth)).astype("float32")
        )
        for j, part in enumerate(encode(source, fixed_residual=False)):
            target = values[f"arg{j}"]
            target[:] = part.reshape(target.shape)
        x = decode(values["arg0"], values["arg1"], rows=rows, depth=depth)
        widths = [p["o"]] if kind == "parallel_unpack" else p["widths"]
        for i, width in enumerate(widths):
            weight = values[f"arg{3 + 2 * i}"]
            decoded = sample_weight(weight, 2, seed=31 + i).reshape(width, depth)
            out = f"arg{4 + 2 * i}"
            expected[out] = (x @ decoded.astype("float64").T).reshape(values[out].shape)
        if kind == "parallel_unpack":
            checks = _unpack_outputs(values, expected, p, 5, p["o"])
            return ValidationCase(values, expected, comparators=checks)
        return ValidationCase(values, expected)
    x = values["arg0"].astype("float64")
    if kind == "rms_projection_prefix":
        expected["arg2"] = x / np.sqrt(np.mean(x * x) + p["norm_eps"]) * values["arg1"]
        for i in range(len(p["widths"])):
            weight = values[f"arg{3 + 2 * i}"]
            expected[f"arg{4 + 2 * i}"] = weight[: p["prefix_words"]].copy()
        return ValidationCase(values, expected)
    for i, width in enumerate(p["widths"]):
        weight = values[f"arg{2 * i + 1}"]
        sample_weight(weight, 2, seed=31 + i, decode=False)
        if p.get("prefix_words"):
            # Different valid data in the original prefix catches a kernel
            # that ignores scratch or switches sources at the wrong index.
            original = weight.copy()
            values[f"staged{i}"][:] = original[: p["prefix_words"]]
            weight[: p["prefix_words"]] = 0
            weight = original
        out = f"arg{2 * i + 2}"
        result = values[out].copy()
        for start in range(0, width, 128):
            stop = min(start + 128, width)
            decoded = decode_rows(weight, 2, p["k"], start, stop)
            result[start:stop] = decoded.astype("float64") @ x
        expected[out] = result
    return ValidationCase(values, expected)


def q4_expressions(weight, blocks, depth, *, paired, subgroup, compact_scales=False):
    """Decode the original byte layout independently of compiler indexing."""
    import numpy as np

    width = 128 if paired else 256
    lanes = 16 if paired and not subgroup else 32
    steps = depth // (lanes * 8)
    groups = weight.view(np.uint8).reshape(-1, depth // 32, 18)[
        : blocks * (width // lanes)
    ]
    if paired:
        entries = groups[:, :, 2:].copy().view("<u4")
    else:
        entries = groups[:, :, :2].copy().view("<u2").astype(np.uint32)
        if not compact_scales:
            entries = np.repeat(entries, 4, axis=2)
    values = lanes // 4 if compact_scales and not paired else lanes
    return (
        entries.reshape(blocks, width // lanes, steps, values)
        .transpose(0, 2, 1, 3)
        .flatten()
    )


def overlap_validation(kind, p, signature):
    from akas.ops.normalization.validation import validation as normalize
    from akas.quantization.weights.ggml.validation import sample_weight
    from akas.validation import ValidationCase, sample_arguments

    original = kind.removeprefix("overlap_")
    names = {
        "rms": ("x", "w", "out"),
        "linear": ("x", "w", "out"),
        "ffn": ("x", "w", "w2", "out"),
        "linear_add": ("x", "w", "residual", "out"),
    }[original]
    base = [
        dict(s, name=n) for s, n in zip(signature[: len(names)], names, strict=True)
    ]
    if original == "rms":
        case = normalize("rms", dict(r=1, c=p["k"], eps=p["eps"]), base)
    else:
        params = dict(p, k=p["o"], o=p["k"]) if original == "linear_add" else p
        case = validation(original, params, base)
    mapping = {n: s["name"] for n, s in zip(names, signature)}
    values = {mapping[n]: v for n, v in case.arguments.items()}
    expected = {mapping[n]: v for n, v in case.expected.items()}
    extra = sample_arguments(signature[len(names) :])
    values.update(extra)
    expected.update(extra)

    def staged(name, depth, paired):
        return q4_expressions(
            values[name],
            p["stage_blocks"],
            depth,
            paired=paired,
            subgroup=p["subgroup"],
            compact_scales=p.get("compact_scales", False),
        )

    if original == "rms":
        for j in range(2 if p["paired"] else 1):
            w = f"arg{3 + j}"
            sample_weight(values[w], 2, seed=31 + j, decode=False)
            expected[f"arg{4 + int(p['paired']) + j}"] = staged(w, p["k"], p["paired"])
    elif original == "ffn":
        for n, s in (("arg1", "arg4"), ("arg2", "arg5")):
            values[s][:] = staged(n, p["k"], True)
        sample_weight(values["arg6"], 2, decode=False)
        expected["arg7"] = staged("arg6", p["o"], False)
    else:
        values["partial0"][:] = staged("w", params["k"], False)
    return ValidationCase(values, expected, case.rtol, case.atol)


def prefill_prefix_validation(kind, p, signature):
    from akas.ops.normalization.validation import validation as normalize
    from akas.quantization.weights.ggml.validation import sample_weight
    from akas.validation import ValidationCase, sample_arguments

    consumer = kind == "prefix_ffn"
    cast = p["producer"] == "cast"
    names = (
        ("x", "w", "w2", "out")
        if consumer
        else ("x", "out")
        if cast
        else ("x", "w", "out")
    )
    base = [
        dict(s, name=n) for s, n in zip(signature[: len(names)], names, strict=True)
    ]
    if consumer:
        case = validation("ffn", p, base)
    elif cast:
        case = half_input_validation("linear_half_input", p, base)
    else:
        case = normalize("rms", dict(r=1, c=p["k"], eps=p["eps"]), base)
    rename = {n: s["name"] for n, s in zip(names, signature)}
    extra = sample_arguments(signature[len(names) :])
    values = {rename[n]: v for n, v in case.arguments.items()}
    # The cast recipe copies the input expectation; stage only declared outputs.
    values.update(extra)
    expected = {**values, rename["out"]: case.expected["out"]}
    for j, n in enumerate(("w", "w2")):
        if consumer:
            values[f"staged{j}"][:] = values[n][: p["prefix_words"]]
        else:
            index = len(names) + j * 2
            weight = values[f"arg{index}"]
            sample_weight(weight, 2, seed=31 + j, decode=False)
            expected[f"arg{index + 1}"] = weight[: p["prefix_words"]].copy()
    return ValidationCase(
        values,
        expected,
        case.rtol,
        case.atol,
        {rename[n]: v for n, v in case.comparators.items()},
    )


def rms_half_validation(kind, p, signature):
    from akas.ops.normalization.validation import validation as normalize

    return normalize("rms", p, signature)


VALIDATIONS["rms_half_input"] = rms_half_validation
VALIDATIONS["prefix_prepare"] = VALIDATIONS["prefix_ffn"] = prefill_prefix_validation
for _overlap in ("overlap_rms", "overlap_linear", "overlap_ffn", "overlap_linear_add"):
    VALIDATIONS[_overlap] = overlap_validation
VALIDATIONS["parallel_linear"] = parallel_validation
VALIDATIONS["parallel_q16"] = parallel_validation
VALIDATIONS["parallel_unpack"] = parallel_validation
VALIDATIONS["cast_unpack"] = parallel_validation
VALIDATIONS["interleaved_unpack"] = lambda kind, p, signature: parallel_validation(
    "parallel_unpack", p, signature
)
VALIDATIONS["pipeline_ffn"] = lambda kind, p, signature: validation("ffn", p, signature)
VALIDATIONS["tree_ffn"] = VALIDATIONS["pipeline_ffn"]
VALIDATIONS["packed_ffn"] = VALIDATIONS["pipeline_ffn"]
VALIDATIONS["packed_vector"] = VALIDATIONS["packed_linear"] = (
    lambda kind, p, signature: validation("linear", p, signature)
)
VALIDATIONS["packed_linear_add"] = lambda kind, p, signature: validation(
    "linear_add", p, signature
)
for _pipeline in ("pipeline_linear", "pipeline_linear_add"):
    VALIDATIONS[_pipeline] = lambda kind, p, signature: validation(
        kind.removeprefix("pipeline_"), p, signature
    )
for _wave in ("wave_linear", "wave_linear_add", "wave_ffn"):
    VALIDATIONS[_wave] = lambda kind, p, signature: validation(
        kind.removeprefix("wave_"), p, signature
    )
VALIDATIONS["prefetch_ffn"] = VALIDATIONS["pipeline_ffn"]
VALIDATIONS["prefetch_linear"] = lambda kind, p, signature: validation(
    "linear", p, signature
)
VALIDATIONS["q4_half_linear"] = VALIDATIONS["prefetch_linear"]
VALIDATIONS["q4_half_ffn"] = VALIDATIONS["prefetch_ffn"]
VALIDATIONS["rms_projection_prefix"] = parallel_validation
VALIDATIONS["matmul"] = validation
VALIDATIONS["linear_half_input"] = half_input_validation
VALIDATIONS.update(
    {name: pipeline_validation for name in ("projection_partial", "projection_merge")}
)
VALIDATIONS["quantized_linear"] = quantized_validation
VALIDATIONS["quantized_projection"] = projection_validation
VALIDATIONS["geglu_linear"] = geglu_projection_validation
VALIDATIONS["q4_q8_linear"] = q4_q8_validation
VALIDATIONS["q4_q8_ffn"] = q4_q8_ffn_validation
VALIDATIONS["linear_bias_activation"] = staged_projection_validation
VALIDATIONS["linear_w16a16"] = staged_projection_validation
