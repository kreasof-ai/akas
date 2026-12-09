"""Independent numerical and state qualification for activation."""


def validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    p = {
        **p,
        "r": p.get("slots", p.get("r", 1)) * p.get("chunk", 1)
        if p.get("packed")
        else p.get("r", 1),
    }
    expected = {
        name: value.copy() if name == "out" else value for name, value in values.items()
    }
    r, c = (p["r"], p["c"])
    if p.get("expert_rows", kind == "swiglu_experts"):
        r *= p.get("top", 1)
    if len(values) == 2 and "x" in values:
        x = values["x"].reshape(r, 2 * c)
        gate_all, up_all = (x[:, :c], x[:, c:])
    else:
        parts = p.get("partitions", 1)
        inputs = []
        for name, value in values.items():
            if name == "out":
                continue
            if parts > 1:
                value = value.reshape(r, parts, c)
                total = np.zeros((r, c), dtype="float32")
                for part in range(parts):
                    total += value[:, part].astype("float32")
                inputs.append(total)
            else:
                inputs.append(value.reshape(r, c))
        gate_all, up_all = inputs
    out_dtype = next((row["dtype"] for row in signature if row["name"] == "out"))
    out_bf16 = out_dtype == "bfloat16"
    out_f16 = out_dtype == "float16"
    out_2d = expected["out"].reshape(r, c)
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

    for begin in range(0, r, 1024):
        end = min(r, begin + 1024)
        gate, up = (gate_all[begin:end], up_all[begin:end])
        if p.get("round_inputs"):
            round_dtype = p.get("round_dtype", out_dtype)
            if round_dtype == "float16":
                gate = gate.astype("float16").astype("float32")
                up = up.astype("float16").astype("float32")
            elif round_dtype == "bfloat16":
                gate = decode_bfloat16(encode_bfloat16(gate))
                up = decode_bfloat16(encode_bfloat16(up))
        gate_f64 = gate.astype("float64")
        out = gate_f64 / (1 + np.exp(-gate_f64)) * up
        if out_bf16:
            out = decode_bfloat16(encode_bfloat16(out))
        elif out_f16:
            out = out.astype("float16").astype("float32")
        out_2d[begin:end] = out
    return ValidationCase(values, expected)


def sigmoid_bias_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    expected = dict(values)
    expected["out"] = (
        1 / (1 + np.exp(-(values["x"].astype("float64") + float(values["bias"][0]))))
    ).astype("float32")
    return ValidationCase(values, expected, rtol=2e-6, atol=1e-7)


def gated_validation(kind, p, signature):
    import math
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    expected = dict(values)
    x = values["x"].astype("float64")
    if kind == "geglu":
        erf = np.fromiter(
            (math.erf(float(v)) for v in (x * 2**-0.5).flat), dtype="float64"
        ).reshape(x.shape)
        expected["out"] = (0.5 * x * (1 + erf) * values["y"]).astype("float32")
    else:
        expected["out"] = (
            x / (1 + np.exp(-np.repeat(values["gate"].astype("float64"), p["d"])))
        ).astype("float32")
    if kind == "head_gate_half":
        expected["out"] = expected["out"].astype("float16")
        return ValidationCase(values, expected, rtol=0.002, atol=0.002)
    if kind == "head_gate_bf16":
        from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

        expected["out"] = decode_bfloat16(encode_bfloat16(expected["out"]))
        return ValidationCase(values, expected, rtol=0.002, atol=0.002)
    return ValidationCase(values, expected, rtol=2e-5, atol=2e-6)


def column_activation_validation(kind, p, signature):
    import math
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    x = values["x"].astype("float64") + values.get("bias", 0)
    if kind == "softplus_bias":
        return ValidationCase(
            values, {**values, "out": np.logaddexp(0, x).astype("float32")}
        )
    if kind == "sigmoid":
        return ValidationCase(
            values, {**values, "out": (1 / (1 + np.exp(-x))).astype("float32")}
        )
    if kind == "silu":
        return ValidationCase(
            values, {**values, "out": (x / (1 + np.exp(-x))).astype("float32")}
        )
    if kind != "column_bias":
        erf = np.frompyfunc(math.erf, 1, 1)
        x *= 0.5 * (1 + erf(x / math.sqrt(2)).astype("float64"))
    if p.get("output_dtype") == "float16":
        return ValidationCase(
            values, {**values, "out": x.astype("float16")}, rtol=0.001, atol=2e-7
        )
    return ValidationCase(values, {**values, "out": x.astype("float32")})


def softcap_validation(kind, p, signature):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    values["x"] *= 30
    if kind == "logit_softcap":
        out = p["cap"] * np.tanh(values["x"] / p["cap"])
    else:
        source = decode_bfloat16(encode_bfloat16(values["x"]))
        gate, up = source[..., ::2], source[..., 1::2]
        capped_gate = p["gate_cap"] * np.tanh(gate / p["gate_cap"])
        capped_up = p["up_cap"] * np.tanh(up / p["up_cap"])
        out = (
            capped_gate / (1 + np.exp(-gate)) * capped_up * values["weights"][..., None]
        )
        out = decode_bfloat16(encode_bfloat16(out))
    return ValidationCase(values, {**values, "out": out})


def split_softcap_validation(kind, p, signature):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    gate = decode_bfloat16(encode_bfloat16(values["gate"]))
    up = decode_bfloat16(encode_bfloat16(values["up"]))
    capped_gate = p["gate_cap"] * np.tanh(gate / p["gate_cap"])
    capped_up = p["up_cap"] * np.tanh(up / p["up_cap"])
    out = capped_gate / (1 + np.exp(-gate)) * capped_up * values["weights"][..., None]
    out = decode_bfloat16(encode_bfloat16(out))
    return ValidationCase(values, {**values, "out": out})
