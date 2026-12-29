"""Independent numerical and state qualification for gdn."""


def journal_validation(kind, p, signature):
    """Independent delayed-update algebra and journal bookkeeping."""
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    slots, window, pool = (p["slots"], p["window"], p["pool"])
    values["mapping"][:] = np.linspace(0, pool - 1, slots, dtype="int32")[::-1]
    if "lengths" in values:
        values["lengths"][:] = window
        if slots > 1:
            values["lengths"][-1] = max(1, window - 1)
    if "counts" in values:
        values["counts"][:] = np.arange(pool) % max(1, window)
    if "banks" in values:
        values["banks"][:] = np.arange(pool) % 2
    for name in ("g", "saved_g"):
        if name in values:
            values[name][:] = -np.abs(values[name]) - 0.01
    for name in ("beta", "saved_b"):
        if name in values:
            values[name][:] = 1 / (1 + np.exp(-values[name]))
    expected = {name: value.copy() for name, value in values.items()}
    if kind == "defer_accept":
        for row, slot in enumerate(values["mapping"]):
            expected["counts"][slot] = max(int(values["lengths"][row]) - 1, 0)
            expected["banks"][slot] = 1 - values["banks"][slot]
    elif kind == "defer_clear":
        expected["counts"][values["mapping"]] = 0
    elif kind == "conv_commit":
        channels = p["channels"]
        f16 = p.get("dtype") == "float16"
        for row, slot in enumerate(values["mapping"]):
            history = expected["state"][slot]
            for token in range(values["lengths"][row]):
                raw = values["x"][row * window + token, :channels]
                current = (
                    raw.astype("float16").astype("float32")
                    if f16
                    else decode_bfloat16(encode_bfloat16(raw))
                )
                history[:, :2] = history[:, 1:]
                history[:, 2] = current
    elif kind in ("gdn_materialize", "gdn_deferred"):
        for row, slot in enumerate(values["mapping"]):
            bank = int(values["banks"][slot])
            matrix = values["state"][slot].astype("float64")
            for token in range(values["counts"][slot]):
                matrix *= np.exp(values["saved_g"][bank, slot, token])[:, None, None]
                matrix += (
                    values["saved_v"][bank, slot, token]
                    * values["saved_b"][bank, slot, token, :, None]
                )[:, :, None] * values["saved_k"][bank, slot, token, :, None, :]
            if kind == "gdn_materialize":
                expected["state"][slot] = matrix
                continue
            for token in range(window):
                index = row * window + token
                if token >= values["lengths"][row]:
                    expected["out"][index] = 0
                    continue
                q, k, v = [
                    values[name][index].astype("float64") for name in ("q", "k", "v")
                ]
                matrix *= np.exp(values["g"][index])[:, None, None]
                predicted = np.einsum("hvk,hk->hv", matrix, k)
                correction = v - predicted
                matrix += (values["beta"][index, :, None] * correction)[:, :, None] * k[
                    :, None, :
                ]
                expected["out"][index] = np.einsum("hvk,hk->hv", matrix, q)
                if token == 0:
                    expected["state"][slot] = matrix
                else:
                    for name, source in (
                        ("saved_k", k),
                        ("saved_v", correction),
                        ("saved_g", values["g"][index]),
                        ("saved_b", values["beta"][index]),
                    ):
                        expected[name][1 - bank, slot, token - 1] = source
    else:
        raise ValueError("unknown deferred-state operation")
    return ValidationCase(values, expected)


def validation(kind, p, signature):
    import numpy as np
    from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    f16 = (
        any(row["dtype"] == "float16" for row in signature)
        or p.get("dtype") == "float16"
    )

    def rounded(x):
        if p.get("dtype") == "float32":
            return np.asarray(x, dtype="float32")
        if f16 and kind != "gdn_conv_prepare":
            return np.asarray(x, dtype="float16").astype("float32")
        return decode_bfloat16(encode_bfloat16(x))

    slots, chunk = (p.get("slots", p.get("r", 1)), p.get("chunk", 1))
    rows = slots * chunk
    if "mapping" in values:
        values["mapping"][:] = np.linspace(
            0, p.get("pool", slots) - 1, slots, dtype="int32"
        )[::-1]
    if "mapping" in values and "lengths" in values:
        values["lengths"][:] = chunk
        if slots > 1:
            values["lengths"][-1] = max(0, chunk - 1)
    if "active" in values:
        values["active"][:] = 1
        if slots > 1:
            values["active"][-1] = 0
    if "lengths" in values and "mapping" not in values:
        values["lengths"][:] = chunk
        if slots > 1:
            values["lengths"][-1] = max(0, chunk - 1)
    if kind in ("gdn_scan", "gdn_recurrent", "gdn_mapped_recurrent"):
        decay = "g" if "g" in values else "log_decay"
        values[decay][:] = -np.abs(values[decay]) - 0.01
        values["beta"][:] = 1 / (1 + np.exp(-values["beta"]))
    written_names = {"out", "state", "checkpoints", "q", "k", "v", "g", "beta"}
    expected = {
        name: value.copy() if name in written_names else value
        for name, value in values.items()
    }
    if kind == "gdn_conv_prepare":
        expected["out"] = np.empty_like(values["x"])
    if kind in ("gdn_conv", "gdn_conv_prepare"):
        channels = expected["out"].shape[-1]
        w = values["w"][:, 0].astype("float64")
        requests = values["mapping"] if "mapping" in values else np.arange(slots)
        histories = values["state"][requests].copy()
        lengths = (
            values["lengths"]
            if "lengths" in values
            else np.where(values["active"][:slots] != 0, chunk, 0)
        )
        for token in range(chunk):
            rows_idx = np.arange(slots) * chunk + token
            live = token < lengths
            expected["out"][rows_idx[~live]] = 0
            if not np.any(live):
                continue
            active_rows = rows_idx[live]
            current = rounded(values["x"][active_rows, :channels])
            h = histories[live]
            conv = np.sum(h * w[None, :, :3], axis=2) + current * w[None, :, 3]
            expected["out"][active_rows] = rounded(conv / (1 + np.exp(-conv)))
            h[:, :, :2] = h[:, :, 1:]
            h[:, :, 2] = current
            histories[live] = h
            if "checkpoints" in expected and token < expected["checkpoints"].shape[1]:
                expected["checkpoints"][live, token] = h
        if p.get("commit", True):
            expected["state"][requests] = histories
        if kind == "gdn_conv":
            return ValidationCase(values, expected)
        conv = expected.pop("out")
    elif kind == "restore":
        values["accepted"][:] = np.arange(slots) % (chunk + 1)
        values["lengths"][:] = chunk
        expected = {
            name: value.copy() if name in written_names else value
            for name, value in values.items()
        }
        for batch, count in enumerate(values["accepted"]):
            if count > 0 and (p.get("full_checkpoints", False) or count < chunk):
                expected["state"][batch] = values["checkpoints"][batch, count - 1]
        return ValidationCase(values, expected)
    if kind in ("gdn_prepare", "gdn_conv_prepare"):
        if kind == "gdn_prepare":
            conv = values["conv"] if "conv" in values else values["qkv"]
        heads, d = values["q"].shape[1:]
        channels = conv.shape[-1]
        key_heads = (channels - heads * d) // (2 * d)
        for begin in range(0, rows, 1024):
            end = min(rows, begin + 1024)
            n = end - begin
            q = (
                conv[begin:end, : key_heads * d]
                .reshape(n, key_heads, d)
                .astype("float64")
            )
            k = (
                conv[begin:end, key_heads * d : 2 * key_heads * d]
                .reshape(n, key_heads, d)
                .astype("float64")
            )
            q = q / np.sqrt(np.sum(q * q, axis=2, keepdims=True) + 1e-06) * d ** (-0.5)
            k = k / np.sqrt(np.sum(k * k, axis=2, keepdims=True) + 1e-06)
            expected["q"][begin:end] = np.repeat(q, heads // key_heads, axis=1)
            expected["k"][begin:end] = np.repeat(k, heads // key_heads, axis=1)
            expected["v"][begin:end] = conv[begin:end, 2 * key_heads * d :].reshape(
                n, heads, d
            )
        start = channels + heads * d
        a = (
            rounded(
                values["proj"][:, start : start + heads]
                if "proj" in values
                else values["a"]
            )
            + values["dt"]
        )
        b = rounded(
            values["proj"][:, start + heads : start + 2 * heads]
            if "proj" in values
            else values["b"]
        )
        expected["g"][:] = -np.exp(values["A"]) * (
            np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))
        )
        expected["beta"][:] = rounded(1 / (1 + np.exp(-b)))
    elif kind in ("gdn_scan", "gdn_recurrent", "gdn_mapped_recurrent"):
        requests = values["mapping"] if "mapping" in values else np.arange(slots)
        matrices = values["state"][requests].astype("float64")
        lengths = (
            values["lengths"]
            if "lengths" in values
            else np.where(values["active"][:slots] != 0, chunk, 0)
        )
        decay_name = "g" if "g" in values else "log_decay"
        for token in range(chunk):
            rows_idx = np.arange(slots) * chunk + token
            live = token < lengths
            expected["out"][rows_idx[~live]] = 0
            if not np.any(live):
                continue
            active_rows = rows_idx[live]
            q = values["q"][active_rows].astype("float64")
            k = values["k"][active_rows].astype("float64")
            v = values["v"][active_rows].astype("float64")
            g = np.exp(values[decay_name][active_rows])[:, :, None, None]
            m = matrices[live] * g
            prediction = np.einsum("bhvk,bhk->bhv", m, k)
            delta = values["beta"][active_rows, :, None] * (v - prediction)
            m += delta[:, :, :, None] * k[:, :, None, :]
            expected["out"][active_rows] = np.einsum("bhvk,bhk->bhv", m, q)
            matrices[live] = m
            if "checkpoints" in expected and token < expected["checkpoints"].shape[1]:
                expected["checkpoints"][live, token] = m
        if p.get("commit", True):
            if p.get("state_dtype") == "bfloat16":
                matrices = decode_bfloat16(encode_bfloat16(matrices.astype("float32")))
            expected["state"][requests] = matrices
    elif kind == "gdn_norm":
        heads, d = values["x"].shape[1:]
        channels = p.get("channels", 0)
        for begin in range(0, rows, 1024):
            end = min(rows, begin + 1024)
            n = end - begin
            x = rounded(values["x"][begin:end]).astype("float64")
            gate = rounded(
                values["proj"][begin:end, channels : channels + heads * d]
                if "proj" in values
                else values["z"][begin:end]
            ).reshape(n, heads, d)
            output = (
                x
                / np.sqrt(np.mean(x * x, axis=2, keepdims=True) + p["eps"])
                * values["w"]
            )
            output *= gate / (1 + np.exp(-gate))
            expected["out"][begin:end] = rounded(output.reshape(n, heads * d))
    else:
        raise ValueError(f"missing recurrent validation recipe: {kind}")
    return ValidationCase(values, expected)


VALIDATIONS = {
    name: validation
    for name in (
        "gdn_conv",
        "gdn_prepare",
        "gdn_scan",
        "gdn_recurrent",
        "gdn_mapped_recurrent",
        "gdn_norm",
        "restore",
    )
}


def _chunk_factor_reference(values, p):
    """Solve the tile systems in FP64 using dense linear algebra."""
    import numpy as np

    slots, chunk, heads, tile = (
        p[name] for name in ("slots", "chunk", "heads", "tile")
    )
    blocks = (chunk + tile - 1) // tile
    active = np.arange(blocks * tile)[None, :] < values["lengths"][:, None]
    active[:, chunk:] = False

    def tiled(name):
        x = values[name].reshape(slots, chunk, heads, -1).astype("float64")
        x = np.pad(x, ((0, 0), (0, blocks * tile - chunk), (0, 0), (0, 0)))
        x *= active[:, :, None, None]
        return x.transpose(0, 2, 1, 3).reshape(slots, heads, blocks, tile, -1)

    q, k, v = (tiled(name) for name in ("q", "k", "v"))
    prefix = tiled("g")[..., 0].cumsum(axis=-1)
    beta = tiled("beta")
    decay = np.exp(prefix)
    interval = np.exp(np.minimum(prefix[..., :, None] - prefix[..., None, :], 0))
    gram = k @ k.swapaxes(-2, -1)
    lower = np.eye(tile) + np.tril(beta * interval * gram, k=-1)
    return {
        "incoming_key": np.linalg.solve(lower, beta * decay[..., None] * k).astype(
            "float16"
        ),
        "delta_value": np.linalg.solve(lower, beta * v).astype("float16"),
        "incoming_query": (decay[..., None] * q).astype("float16"),
        "outgoing_key": (interval[..., -1, :, None] * k).astype("float16"),
        "causal": np.tril(interval * (q @ k.swapaxes(-2, -1))).astype("float16"),
        "decay": decay[..., -1].astype("float32"),
    }


def chunk_factors_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    values["lengths"][:] = p["chunk"]
    if p["slots"] > 1:
        values["lengths"][-1] = p["chunk"] // 2 + 1
    values["g"][:] = -np.abs(values["g"])
    values["beta"][:] = 1 / (1 + np.exp(-values["beta"]))
    return ValidationCase(values, {**values, **_chunk_factor_reference(values, p)})


def chunk_recurrent_validation(kind, p, signature):
    from akas.validation import ValidationCase

    slots, chunk, heads, key, value = (
        p[name] for name in ("slots", "chunk", "heads", "key", "value")
    )
    scan_inputs = [
        dict(name=name, shape=(slots * chunk, heads, width), dtype="float32")
        for name, width in (("q", key), ("k", key), ("v", value))
    ] + [
        dict(name=name, shape=(slots * chunk, heads), dtype="float32")
        for name in ("g", "beta")
    ]
    scan_inputs.extend(
        row
        for row in signature
        if row["name"] in ("mapping", "lengths", "state", "out")
    )
    reference = validation("gdn_scan", p, scan_inputs)
    if p.get("compact"):
        from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

        reference.expected["out"][:] = decode_bfloat16(
            encode_bfloat16(reference.expected["out"])
        )
    values = {**reference.arguments, **_chunk_factor_reference(reference.arguments, p)}
    arguments = {row["name"]: values[row["name"]] for row in signature}
    return ValidationCase(
        arguments,
        {
            **arguments,
            "state": reference.expected["state"],
            "out": reference.expected["out"],
        },
    )


VALIDATIONS["gdn_chunk_factors"] = chunk_factors_validation
VALIDATIONS["gdn_conv_prepare"] = validation
VALIDATIONS["gdn_chunk_recurrent"] = chunk_recurrent_validation
VALIDATIONS.update(
    {
        name: journal_validation
        for name in (
            "conv_commit",
            "defer_accept",
            "defer_clear",
            "gdn_deferred",
            "gdn_materialize",
        )
    }
)


def int8_validation(kind, p, signature):
    """Reference for GDN state stored as INT8 with per-value-row scales."""
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    slots, chunk = p.get("slots", p.get("r", 1)), p.get("chunk", 1)
    heads, key, value = p["heads"], p["key"], p["value"]
    if "mapping" in values:
        values["mapping"][:] = np.linspace(
            0, p.get("pool", slots) - 1, slots, dtype="int32"
        )[::-1]
    if "lengths" in values:
        values["lengths"][:] = chunk
        if slots > 1:
            values["lengths"][-1] = max(0, chunk - 1)
    if "active" in values:
        values["active"][:] = 1
        if slots > 1:
            values["active"][-1] = 0
    # Reset state is zero: code 127 and scale one.
    values["state"][:] = 127
    values["state_scales"][:] = 1.0
    requests = values["mapping"] if "mapping" in values else np.arange(slots)
    matrices = np.zeros((slots, heads, value, key), dtype=np.float64)
    decay_name = "g" if "g" in values else "log_decay"
    values[decay_name][:] = -np.abs(values[decay_name]) - 0.01
    values["beta"][:] = 1 / (1 + np.exp(-values["beta"]))
    lengths = (
        values["lengths"]
        if "lengths" in values
        else np.where(values["active"][:slots] != 0, chunk, 0)
    )
    expected = {
        name: value.copy() if name in {"state", "state_scales", "out"} else value
        for name, value in values.items()
    }
    for token in range(chunk):
        rows = np.arange(slots) * chunk + token
        live = token < lengths
        expected["out"][rows[~live]] = 0
        if not np.any(live):
            continue
        active_rows = rows[live]
        q = values["q"][active_rows].astype("float64")
        k = values["k"][active_rows].astype("float64")
        v = values["v"][active_rows].astype("float64")
        decay = np.exp(values[decay_name][active_rows])[:, :, None, None]
        m = matrices[live] * decay
        prediction = np.einsum("bhvk,bhk->bhv", m, k)
        delta = values["beta"][active_rows, :, None] * (v - prediction)
        m += delta[:, :, :, None] * k[:, :, None, :]
        expected["out"][active_rows] = np.einsum("bhvk,bhk->bhv", m, q)
        matrices[live] = m
    absmax = np.max(np.abs(matrices), axis=-1)
    scales = np.maximum(absmax, 1e-12) / 127.0
    codes = np.rint(matrices / scales[..., None]).clip(-127, 127)
    touched = lengths > 0
    expected["state"][requests[touched]] = (codes[touched] + 127).astype(np.uint8)
    expected["state_scales"][requests[touched]] = scales[touched]

    def compare_codes(actual, reference):
        np.testing.assert_array_less(
            np.abs(actual.astype("int16") - reference.astype("int16")), 2
        )

    return ValidationCase(values, expected, comparators={"state": compare_codes})


VALIDATIONS["gdn_mapped_recurrent_int8"] = int8_validation
VALIDATIONS["gdn_chunk_recurrent_int8"] = int8_validation


def chunk_recurrent_int8_validation(kind, p, signature):
    """Reference for the chunked prefill carry with quantized state."""
    import numpy as np
    from unittest.mock import patch

    from akas.validation import ValidationCase

    slots, chunk, heads, key, value = (
        p[name] for name in ("slots", "chunk", "heads", "key", "value")
    )
    base_signature = [
        dict(row, dtype="float32") if row["name"] == "state" else dict(row)
        for row in signature
        if row["name"] != "state_scales"
    ]
    scan_inputs = [
        dict(name=name, shape=(slots * chunk, heads, width), dtype="float32")
        for name, width in (("q", key), ("k", key), ("v", value))
    ] + [
        dict(name=name, shape=(slots * chunk, heads), dtype="float32")
        for name in ("g", "beta")
    ]
    scan_inputs.extend(
        row
        for row in base_signature
        if row["name"] in ("mapping", "lengths", "state", "out")
    )
    scan = validation("gdn_scan", p, scan_inputs)
    initial = scan.arguments["state"]

    def quantize(matrix):
        absmax = np.max(np.abs(matrix), axis=-1)
        scales = np.maximum(absmax, 1e-12) / 127.0
        codes = (np.rint(matrix / scales[..., None]).clip(-127, 127) + 127).astype(
            np.uint8
        )
        return codes, scales

    codes, scales = quantize(initial)
    dequantized = (codes.astype(np.float64) - 127.0) * scales[..., None]
    values = dict(scan.arguments)

    def sample(signature, *, seed=17):
        result = {row["name"]: values[row["name"]] for row in signature}
        if "state" in result:
            result["state"] = dequantized
        return result

    with patch("akas.validation.sample_arguments", sample):
        reference = validation("gdn_scan", p, scan_inputs)
    factors = _chunk_factor_reference(reference.arguments, p)
    values = {**reference.arguments, **factors}
    final_codes, final_scales = quantize(reference.expected["state"])
    arguments = {
        row["name"]: values[row["name"]]
        for row in signature
        if row["name"] != "state_scales"
    }
    arguments["state"] = codes
    arguments["state_scales"] = scales
    expected = {
        **arguments,
        "state": final_codes,
        "state_scales": final_scales,
        "out": reference.expected["out"],
    }

    def compare_codes(actual, expected):
        np.testing.assert_array_less(
            np.abs(actual.astype("int16") - expected.astype("int16")), 2
        )

    return ValidationCase(arguments, expected, comparators={"state": compare_codes})


VALIDATIONS["gdn_chunk_recurrent_int8"] = chunk_recurrent_int8_validation


def tiled_conv_validation(kind, p, signature):
    """The tiled prefill convolution shares the mapped convolution reference."""
    return validation("gdn_conv", p, signature)


VALIDATIONS["gdn_conv_tiled"] = tiled_conv_validation
