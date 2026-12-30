"""Independent numerical and state qualification for q8."""


def validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    if kind == "pack_q8_scales":
        expected = {name: value.copy() for name, value in values.items()}
        if p.get("packed", True):
            scales = values["scales"].astype("float16")
            sums = values["sums"].astype("int32")
            expected["out"][:] = scales.view("uint16").astype("uint32") | (
                ((-8 * sums).astype("uint32") & 0xFFFF) << 16
            )
        else:
            expected["out"][:] = values["scales"].astype("float16")
        return ValidationCase(values, expected, rtol=0, atol=0)
    if kind == "dequantize_q8":
        packed = values["packed"].view("int8").reshape(-1, 32).astype("float32")
        expected = {name: value.copy() for name, value in values.items()}
        expected["out"][:] = (packed * values["scales"][:, None]).reshape(
            expected["out"].shape
        )
        return ValidationCase(values, expected, rtol=1e-6, atol=1e-6)
    if kind == "quantize_q8_residual":
        r, k = p.get("r", 1), p["k"]
        per_row = k // 32
        block_major = p.get("block_major", False)
        x = values["x"].reshape(r, per_row, 32)
        packed0 = values["packed0"].view("int8").reshape(r, per_row, 32)
        scales0 = values["scales0"].reshape(r, per_row)
        residual = np.empty_like(x, dtype="float32")
        for block in range(r * per_row):
            row = block % r if block_major else block // per_row
            within = block // r if block_major else block % per_row
            residual[row, within] = (
                x[row, within]
                - packed0[row, within].astype("float32") * scales0[row, within]
            )
        scales = np.maximum(
            np.max(np.abs(residual), axis=2) / np.float32(127),
            np.float32(1e-20),
        )
        quant = np.rint(residual / scales[:, :, None]).astype("int8")
        expected = {name: value.copy() for name, value in values.items()}
        expected["packed"][:] = quant.reshape(-1).view("uint32")
        expected["scales"][:] = scales.reshape(-1)
        expected["sums"][:] = quant.astype("int32").sum(axis=2).reshape(-1)
        fp16 = scales.astype("float16")
        sums = expected["sums"]
        expected["fp16_scales"][:] = fp16.reshape(-1)
        expected["packed_meta"][:] = fp16.view("uint16").astype("uint32").reshape(
            -1
        ) | (((-8 * sums).astype("uint32") & 0xFFFF) << 16)
        return ValidationCase(values, expected, rtol=2e-6, atol=1e-9)
    if kind == "quantize_q8_residual2":
        r, k = p.get("r", 1), p["k"]
        per_row = k // 32
        block_major = p.get("block_major", False)
        x = values["x"].reshape(r, per_row, 32)
        packed0 = values["packed0"].view("int8").reshape(r, per_row, 32)
        scales0 = values["scales0"].reshape(r, per_row)
        packed1 = values["packed1"].view("int8").reshape(r, per_row, 32)
        scales1 = values["scales1"].reshape(r, per_row)
        residual = np.empty_like(x, dtype="float32")
        for block in range(r * per_row):
            row = block % r if block_major else block // per_row
            within = block // r if block_major else block % per_row
            residual[row, within] = (
                x[row, within]
                - packed0[row, within].astype("float32") * scales0[row, within]
                - packed1[row, within].astype("float32") * scales1[row, within]
            )
        scales = np.maximum(
            np.max(np.abs(residual), axis=2) / np.float32(127),
            np.float32(1e-20),
        )
        quant = np.rint(residual / scales[:, :, None]).astype("int8")
        expected = {name: value.copy() for name, value in values.items()}
        expected["packed"][:] = quant.reshape(-1).view("uint32")
        expected["scales"][:] = scales.reshape(-1)
        expected["sums"][:] = quant.astype("int32").sum(axis=2).reshape(-1)
        fp16 = scales.astype("float16")
        sums = expected["sums"]
        expected["fp16_scales"][:] = fp16.reshape(-1)
        expected["packed_meta"][:] = fp16.view("uint16").astype("uint32").reshape(
            -1
        ) | (((-8 * sums).astype("uint32") & 0xFFFF) << 16)
        return ValidationCase(values, expected, rtol=2e-6, atol=1e-9)
    blocks = values["x"].reshape(-1, 32)
    blocks[0] = 0
    if len(blocks) > 1:
        blocks[1, :8] = [127, -127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]
    blocks = blocks.astype("float32")
    scales = np.maximum(
        np.max(np.abs(blocks), axis=1) / np.float32(127), np.float32(1e-20)
    )
    quant = np.rint(blocks / scales[:, None]).astype("int8")
    expected = {name: value.copy() for name, value in values.items()}
    if p.get("block_major"):
        rows = p.get("r", 1)
        per_row = p["k"] // 32
        quant = quant.reshape(rows, per_row, 32).transpose(1, 0, 2).reshape(-1, 32)
        scales = scales.reshape(rows, per_row).T.reshape(-1)
    name = "out" if "out" in expected else "packed"
    expected[name][:] = quant.reshape(-1).view("uint32")
    expected["scales"][:] = scales
    expected["sums"][:] = quant.astype("int32").sum(axis=1, dtype="int32")
    if kind == "quantize_q8_packed":
        fp16 = scales.astype("float16")
        sums = expected["sums"]
        expected["fp16_scales"][:] = fp16
        meta = "packed_meta" if "packed_meta" in expected else "packed_scales"
        expected[meta][:] = fp16.view("uint16").astype("uint32") | (
            ((-8 * sums).astype("uint32") & 0xFFFF) << 16
        )
    return ValidationCase(values, expected, rtol=2e-06, atol=1e-09)
