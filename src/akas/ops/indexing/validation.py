"""Independent numerical and state qualification for indexing."""


def validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    values["mapping"][:] = np.arange(p["rows"]) % p["pool"]
    if p["rows"] > 1:
        values["mapping"][-1] = -1
    expected = {name: value.copy() for name, value in values.items()}
    for request in values["mapping"]:
        if request >= 0:
            expected["state"][request] = 0
    return ValidationCase(values, expected, rtol=0, atol=0)


def feature_validation(kind, p, signature):
    import numpy as np
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    expected = dict(values)
    rows = p["r"]
    if kind == "select_token":
        expected["out"] = (
            values["x"]
            .reshape(rows, p["chunk"], p["c"])[:, p["index"]]
            .copy()
            .reshape(-1)
        )
    elif kind == "concatenate":
        expected["out"] = np.concatenate(
            [
                values["left"].reshape(rows, p["left"]),
                values["right"].reshape(rows, p["right"]),
            ],
            axis=1,
        ).reshape(-1)
        if p.get("output_dtype") == "bfloat16":
            from tensor.runtime.dtypes import decode_bfloat16, encode_bfloat16

            expected["out"] = decode_bfloat16(encode_bfloat16(expected["out"])).reshape(
                values["out"].shape
            )
    elif kind == "replace_token":
        out = values["x"].reshape(rows, p["chunk"]).copy()
        out[:, p["index"]] = values["token"]
        expected["out"] = out.reshape(-1)
    elif kind == "slice_columns":
        expected["out"] = values["x"].reshape(rows, p["c"])[
            :, p["start"] : p["start"] + p["width"]
        ]
    elif kind == "slice_rows":
        expected["out"] = values["x"].reshape(rows, p["c"])[
            p["start"] : p["start"] + p["count"]
        ]
    elif kind == "zeros":
        expected["out"] = np.zeros((rows, p["c"]), dtype="float32")
    else:
        raise ValueError("unknown feature indexing operation")
    return ValidationCase(values, expected, rtol=0, atol=0)


def interleave_validation(kind, p, signature):
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    r, c, factor = (p[key] for key in ("r", "c", "factor"))
    out = values["x"].reshape(r, c // factor, factor).transpose(0, 2, 1)
    return ValidationCase(
        values, {**values, "out": out.reshape(r * factor, c // factor)}
    )
