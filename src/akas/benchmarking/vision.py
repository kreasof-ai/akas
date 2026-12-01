"""Fixed-shape image model evaluation, separate from token-phase protocols."""

from time import perf_counter
import statistics

import numpy as np

from akas.benchmarking.workload import VISION_PROTOCOL


def validate(data):
    if data.get("protocol") != VISION_PROTOCOL or data.get("batch") != 1:
        raise ValueError("vision workloads currently require batch one")
    if data.get("resolution") != [640, 640]:
        raise ValueError("vision workload needs the released 640x640 geometry")
    cases = data.get("cases", [])
    if (
        not cases
        or len({row["id"] for row in cases}) != len(cases)
        or any(type(row.get("seed")) is not int for row in cases)
    ):
        raise ValueError("vision workload needs unique seeded image cases")
    if any(type(data.get(k)) is not int or data[k] < 1 for k in ("warmup", "repeats")):
        raise ValueError("vision workload needs positive warmup and repeat counts")
    if (data.get("rtol"), data.get("atol")) != (0.002, 0.002):
        raise ValueError("vision reference tolerance is fixed at 2e-3")
    return data


def images(data):
    h, w = data["resolution"]
    for case in data["cases"]:
        yield (
            case,
            np.random.default_rng(case["seed"])
            .uniform(-2, 2, (h, w, 3))
            .astype("float32"),
        )


def golden(predict, data):
    return {
        case["id"] + "." + name: value
        for case, image in images(data)
        for name, value in predict(image).items()
    }


def evaluate(predict, data, reference):
    rows = []
    for case, image in images(data):
        row = dict(case=case, status="ok", samples=[], checks={})
        try:
            for _ in range(data["warmup"]):
                predict(image)
            first = None
            expected = {
                name.removeprefix(case["id"] + "."): value
                for name, value in reference.items()
                if name.startswith(case["id"] + ".")
            }
            if not expected:
                raise ValueError("missing independent reference outputs")
            for _ in range(data["repeats"]):
                start = perf_counter()
                result = predict(image)
                row["samples"].append(
                    dict(milliseconds=(perf_counter() - start) * 1000)
                )
                if set(result) != set(expected):
                    raise ValueError("output names differ from upstream")
                for name, value in result.items():
                    ref = expected[name]
                    if (
                        value.shape != ref.shape
                        or not np.isfinite(value).all()
                        or not np.isfinite(ref).all()
                    ):
                        raise ValueError(
                            f"{name}: invalid output geometry or nonfinite values"
                        )
                    delta = value.astype("float64") - ref.astype("float64")
                    check = dict(
                        max_abs=float(np.max(np.abs(delta))),
                        rms=float(np.sqrt(np.mean(delta**2))),
                        deterministic=first is None
                        or bool(np.array_equal(value, first[name])),
                        close=bool(
                            np.allclose(
                                value, ref, rtol=data["rtol"], atol=data["atol"]
                            )
                        ),
                    )
                    existing = row["checks"].get(name)
                    if existing:
                        check = dict(
                            max_abs=max(check["max_abs"], existing["max_abs"]),
                            rms=max(check["rms"], existing["rms"]),
                            deterministic=check["deterministic"]
                            and existing["deterministic"],
                            close=check["close"] and existing["close"],
                        )
                    row["checks"][name] = check
                if first is None:
                    first = {name: value.copy() for name, value in result.items()}
            row["median_ms"] = statistics.median(
                s["milliseconds"] for s in row["samples"]
            )
            if not all(
                check["close"] and check["deterministic"]
                for check in row["checks"].values()
            ):
                row["status"] = "failed"
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
    return rows
