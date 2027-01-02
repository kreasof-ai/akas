"""Check candidate buffer contracts against every call in the model graph."""


def check_argument(case, name, actual):
    """Apply the same numerical and immutable-input checks to search and final artifacts."""
    import numpy as np

    expected = case.expected[name]
    if name in case.comparators:
        case.comparators[name](actual, expected)
    elif actual.dtype.kind in "biu" or (
        case.arguments[name] is expected
        or np.array_equal(case.arguments[name], expected)
    ):
        np.testing.assert_array_equal(actual, expected)
    elif actual.size > 4_194_304:
        flat_a = actual.reshape(-1)
        flat_e = expected.reshape(-1)
        for start in range(0, flat_a.size, 4_194_304):
            np.testing.assert_allclose(
                flat_a[start : start + 4_194_304],
                flat_e[start : start + 4_194_304],
                rtol=case.rtol,
                atol=case.atol,
                equal_nan=False,
            )
    else:
        np.testing.assert_allclose(
            actual, expected, rtol=case.rtol, atol=case.atol, equal_nan=False
        )


def kernel_bindings(graph, key, signature):
    """Reject schedules or algorithms that change the declared operation ABI."""
    for call in graph.calls:
        if call.key != key:
            continue
        if call.arguments:
            names = call.arguments
        else:
            if set(call.bindings) != {spec["name"] for spec in signature}:
                raise ValueError("candidate changes named operation bindings")
            names = [call.bindings[spec["name"]] for spec in signature]
        if len(names) != len(signature):
            raise ValueError("candidate changes operation argument count")
        for name, argument in zip(names, signature):
            spec = graph.buffers[name]
            if argument.get("kind", "buffer") != "buffer":
                raise ValueError("graph buffer cannot bind a scalar argument")
            if (
                tuple(argument["shape"]) != spec.shape
                or argument["dtype"] != spec.dtype
            ):
                raise ValueError(f"candidate changes storage contract for {name}")
