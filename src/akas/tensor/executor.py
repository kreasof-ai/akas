"""Tensor ABI binding, ordered submission and provider-specific capture."""

from tensor.runtime.abi import BoundCall


def bind(device, kernel, arguments):
    if hasattr(kernel, "bind"):
        return kernel.bind(*arguments)
    # Tensor releases before the public binding API retain the ABI-1.3 path.
    values, symbols, launch = kernel._bind(arguments, {}, include_outputs=True)
    return BoundCall(device, kernel.manifest, values, symbols, launch, validated=True)


def submit(device, calls, *, before_launch=None, after_launch=None):
    for index, entry in enumerate(calls):
        if before_launch is not None:
            before_launch(index)
        if hasattr(entry[1], "submit"):
            entry[1].submit()
        elif getattr(entry[1], "executable", None) is not None:
            entry[1].launch()
        else:
            device._launch(entry[0], entry[1])
        if after_launch is not None:
            after_launch(entry)


def capture(device, calls, *, resources):
    if any(getattr(entry[1], "capturable", True) is False for entry in calls):
        raise ValueError("communication plan is not capturable")
    if device.info.get("provider", "cuda") == "webgpu":
        return device.prepare_plan([(entry[0], entry[1]) for entry in calls])
    from tensor.providers.cuda.graph import CudaGraph

    return CudaGraph(device, lambda: submit(device, calls), resources=resources)
