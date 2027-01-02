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


class DirectPlan:
    """Prepared HIP/default-stream launch when graph capture is unavailable.

    Calls are already ABI-bound by ExecutionPlan, so replay still avoids Python
    argument resolution. The provider executes each launch on its default stream.
    """

    def __init__(self, device, calls, resources):
        self.device = device
        self.calls = tuple(calls)
        self.resources = tuple(resources)

    def launch(self, readback=None):
        if self.calls is None:
            raise RuntimeError("prepared plan is closed")
        submit(self.device, self.calls)
        if readback is None:
            return None
        if isinstance(readback, (tuple, list)):
            return tuple(buffer.to_numpy() for buffer in readback)
        return readback.to_numpy()

    def close(self):
        self.calls = None
        self.resources = ()


def capture(device, calls, *, resources, queues=1, writes=None):
    if any(getattr(entry[1], "capturable", True) is False for entry in calls):
        raise ValueError("communication plan is not capturable")
    provider = device.info.get("provider", "cuda")
    if provider == "webgpu":
        return device.prepare_plan([(entry[0], entry[1]) for entry in calls])
    if provider == "hip":
        from tensor.providers.hip.graph import HipGraph

        if queues > 1 and hasattr(HipGraph, "from_calls"):
            return HipGraph.from_calls(
                device,
                tuple(entry[1] for entry in calls),
                writes,
                resources=resources,
                width=queues,
            )
        return HipGraph(device, lambda: submit(device, calls), resources=resources)
    from tensor.providers.cuda.graph import CudaGraph

    return CudaGraph(device, lambda: submit(device, calls), resources=resources)
