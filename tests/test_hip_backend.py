"""HIP backend registration, storage parity, and native smoke coverage."""

from collections import Counter
import os

import pytest

from akas.compilation.targets import graph_provider, resolve_target
from akas.kernels.registry import implementations
from akas.quantization import get


CODECS = (
    ("activations", "fp8", (3, 256), {}),
    ("activations", "q8", (3, 256), {}),
    ("activations", "q16", (3, 256), {}),
    ("kv", "fp8", (2, 3, 7, 64), {}),
    ("weights", "fp8", (3, 256), {}),
    ("weights", "ggml", (3, 256), {"encoding": 2}),
)


def test_hip_registrations_cover_every_webgpu_implementation_without_aliasing_it():
    choices = implementations()
    webgpu = Counter(item.identifier for item in choices if item.provider == "webgpu")
    hip_items = [item for item in choices if item.provider == "hip"]
    hip = Counter(item.identifier for item in hip_items)
    assert hip_items
    assert not webgpu - hip
    for item in hip_items:
        assert item.module_name.endswith(".hip")
        assert not item.factory.startswith("_webgpu_")


def test_hip_graph_contract_and_explicit_target():
    assert graph_provider("hip") == "webgpu"
    assert graph_provider("cuda") == "cuda"
    assert resolve_target("hip", "gfx1031") == "gfx1031"
    assert resolve_target("webgpu", "webgpu-portable-v1") == "webgpu-portable-v1"


@pytest.mark.parametrize("scope,name,shape,options", CODECS)
def test_hip_codec_storage_and_bindings_mirror_webgpu(scope, name, shape, options):
    format = get(scope, name)
    webgpu_storage = format.storage(shape, provider="webgpu", **options)
    hip_storage = format.storage(shape, provider="hip", **options)
    assert hip_storage == webgpu_storage
    binding = format.bind(shape, provider="hip", **options)
    assert binding.storage == hip_storage
    for capability in ("read", "read_tile"):
        assert capability in format.capabilities("hip")
        assert callable(binding.require(capability))


HIP = pytest.mark.skipif(
    os.environ.get("TENSOR_HIP") != "1" or not os.environ.get("TENSOR_HIPCC"),
    reason="set TENSOR_HIP=1 and TENSOR_HIPCC for native AMD HIP validation",
)


@HIP
def test_hip_multi_output_kernel_with_math_buffer_names_builds(tmp_path):
    import tensor as tx
    from tensor.artifacts.format import read_artifact

    from akas.compilation.selection import source

    target = "gfx1031"
    spec = source(
        "vision_qkv_rotary",
        dict(r=4, h=2, d=8),
        contract="reference",
        provider="hip",
        target=target,
    )
    source_path = tmp_path / "qkv_rotary.py"
    source_path.write_text(spec.render())
    artifact = tmp_path / "qkv_rotary.tbin"
    tx.build(source_path, artifact, provider="hip", target=target)
    manifest, _ = read_artifact(artifact)
    assert {row["name"] for row in manifest["arguments"]} == {
        "x",
        "sin",
        "cos",
        "q",
        "k",
        "v",
    }


@HIP
def test_hip_registered_kernel_builds_runs_and_measures(tmp_path):
    import numpy as np
    import tensor as tx
    from tensor.artifacts.format import read_artifact
    from tensor.compiler.tuning import measure

    from akas.compilation.selection import source
    from akas.ops.planning import validation

    target = "gfx1031"
    parameters = dict(r=4, c=128)
    spec = source(
        "swiglu",
        parameters,
        contract="reference",
        provider="hip",
        target=target,
    )
    source_path = tmp_path / "swiglu.py"
    source_path.write_text(spec.render())
    artifact = tmp_path / "swiglu.tbin"
    tx.build(source_path, artifact, provider="hip", target=target)
    manifest, _ = read_artifact(artifact)
    case = validation("swiglu", parameters, manifest["arguments"])
    with tx.Device(provider="hip") as device:
        kernel = device.load(artifact)
        buffers = {
            name: device.from_numpy(value) for name, value in case.arguments.items()
        }
        ordered = tuple(buffers[row["name"]] for row in manifest["arguments"])
        kernel.launch(*ordered)
        device.synchronize()
        np.testing.assert_allclose(
            buffers["out"].to_numpy(),
            case.expected["out"],
            rtol=case.rtol,
            atol=case.atol,
        )
        timing = measure(
            device,
            lambda: kernel.launch(*ordered),
            warmup=1,
            samples=2,
            repeats=2,
        )
        assert timing["metric"] == "completed_seconds"
        assert timing["median_seconds"] > 0
