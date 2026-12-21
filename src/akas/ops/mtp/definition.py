"""Contracts and implementation choices for mtp."""

from akas.kernels.spec import OutputABI
from akas.kernels.spec import Implementation
from akas.ops.mtp.validation import validation

OUTPUT_ARGUMENTS = {}
for _contract in ("reference", "packed", "packed-baseline", "bf16", "block-fp8"):
    OUTPUT_ARGUMENTS.setdefault(_contract, {}).update(
        {"mtp_join": OutputABI((-1,), ("out",)), "mtp_cast": OutputABI((-1,), ("out",))}
    )
VALIDATIONS = {name: validation for name in ("mtp_join", "mtp_cast")}
IMPLEMENTATIONS = (
    Implementation(
        "mtp_join", "akas.ops.mtp.kernel", "bf16", factory="mtp_join", name="mtp.cuda"
    ),
    Implementation(
        "mtp_cast", "akas.ops.mtp.kernel", "bf16", factory="mtp_cast", name="mtp.cuda"
    ),
    Implementation(
        "mtp_join",
        "akas.ops.mtp.kernel",
        "block-fp8",
        factory="mtp_join",
        name="mtp.cuda",
    ),
    Implementation(
        "mtp_cast",
        "akas.ops.mtp.kernel",
        "block-fp8",
        factory="mtp_cast",
        name="mtp.cuda",
    ),
    Implementation(
        "mtp_join",
        "akas.ops.mtp.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("dtype", "float16"),),
        factory="mtp_join",
        name="mtp.cuda",
    ),
    Implementation(
        "mtp_cast",
        "akas.ops.mtp.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("dtype", "float16"),),
        factory="mtp_cast",
        name="mtp.cuda",
    ),
)

IMPLEMENTATIONS += (
    Implementation("mtp_cast", "akas.ops.mtp.kernel", "reference", factory="mtp_cast"),
    Implementation(
        "mtp_cast",
        "akas.ops.mtp.kernel",
        "reference",
        provider="webgpu",
        defaults=(("dtype", "float32"),),
        factory="mtp_cast",
    ),
)


# HIP reuses the portable WebGPU implementation contracts. Registration keeps
# provider-specific routing and schedule identities while Tensor's shared SIMT
# lowering owns code generation.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {}


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        shared = SHARED_KERNELS.get(item.factory, item.factory)
        direct = HIP_DIRECT_KERNELS.get(item.factory)
        factory = f"_kernel_{shared}" if direct is None else direct
        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += _hip_implementations()
