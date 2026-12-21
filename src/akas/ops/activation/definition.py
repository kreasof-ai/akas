"""Contracts and implementation choices for activation."""

from akas.kernels.spec import OutputABI
from akas.ops.activation.validation import validation, sigmoid_bias_validation
from akas.ops.activation.validation import column_activation_validation
from akas.ops.activation.validation import softcap_validation, split_softcap_validation
from akas.kernels.spec import Implementation

ROW_INDEPENDENT = ("swiglu",)
OUTPUT_ARGUMENTS = {"reference": {"swiglu": (-1,)}}
for _contract in ("reference", "packed", "packed-baseline", "bf16", "block-fp8"):
    OUTPUT_ARGUMENTS.setdefault(_contract, {}).update(
        {
            "swiglu": OutputABI((-1,), ("out",)),
            "swiglu_experts": OutputABI((-1,), ("out",)),
        }
    )
VALIDATIONS = {name: validation for name in ("swiglu", "swiglu_experts")}
for _kind in ("column_bias", "gelu", "gelu_bias", "silu", "softplus_bias"):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((-1,), ("out",))
    VALIDATIONS[_kind] = column_activation_validation
for _kind in ("column_bias", "gelu"):
    OUTPUT_ARGUMENTS.setdefault("bf16", {})[_kind] = OutputABI((-1,), ("out",))
    OUTPUT_ARGUMENTS.setdefault("block-fp8", {})[_kind] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS = (
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "packed-baseline",
        defaults=(("flat", True), ("input_names", ("x", "y"))),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "packed",
        defaults=(("flat", True), ("input_names", ("x", "y"))),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "reference",
        defaults=(("flat", True), ("input_names", ("x", "y"))),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "bf16",
        defaults=(
            ("packed", True),
            ("output_dtype", "bfloat16"),
            ("round_inputs", True),
        ),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "block-fp8",
        defaults=(("output_dtype", "bfloat16"), ("round_inputs", True)),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "packed-baseline",
        provider="webgpu",
        defaults=(("flat", True), ("input_names", ("x", "y"))),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "packed",
        provider="webgpu",
        defaults=(("flat", True), ("input_names", ("x", "y"))),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "reference",
        provider="webgpu",
        defaults=(("flat", True), ("input_names", ("x", "y"))),
        factory="swiglu",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu_experts",
        "akas.ops.activation.kernel",
        "block-fp8",
        defaults=(
            ("expert_rows", True),
            ("output_dtype", "bfloat16"),
            ("round_inputs", True),
        ),
        factory="swiglu_experts",
        name="activation.kernel",
    ),
    Implementation(
        "swiglu_experts",
        "akas.ops.activation.kernel",
        "bf16",
        defaults=(
            ("expert_rows", True),
            ("output_dtype", "bfloat16"),
            ("round_inputs", True),
        ),
        factory="swiglu_experts",
        name="activation.kernel:encoded-experts",
    ),
    Implementation(
        "swiglu",
        "akas.ops.activation.kernel",
        "bf16",
        provider="webgpu",
        defaults=(
            ("packed", True),
            ("output_dtype", "float16"),
            ("round_dtype", "float16"),
            ("round_inputs", True),
        ),
        factory="swiglu",
        name="activation.kernel",
    ),
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.activation.kernel",
        "reference",
        provider=provider,
        factory="column_activation",
    )
    for provider in ("cuda", "webgpu")
    for kind in ("column_bias", "gelu", "gelu_bias", "silu", "softplus_bias")
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.activation.kernel",
        "bf16",
        provider="cuda",
        factory="column_activation",
        name="activation.bf16." + kind,
    )
    for kind in ("column_bias", "gelu")
)
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.activation.kernel",
        "block-fp8",
        provider="cuda",
        factory="column_activation",
        name="activation.block_fp8." + kind,
    )
    for kind in ("column_bias", "gelu")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        "swiglu_experts",
        "akas.ops.activation.kernel",
        "reference",
        provider=provider,
        factory="swiglu_experts",
        defaults=(("expert_rows", True),),
    )
    for provider in ("cuda", "webgpu")
)


OUTPUT_ARGUMENTS["reference"]["sigmoid_bias"] = (-1,)
VALIDATIONS["sigmoid_bias"] = sigmoid_bias_validation
IMPLEMENTATIONS += tuple(
    Implementation(
        "sigmoid_bias",
        "akas.ops.activation.kernel",
        "reference",
        provider=provider,
        factory="sigmoid_bias",
        name="activation.sigmoid_bias",
    )
    for provider in ("cuda", "webgpu")
)

OUTPUT_ARGUMENTS["reference"]["sigmoid"] = OutputABI((-1,), ("out",))
VALIDATIONS["sigmoid"] = column_activation_validation
IMPLEMENTATIONS += (
    Implementation(
        "sigmoid",
        "akas.ops.activation.kernel",
        "reference",
        factory="sigmoid",
    ),
)


from akas.ops.activation.validation import gated_validation

ROW_INDEPENDENT += ("geglu", "head_gate")
for _kind in ("geglu", "head_gate"):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((-1,), ("out",))
    VALIDATIONS[_kind] = gated_validation
    IMPLEMENTATIONS += (
        Implementation(
            _kind,
            "akas.ops.activation.kernel",
            "reference",
            factory=_kind,
            name="activation." + _kind,
        ),
    )

OUTPUT_ARGUMENTS["reference"]["head_gate_half"] = OutputABI((-1,), ("out",))
VALIDATIONS["head_gate_half"] = gated_validation
ROW_INDEPENDENT += ("head_gate_half",)
IMPLEMENTATIONS += (
    Implementation(
        "head_gate_half",
        "akas.ops.activation.kernel",
        "reference",
        factory="head_gate_half",
        name="activation.head_gate_half",
    ),
)

OUTPUT_ARGUMENTS["reference"]["head_gate_bf16"] = OutputABI((-1,), ("out",))
VALIDATIONS["head_gate_bf16"] = gated_validation
ROW_INDEPENDENT += ("head_gate_bf16",)
IMPLEMENTATIONS += tuple(
    Implementation(
        "head_gate_bf16",
        "akas.ops.activation.kernel",
        "reference",
        provider=provider,
        factory="head_gate_bf16",
        name="activation.head_gate_bf16",
    )
    for provider in ("cuda", "webgpu")
)

IMPLEMENTATIONS += (
    Implementation(
        "head_gate",
        "akas.ops.activation.kernel",
        "reference",
        provider="webgpu",
        factory="head_gate",
        name="activation.webgpu.head_gate",
    ),
)

OUTPUT_ARGUMENTS["reference"]["capped_expert_activation_f32"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["capped_expert_activation_f32"] = softcap_validation
IMPLEMENTATIONS += (
    Implementation(
        "capped_expert_activation_f32",
        "akas.ops.activation.webgpu",
        "reference",
        provider="webgpu",
        factory="capped_expert_activation_f32",
    ),
)
OUTPUT_ARGUMENTS["reference"]["capped_expert_activation_split"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["capped_expert_activation_split"] = split_softcap_validation
IMPLEMENTATIONS += (
    Implementation(
        "capped_expert_activation_split",
        "akas.ops.activation.webgpu",
        "reference",
        provider="webgpu",
        factory="capped_expert_activation_split",
    ),
)

for _kind in ("capped_expert_activation", "logit_softcap"):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((-1,), ("out",))
    VALIDATIONS[_kind] = softcap_validation
    IMPLEMENTATIONS += tuple(
        Implementation(
            _kind,
            "akas.ops.activation.kernel",
            "reference",
            provider=provider,
            factory=_kind,
        )
        for provider in ("cuda", "webgpu")
    )


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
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
        if source not in ("kernel", "webgpu"):
            continue
        shared = (
            SHARED_KERNELS.get(item.factory, item.factory)
            if source == "webgpu"
            else item.factory
        )
        direct = HIP_DIRECT_KERNELS.get(item.factory) if source == "webgpu" else None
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
