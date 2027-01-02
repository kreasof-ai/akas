"""Contracts and implementation choices for normalization."""

from akas.kernels.spec import OutputABI
from dataclasses import replace
from akas.kernels.spec import Implementation
from akas.ops.normalization.validation import VALIDATIONS as VALIDATIONS
from akas.ops.normalization.validation import layer_norm_validation
from akas.ops.normalization.validation import projected_head_validation


def rms_norm(
    emit,
    x,
    weight,
    out,
    *,
    rows,
    width,
    epsilon,
    residual=None,
    input_name="x",
    label=None,
):
    parameters = dict(r=rows, c=width, eps=epsilon)
    if residual is None:
        bindings = {input_name: x, "w": weight, "out": out}
        kind = "rms"
    else:
        bindings = dict(x=x, residual=residual, w=weight, out=out)
        kind = "add_rms"
    emit(kind, parameters, label=label, **bindings)


def normalize(
    graph, x, weight, *, epsilon, name, residual=None, role="scratch", dtype="bfloat16"
):
    """Compose ordinary RMS or residual fusion with explicit buffer ownership."""
    rows, width = x.shape
    out = graph.buffer(name, (rows, width), dtype, role=role)
    parameters = dict(r=rows, c=width, eps=epsilon)
    if residual is None:
        graph("rms", parameters, residual=x, w=weight, out=out)
    else:
        if graph.contract == "block-fp8" and x.dtype == "bfloat16":
            parameters["input_dtype"] = x.dtype
        graph("add_rms", parameters, x=x, residual=residual, w=weight, out=out)
    return out


def fuse_residual_normalization(graph, *, batched=False):

    def storage(name):
        while graph.buffers[name].alias_of is not None:
            name = graph.buffers[name].alias_of
        return name

    def compatible(addition, normalization):
        if len(addition.arguments) != 3 or len(normalization.arguments) != 3:
            return False
        x, y, residual = (graph.buffers[name] for name in addition.arguments)
        source, weight, out = (graph.buffers[name] for name in normalization.arguments)
        if any(
            len(value.shape) != 1
            or value.dtype not in ("float32", "float16", "bfloat16")
            for value in (x, y, residual, source, weight, out)
        ):
            return False
        a, n = addition.parameters, normalization.parameters
        return (
            a.get("input_dtype", "float32") == x.dtype
            and a.get("other_dtype", x.dtype) == y.dtype
            and a.get("output_dtype", x.dtype) == residual.dtype
            and n.get("input_dtype", "float32") == source.dtype
            and n.get("weight_dtype", "float32") == weight.dtype
            and n.get("output_dtype", source.dtype) == out.dtype
        )

    result, index = ([], 0)
    while index < len(graph.calls):
        pair = graph.calls[index : index + 2]
        if len(pair) == 2:
            addition, normalization = pair
            if (
                graph.contract == "reference"
                and addition.kind == "add"
                and (normalization.kind == "rms")
                and (batched or addition.parameters.get("r") == 1)
                and addition.parameters.get("r", 1)
                == normalization.parameters.get("r", 1)
                and (len(addition.arguments) == len(normalization.arguments) == 3)
                and (addition.arguments[-1] == normalization.arguments[0])
                and (
                    storage(addition.arguments[-1])
                    not in {storage(name) for name in addition.arguments[:2]}
                )
                and (addition.parameters["c"] == normalization.parameters["c"])
                and compatible(addition, normalization)
            ):
                parameters = dict(normalization.parameters)
                typed = any(
                    graph.buffers[name].dtype != "float32"
                    for name in (*addition.arguments, *normalization.arguments)
                )
                if typed:
                    parameters.update(
                        input_dtype=graph.buffers[addition.arguments[0]].dtype,
                        mixed_dtype=graph.buffers[addition.arguments[1]].dtype,
                        residual_dtype=graph.buffers[addition.arguments[2]].dtype,
                        weight_dtype=graph.buffers[normalization.arguments[1]].dtype,
                        output_dtype=graph.buffers[normalization.arguments[2]].dtype,
                    )
                if batched or typed:
                    parameters.update(algorithm="serial-tree", stage_values=True)
                result.append(
                    replace(
                        normalization,
                        kind="add_rms",
                        parameters=parameters,
                        arguments=(*addition.arguments, *normalization.arguments[1:]),
                    )
                )
                index += 2
                continue
        result.append(graph.calls[index])
        index += 1
    graph.calls = result
    return graph


def bind_schedules(graph, settings, schedules, *, provider, target):
    if not settings.get("wave_tree"):
        return {}
    reductions = {}
    for call in graph.calls:
        if call.kind != "rms" or call.key in reductions:
            continue
        choice = schedules.select(
            "rms", call.parameters, provider=provider, target=target
        )
        if choice == {"implementation": "normalization.kernel"}:
            reductions[call.key] = "serial-tree"
        elif (
            choice
            == {"implementation": "normalization.webgpu.parallel-subgroup", "sg": False}
            and choice["sg"] is False
        ):
            reductions[call.key] = "parallel-tree"
    return {"reductions": reductions}


def _tree_shape(p):
    return (
        type(p["r"]) is int
        and type(p["c"]) is int
        and p["r"] > 0
        and p["c"] > 0
        and p["c"] % 64 == 0
        and p["r"] * p["c"] < 2**31
        and p["norm_algorithm"] in ("serial-tree", "parallel-tree")
    )


def _wave_call(graph, call, reductions=None):
    if (
        call.kind != "rms"
        or call.bindings
        or len(call.arguments) != 3
        or call.parameters.keys() != {"r", "c", "eps"}
    ):
        return call
    algorithm = "serial-tree" if reductions is None else reductions.get(call.key)
    p = dict(call.parameters, norm_algorithm=algorithm)
    if not _tree_shape(p):
        return call
    owners = [graph.storage_owner(n) for n in call.arguments]
    if len(set(owners)) != 3 or any(
        graph.buffers[n].role in ("state", "journal") for n in owners
    ):
        return call
    length = p["r"] * p["c"]
    for name, size in zip(call.arguments, (length, p["c"], length), strict=True):
        buf = graph.buffers[name]
        if buf.dtype != "float32" or buf.shape != (size,):
            return call
    return replace(call, kind="tree_rms", parameters=p)


def lower(graph, commit, settings, *, provider, target, reductions=None):
    """Reuse residual normalization for explicitly selected batched pipelines."""
    if "wave_tree" in settings:
        if (
            settings.keys() != {"wave_tree"}
            or settings["wave_tree"] is not True
            or provider != "hip"
            or target != "gfx1031"
            or graph.contract != "reference"
        ):
            raise ValueError("wave tree requires a gfx1031 HIP reference graph")
        graph.replace_calls(_wave_call(graph, c, reductions) for c in graph.calls)
        return graph, commit
    if set(settings) - {"fused_residual", "fused_staging"}:
        raise ValueError("unknown normalization policy")
    if type(settings.get("fused_residual", False)) is not bool:
        raise ValueError("residual normalization fusion must be a boolean")
    if type(settings.get("fused_staging", False)) is not bool:
        raise ValueError("normalization staging fusion must be a boolean")
    if settings.get("fused_residual"):
        if provider != "cuda" or graph.contract != "reference":
            raise ValueError(
                "batched residual normalization currently requires CUDA reference arithmetic"
            )
        graph = fuse_residual_normalization(graph, batched=True)
    if settings.get("fused_staging"):
        if provider != "cuda" or graph.contract != "reference":
            raise ValueError(
                "normalization staging fusion currently requires CUDA reference arithmetic"
            )
        from akas.compilation.storage import fuse_output_casts

        graph = fuse_output_casts(
            graph,
            {"rms": -1, "add_rms": -1},
            cast_kind="linear_half_input",
            dtype="float16",
        )
    return graph, commit


def search_policies(graph, commit, *, provider, target):
    if provider == "hip" and target == "gfx1031" and graph.contract == "reference":
        return (
            [{"wave_tree": True}]
            if any(_wave_call(graph, c) is not c for c in graph.calls)
            else []
        )
    if provider != "cuda" or graph.contract != "reference":
        return []
    from akas.graph import Graph

    candidate = fuse_residual_normalization(
        Graph.from_metadata(graph.metadata()), batched=True
    )
    if len(candidate.calls) >= len(graph.calls):
        return []
    if target == "sm_90a":
        return [
            {"fused_residual": True, "fused_staging": True},
            {"fused_residual": True},
        ]
    return [{"fused_residual": True}]


ROW_INDEPENDENT = ("rms",)
ROW_INDEPENDENT += ("affine_layer_norm",)
REWRITES = (fuse_residual_normalization,)
OUTPUT_ARGUMENTS = {"reference": {"rms": (-1,), "add_rms": (2, -1)}}
OUTPUT_ARGUMENTS["reference"]["tree_rms"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["reference"]["affine_layer_norm"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS.setdefault("bf16", {})["affine_layer_norm"] = OutputABI(
    (-1,), ("out",)
)
OUTPUT_ARGUMENTS.setdefault("block-fp8", {})["affine_layer_norm"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["affine_layer_norm"] = layer_norm_validation
for _contract in ("reference", "packed", "packed-baseline", "bf16", "block-fp8"):
    OUTPUT_ARGUMENTS.setdefault(_contract, {}).update(
        {"rms": OutputABI((-1,), ("out",))}
    )
for _contract in ("bf16", "block-fp8"):
    OUTPUT_ARGUMENTS[_contract]["add_rms"] = OutputABI((1, -1), ("residual", "out"))
for _contract in ("reference", "packed"):
    OUTPUT_ARGUMENTS[_contract]["add_rms"] = OutputABI((2, -1), ("residual", "out"))
IMPLEMENTATIONS = (
    Implementation(
        "tree_rms",
        "akas.ops.normalization.hip",
        "reference",
        provider="hip",
        targets=("gfx1031",),
        required=("r", "c", "eps", "norm_algorithm"),
        accepts=_tree_shape,
        factory="tree_rms",
        name="normalization.hip.tree_rms",
        space=(
            ("tree", ("shared", "shuffle", "permute")),
            ("row_reads", ("original", "retain", "prefetch")),
        ),
    ),
    Implementation(
        "qnorm",
        "akas.ops.normalization.kernel",
        "packed",
        priority=20,
        factory="qnorm",
        name="normalization.kernel",
    ),
    Implementation(
        "kvnorm",
        "akas.ops.normalization.kernel",
        "packed",
        priority=20,
        factory="kvnorm",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "packed",
        priority=20,
        defaults=(("flat", True), ("separate_residual", True)),
        factory="add_rms",
        name="normalization.kernel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "packed-baseline",
        defaults=(("flat", True),),
        factory="rms",
        name="normalization.kernel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "packed",
        priority=0,
        defaults=(("flat", True),),
        variant="fragment",
        factory="rms",
        name="normalization.kernel:fragment",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        defaults=(("flat", True),),
        variant="fragment",
        factory="rms",
        name="normalization.kernel:fragment",
    ),
    Implementation(
        "qnorm",
        "akas.ops.normalization.kernel",
        "packed",
        provider="webgpu",
        priority=20,
        factory="qnorm",
        name="normalization.kernel",
    ),
    Implementation(
        "kvnorm",
        "akas.ops.normalization.kernel",
        "packed",
        provider="webgpu",
        priority=20,
        factory="kvnorm",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "packed",
        provider="webgpu",
        priority=20,
        defaults=(("algorithm", "parallel-tree"),),
        variant="parallel",
        factory="add_rms",
        name="normalization.kernel:parallel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "packed",
        provider="webgpu",
        priority=20,
        defaults=(("algorithm", "parallel-tree"),),
        variant="parallel",
        accepts=lambda p: p.get("r", 1) == 1 or bool(p.get("parallel_rows")),
        factory="rms",
        name="normalization.kernel:parallel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "bf16",
        defaults=(
            ("zero_centered", True),
            ("round_inputs", True),
            ("input_name", "residual"),
            ("input_dtype", "bfloat16"),
            ("residual_dtype", "bfloat16"),
            ("output_dtype", "bfloat16"),
            ("weight_dtype", "bfloat16"),
        ),
        factory="rms",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "bf16",
        defaults=(
            ("zero_centered", True),
            ("round_inputs", True),
            ("input_name", "x"),
            ("input_dtype", "float32"),
            ("residual_dtype", "bfloat16"),
            ("output_dtype", "bfloat16"),
            ("weight_dtype", "bfloat16"),
        ),
        factory="add_rms",
        name="normalization.kernel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "block-fp8",
        defaults=(
            ("zero_centered", True),
            ("round_inputs", True),
            ("input_name", "residual"),
            ("input_dtype", "bfloat16"),
            ("residual_dtype", "bfloat16"),
            ("output_dtype", "bfloat16"),
            ("weight_dtype", "bfloat16"),
        ),
        factory="rms",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "block-fp8",
        space=(("threads", (256, 128, 64, 512)),),
        defaults=(
            ("zero_centered", True),
            ("round_inputs", True),
            ("input_name", "x"),
            ("input_dtype", "float32"),
            ("residual_dtype", "bfloat16"),
            ("output_dtype", "bfloat16"),
            ("weight_dtype", "bfloat16"),
        ),
        factory="add_rms",
        name="normalization.kernel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "reference",
        defaults=(("algorithm", "serial-tree"),),
        semantic_keys=("r", "c", "eps", "input_dtype", "weight_dtype", "output_dtype"),
        space=(
            ("algorithm", ("serial-tree", "fragment", "parallel-tree")),
            ("rows_per_block", (1, 4, 8, 16)),
            ("threads", (64, 128, 256)),
            ("min_blocks", (1, 2, 4, 8)),
            ("flat", (False, True)),
            ("stage_values", (False, True)),
        ),
        factory="rms",
        name="normalization.kernel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "reference",
        provider="webgpu",
        defaults=(("algorithm", "serial-tree"),),
        factory="rms",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "reference",
        defaults=(("flat", True), ("separate_residual", True)),
        semantic_keys=(
            "r",
            "c",
            "eps",
            "input_dtype",
            "mixed_dtype",
            "residual_dtype",
            "weight_dtype",
            "output_dtype",
        ),
        space=(
            ("algorithm", ("fragment", "serial-tree", "parallel-tree")),
            ("separate_residual", (True, False)),
            ("flat", (True, False)),
            ("rows_per_block", (1, 4, 8, 16)),
            ("threads", (64, 128, 256)),
            ("min_blocks", (1, 2, 4, 8)),
            ("stage_values", (False, True)),
        ),
        factory="add_rms",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "reference",
        provider="webgpu",
        defaults=(("algorithm", "parallel-tree"),),
        factory="add_rms",
        name="normalization.kernel",
    ),
    Implementation(
        "rms",
        "akas.ops.normalization.kernel",
        "bf16",
        provider="webgpu",
        defaults=(
            ("zero_centered", True),
            ("round_inputs", True),
            ("input_name", "residual"),
            ("input_dtype", "float16"),
            ("residual_dtype", "float16"),
            ("output_dtype", "float16"),
            ("weight_dtype", "float16"),
        ),
        factory="rms",
        name="normalization.kernel",
    ),
    Implementation(
        "add_rms",
        "akas.ops.normalization.kernel",
        "bf16",
        provider="webgpu",
        defaults=(
            ("zero_centered", True),
            ("round_inputs", True),
            ("input_name", "x"),
            ("input_dtype", "float32"),
            ("residual_dtype", "float16"),
            ("output_dtype", "float16"),
            ("weight_dtype", "float16"),
        ),
        factory="add_rms",
        name="normalization.kernel",
    ),
)

# The archived RX 6700 XT producer used parallel subgroup RMS for model-width
# rows. Keep it opt-in and independently qualify reduction reassociation.
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.normalization.kernel",
        "reference",
        provider="webgpu",
        priority=-1,
        defaults=(("algorithm", "parallel-tree"), ("sg", True)),
        space=(("sg", (True, False)),),
        factory=kind,
        semantic_keys=("r", "c", "eps"),
        accepts=lambda p: p["c"] >= 64 and p["c"] % 64 == 0,
        variant="parallel-subgroup",
        name="normalization.webgpu.parallel-subgroup",
    )
    for kind in ("rms", "add_rms")
)
IMPLEMENTATIONS += tuple(
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.kernel",
        "reference",
        provider=provider,
        factory="affine_layer_norm",
    )
    for provider in ("cuda", "webgpu")
)
IMPLEMENTATIONS += (
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.kernel",
        "bf16",
        provider="cuda",
        factory="affine_layer_norm",
        name="normalization.bf16.affine_layer_norm",
    ),
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.kernel",
        "block-fp8",
        provider="cuda",
        factory="affine_layer_norm",
        name="normalization.block_fp8.affine_layer_norm",
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.webgpu",
        "reference",
        provider="webgpu",
        priority=25,
        factory="affine_layer_norm",
        defaults=(("threads", 128),),
        space=(("threads", (128, 64, 32, 256)),),
        accepts=lambda p: p["c"] % 128 == 0,
        name="normalization.webgpu.affine_layer_norm",
    ),
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.webgpu",
        "reference",
        provider="webgpu",
        priority=25,
        factory="affine_layer_norm",
        defaults=(("threads", 64),),
        space=(("threads", (64, 32)),),
        accepts=lambda p: p["c"] % 64 == 0 and p["c"] % 128 != 0,
        name="normalization.webgpu.affine_layer_norm_64",
    ),
)

OUTPUT_ARGUMENTS["reference"]["post_add_rms"] = OutputABI((-2, -1), ("hidden", "out"))
IMPLEMENTATIONS += (
    Implementation(
        "post_add_rms",
        "akas.ops.normalization.cuda",
        "reference",
        factory="post_add_rms",
        accepts=lambda p: p["c"] % 32 == 0,
    ),
    Implementation(
        "post_add_rms",
        "akas.ops.normalization.webgpu",
        "reference",
        provider="webgpu",
        factory="post_add_rms",
        name="normalization.webgpu.post_add_rms",
        space=(("threads", (256, 128, 64, 32, 512, 1024)),),
        accepts=lambda p: p["c"] % min(256, p["c"]) == 0,
    ),
)

OUTPUT_ARGUMENTS["reference"]["projected_head_norm"] = OutputABI((-1,), ("out",))
VALIDATIONS["projected_head_norm"] = projected_head_validation
IMPLEMENTATIONS += (
    Implementation(
        "projected_head_norm",
        "akas.ops.normalization.kernel",
        "reference",
        factory="projected_head_norm",
    ),
    Implementation(
        "projected_head_norm",
        "akas.ops.normalization.webgpu",
        "reference",
        provider="webgpu",
        factory="projected_head_norm",
    ),
)


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
SHARED_KERNELS = {
    "affine_layer_norm": "simt_affine_layer_norm",
    "projected_head_norm": "simt_projected_head_norm",
}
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


IMPLEMENTATIONS += (
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.hip",
        "reference",
        provider="hip",
        priority=30,
        targets=("gfx1031",),
        factory="_kernel_affine_layer_norm",
        name="normalization.hip.affine_layer_norm_portable",
        defaults=(("threads", 32),),
        space=(("threads", (32, 64, 128, 256)),),
        accepts=lambda p: p["c"] % 32 == 0,
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.hip",
        "reference",
        provider="hip",
        priority=50,
        targets=("gfx1031",),
        factory="affine_layer_norm_avx2",
        name="normalization.hip.affine_layer_norm_avx2",
        accepts=lambda p: p["c"] == 192,
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.hip",
        "reference",
        provider="hip",
        priority=50,
        targets=("gfx1031",),
        factory="affine_layer_norm_avx2_wide",
        name="normalization.hip.affine_layer_norm_avx2_wide",
        accepts=lambda p: p["c"] == 256,
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "affine_layer_norm",
        "akas.ops.normalization.hip",
        "reference",
        provider="hip",
        priority=50,
        targets=("gfx1031",),
        factory="affine_layer_norm_avx2_384",
        name="normalization.hip.affine_layer_norm_avx2_384",
        accepts=lambda p: p["c"] == 384,
    ),
)

IMPLEMENTATIONS += _hip_implementations()
