"""Contracts and implementation choices for linear."""

from akas.kernels.spec import OutputABI
from collections import Counter
from dataclasses import replace
from akas.kernels.spec import Implementation
from akas.ops.linear.validation import VALIDATIONS as VALIDATIONS

GEMV_ROW_CEILINGS = (31, 24, 8, 16, 25, 28, 32, 64)


def _projection_partitions(
    rows, depth, width, ceiling, minimum_groups, block_m, columns
):
    """Use legal K partitions to fill an underoccupied projection launch."""
    from math import isqrt

    if depth < 128 or depth % 128:
        raise ValueError("split projection requires whole block-128 partitions")
    blocks = depth // 128
    ceiling = min(ceiling, blocks)
    if minimum_groups is None:
        if blocks % ceiling:
            raise ValueError("split projection requires whole block-128 partitions")
        return ceiling
    if any(type(value) is not int or value < 1 for value in (block_m, columns)):
        raise ValueError("projection tile sizes must be positive integers")
    groups = ((rows + block_m - 1) // block_m) * ((width + columns - 1) // columns)
    required = (minimum_groups + groups - 1) // groups
    choices = sorted(
        {
            value
            for factor in range(1, isqrt(blocks) + 1)
            if blocks % factor == 0
            for value in (factor, blocks // factor)
            if value <= ceiling
        }
    )
    return next((value for value in choices if value >= required), choices[-1])


def floating_matmuls(graph, *, minimum_rows):
    """Bind contiguous F32 projections through canonical matrix views."""
    from math import prod
    from akas.graph import Call

    if type(minimum_rows) is not int or minimum_rows < 1:
        raise ValueError("projection minimum rows must be a positive integer")
    calls = []
    for index, call in enumerate(graph.calls):
        p = call.parameters
        if (
            call.kind != "linear"
            or p.get("r", 1) < minimum_rows
            or p.get("ggml")
            or "type" in p
            or p.get("weight_dtype", "float32") != "float32"
            or p.get("input_dtype", "float32") != "float32"
            or p.get("output_stride", p["o"]) != p["o"]
            or p.get("output_offset", 0)
        ):
            calls.append(call)
            continue
        if not call.bindings and len(call.arguments) != 3:
            calls.append(call)
            continue
        names = (
            dict(call.bindings)
            if call.bindings
            else dict(zip(("x", "w", "out"), call.arguments))
        )
        if set(names) != {"x", "w", "out"}:
            calls.append(call)
            continue
        shapes = {"x": (p["r"], p["k"]), "w": (p["o"], p["k"]), "out": (p["r"], p["o"])}
        if any(
            graph.buffers[names[key]].dtype != "float32"
            or prod(graph.buffers[names[key]].shape) != prod(shape)
            for key, shape in shapes.items()
        ):
            calls.append(call)
            continue
        views = {
            key: graph.view(
                f"pipeline.matmul.{index}.{key}", graph.buffers[names[key]], shape
            )
            for key, shape in shapes.items()
        }
        # Retain the established 32-lane FMA/reduction order of F32 projections.
        calls.append(
            Call(
                "matmul",
                dict(r=p["r"], k=p["k"], o=p["o"], dtype="float32", reduction_lanes=32),
                (),
                {key: view.name for key, view in views.items()},
                label=call.label,
            )
        )
    graph.calls = calls


def search_policies(graph, commit, *, provider, target):
    if graph.contract not in ("block-fp8", "reference") or provider != "cuda":
        return []
    floating = graph.contract == "reference" and any(
        call.kind == "linear"
        and call.parameters.get("r", 1) >= 9
        and call.parameters.get("weight_dtype", "float32") == "float32"
        and not call.parameters.get("ggml")
        and "type" not in call.parameters
        for call in graph.calls
    )
    has_fp8 = any(call.kind == "fp8_linear" for call in graph.calls)
    choices = (
        (
            [{"partitions": count, "minimum_rows": 9} for count in (1, 2, 4, 8)]
            if graph.contract == "reference"
            else [{"partitions": count} for count in (2, 4, 8)]
        )
        if has_fp8
        else []
    )
    if graph.contract == "reference" and any(
        call.kind == "fp8_linear" and 1 < call.parameters["r"] < 9
        for call in graph.calls
    ):
        choices.extend(
            {"partitions": count, "minimum_rows": 2} for count in (1, 2, 4, 8)
        )
        choices.extend(
            {"partitions": 8, "minimum_rows": 2, "minimum_split_groups": groups}
            for groups in (32, 64, 128)
        )
    if floating:
        choices.insert(0, {**(choices[0] if choices else {}), "floating_matmul": True})
    if target == "sm_90a" and has_fp8:
        if graph.contract == "reference":
            choices.insert(
                0,
                {
                    "stage_inputs": True,
                    "floating_matmul": True,
                    "partitions": 8,
                    "minimum_split_groups": 128,
                    "partition_maximum_rows": 4,
                    "minimum_rows": 1,
                    "columns": 128,
                    "block_m": 32,
                    "threads": 256,
                    "stages": 2,
                    "packed_copy": True,
                },
            )
        else:
            choices.append({"hopper": True, "partitions": 2})
    return choices


def lower(graph, commit, settings, *, provider, target):
    from akas.quantization import get

    allowed = {
        "partitions",
        "partition_maximum_rows",
        "columns",
        "block_m",
        "threads",
        "stages",
        "packed_copy",
        "hopper",
        "packed_gather",
        "mma_reduction",
        "mma_reorder",
        "async_mma",
        "packed_widen",
        "split_ffn",
        "split_ffn_min_rows",
        "stage_weights",
        "stage_inputs",
        "minimum_rows",
        "minimum_split_groups",
        "floating_matmul",
        "floating_matmul_minimum_rows",
    }
    if set(settings) - allowed:
        raise ValueError("unknown projection pipeline policy")
    if graph.contract == "reference":
        if type(settings.get("floating_matmul", False)) is not bool:
            raise ValueError("floating matmul policy must be a boolean")
        floating_minimum = settings.get("floating_matmul_minimum_rows", 9)
        if type(floating_minimum) is not int or floating_minimum < 1:
            raise ValueError("floating matmul minimum rows must be a positive integer")
        if settings.get("floating_matmul"):
            if provider != "cuda":
                raise ValueError("canonical floating matmul currently requires CUDA")
            _floating_matmuls(graph, minimum_rows=floating_minimum)
        if type(settings.get("split_ffn", False)) is not bool:
            raise ValueError("split FFN policy must be a boolean")
        minimum_rows = settings.get("split_ffn_min_rows", 2)
        if type(minimum_rows) is not int or minimum_rows < 2:
            raise ValueError("split FFN minimum rows must be an integer >= 2")
        if type(settings.get("stage_weights", False)) is not bool:
            raise ValueError("weight staging policy must be a boolean")
        if settings.get("stage_weights") and provider not in ("webgpu", "hip"):
            raise ValueError("floating weight staging currently requires WebGPU or HIP")
        if type(settings.get("stage_inputs", False)) is not bool:
            raise ValueError("input staging policy must be a boolean")
        if settings.get("split_ffn"):
            from akas.graph import Call

            calls = []
            for index, call in enumerate(graph.calls):
                p = call.parameters
                if call.kind != "ffn" or p["r"] < minimum_rows or not p.get("ggml"):
                    calls.append(call)
                    continue
                if call.bindings:
                    x, w, w2, out = (call.bindings[n] for n in ("x", "w", "w2", "out"))
                else:
                    x, w, w2, out = call.arguments
                gate = graph.buffer(
                    f"pipeline.gate.{index}", (p["r"] * p["o"],), "float32"
                )
                up = graph.buffer(f"pipeline.up.{index}", (p["r"] * p["o"],), "float32")
                calls += [
                    Call("linear", dict(p), (x, w, gate.name)),
                    Call("linear", dict(p), (x, w2, up.name)),
                    Call(
                        "swiglu",
                        dict(r=p["r"], c=p["o"]),
                        (gate.name, up.name, out),
                        label=call.label,
                    ),
                ]
            graph.calls = calls
        if settings.get("stage_weights"):
            from akas.graph import Call

            calls = []
            for index, call in enumerate(graph.calls):
                p = call.parameters
                if (
                    call.kind not in ("linear", "linear_add", "ffn")
                    or p["r"] < 128
                    or not p.get("ggml")
                    or p.get("q16")
                    or p.get("type") not in (2, 14)
                ):
                    calls.append(call)
                    continue
                if call.bindings:
                    raise ValueError(
                        "staged packed projections require positional bindings"
                    )
                arguments = list(call.arguments)
                for argument in (1, 2) if call.kind == "ffn" else (1,):
                    staged = graph.buffer(
                        f"pipeline.weight.{index}.{argument}",
                        (p["o"], p["k"]),
                        "float16",
                    )
                    flat = graph.view(staged.name + ".flat", staged, (p["o"] * p["k"],))
                    calls.append(
                        Call(
                            "dequantize_ggml",
                            dict(
                                r=p["o"],
                                k=p["k"],
                                type=p["type"],
                                output_dtype="float16",
                                **(
                                    dict(weight_layout=p["weight_layout"])
                                    if "weight_layout" in p
                                    else {}
                                ),
                            ),
                            (arguments[argument], staged.name),
                        )
                    )
                    arguments[argument] = flat.name
                parameters = {k: v for k, v in p.items() if k != "weight_layout"}
                calls.append(
                    replace(
                        call,
                        parameters={**parameters, "type": 1},
                        arguments=tuple(arguments),
                    )
                )
            graph.calls = calls
        if settings.get("stage_inputs"):
            from akas.graph import Call

            calls = []
            for index, call in enumerate(graph.calls):
                p = call.parameters
                native_mma = (
                    provider == "cuda"
                    and call.kind in ("linear", "ffn")
                    and p.get("optimized")
                    and p.get("weight_dtype") == "float16"
                    and p.get("r", 0) > max(GEMV_ROW_CEILINGS)
                    and p.get("algorithm", "auto") != "gemv"
                )
                if (
                    call.kind not in ("linear", "linear_add", "ffn")
                    or not (
                        native_mma or (provider == "webgpu" and p.get("half_accum"))
                    )
                    or p["r"] == 1
                ):
                    calls.append(call)
                    continue
                if call.bindings or p.get("input_dtype", "float32") != "float32":
                    raise ValueError(
                        "input staging requires positional F32 projections"
                    )
                name = f"pipeline.input.{p['r']}x{p['k']}"
                if name in graph.buffers:
                    staged = graph.buffers[name]
                else:
                    staged = graph.buffer(name, (p["r"] * p["k"],), "float16")
                calls.append(
                    Call(
                        "linear_half_input",
                        dict(r=p["r"], k=p["k"]),
                        (call.arguments[0], staged.name),
                    )
                )
                calls.append(
                    replace(
                        call,
                        parameters={**p, "input_dtype": "float16"},
                        arguments=(staged.name, *call.arguments[1:]),
                    )
                )
            graph.calls = calls
        settings = {
            name: value
            for name, value in settings.items()
            if name
            not in {
                "split_ffn",
                "split_ffn_min_rows",
                "stage_weights",
                "stage_inputs",
                "floating_matmul",
                "floating_matmul_minimum_rows",
            }
        }
        if not settings:
            return graph, commit
    if set(settings) & {
        "split_ffn",
        "split_ffn_min_rows",
        "stage_weights",
        "stage_inputs",
        "floating_matmul",
        "floating_matmul_minimum_rows",
    }:
        raise ValueError("prefill projection policies require the floating contract")
    if graph.contract not in ("block-fp8", "reference"):
        return (graph, commit)
    if provider != "cuda":
        raise ValueError("native FP8 projection pipelines require CUDA")
    if settings.get("hopper") and target != "sm_90a":
        raise ValueError("Hopper projection policy requires an sm_90a target")
    partitions = settings.get("partitions", 1)
    if type(partitions) is not int or partitions < 1:
        raise ValueError("projection partitions must be positive")
    minimum_rows = settings.get("minimum_rows", 1)
    if type(minimum_rows) is not int or minimum_rows < 1:
        raise ValueError("projection minimum rows must be a positive integer")
    minimum_groups = settings.get("minimum_split_groups")
    if minimum_groups is not None and (
        type(minimum_groups) is not int or minimum_groups < 1
    ):
        raise ValueError("projection minimum split groups must be a positive integer")
    maximum_rows = settings.get("partition_maximum_rows")
    if maximum_rows is not None and (type(maximum_rows) is not int or maximum_rows < 1):
        raise ValueError("projection partition maximum rows must be a positive integer")
    recorder = graph.record_pass()
    quantized, valid = ({}, set())
    from akas.ops.planning import graph_outputs

    def base(name):
        while graph.buffers[name].alias_of is not None:
            name = graph.buffers[name].alias_of
        return name

    def invalidate(call):
        written = graph_outputs(call, contract=graph.contract)
        if written is None:
            valid.clear()
        else:
            roots = {base(name) for name in written}
            valid.difference_update(key for key in tuple(valid) if key[0] in roots)

    calls = []
    for index, call in enumerate(graph.calls):
        if call.kind != "fp8_linear" or call.parameters["r"] < minimum_rows:
            calls.append(call)
            invalidate(call)
            continue
        if call.arguments:
            names = dict(zip(("x", "w", "scales", "out"), call.arguments))
        else:
            names = dict(call.bindings)
        p = call.parameters
        count, depth, width = (p["r"], p["k"], p["o"])
        row_settings = (
            {**settings, "columns": 32, "block_m": 16, "threads": 128}
            if maximum_rows is not None and count == 1
            else settings
        )
        parts = (
            1
            if maximum_rows is not None and count > maximum_rows
            else _projection_partitions(
                count,
                depth,
                width,
                partitions,
                minimum_groups,
                row_settings.get("block_m", 16),
                row_settings.get("columns", 64),
            )
        )
        if "activation_scales" not in names:
            source = names["x"]
            spec = graph.buffers[source]
            key = (base(source), spec.shape, spec.dtype)
            if key not in quantized:
                storage = get("activations", "fp8").storage(
                    graph.buffers[source].shape, provider=provider
                )
                bits = graph.buffer(
                    f"pipeline.{source}.bits",
                    storage.values.shape,
                    storage.values.dtype,
                )
                scales = graph.buffer(
                    f"pipeline.{source}.scales",
                    storage.metadata[0].shape,
                    storage.metadata[0].dtype,
                )
                quantized[key] = (bits, scales)
            bits, scales = quantized[key]
            if key not in valid:
                recorder(
                    "quantize",
                    dict(r=count, k=depth, input_dtype=graph.buffers[source].dtype),
                    x=graph.buffers[source],
                    out=bits,
                    scales=scales,
                )
                calls.extend(recorder.take_calls())
                valid.add(key)
            names.update(x=bits.name, activation_scales=scales.name)
        original = graph.buffers[names["out"]]
        partial = (
            original
            if parts == 1
            else graph.buffer(
                f"pipeline.partial.{index}", (count, parts, width), "float32"
            )
        )
        parameters = {
            **p,
            "partitions": parts,
            "columns": 64,
            "block_m": 16,
            "threads": 128,
            "stages": 1,
            "packed_copy": False,
            **{
                name: value
                for name, value in row_settings.items()
                if name
                not in (
                    "minimum_rows",
                    "minimum_split_groups",
                    "partition_maximum_rows",
                )
            },
        }
        parameters["partitions"] = parts
        recorder(
            "projection_partial",
            parameters,
            **{
                name: graph.buffers[value]
                for name, value in {**names, "out": partial.name}.items()
            },
            label=call.label if parts == 1 else None,
        )
        if parts > 1:
            recorder(
                "projection_merge",
                dict(r=count, o=width, partitions=parts),
                partial=partial,
                out=original,
                label=call.label,
            )
        calls.extend(recorder.take_calls())
        invalidate(call)
    graph.calls = calls
    return (graph, commit)


def project(graph, x, weight, *, width, name, role="scratch"):
    """Declare dense projection scratch from the selected operation geometry."""
    from akas.ops.linear.definition import schedule
    from akas.quantization.weights import Weight

    if isinstance(weight, Weight):
        rows, depth = x.shape
        columns, expected_depth = weight.shape
        if depth != expected_depth:
            raise ValueError("projection input depth differs from its encoded weight")
        out = graph.buffer(name, (rows, columns), "float32", role=role)
        graph(
            "quantized_projection",
            dict(
                r=rows,
                k=depth,
                o=columns,
                input_dtype=x.dtype,
                weight_parts=weight.parts,
            ),
            x,
            *weight.buffers,
            out,
        )
        return out

    rows, depth = x.shape
    columns, expected_depth = weight.shape
    if depth != expected_depth:
        raise ValueError("projection input depth differs from its weight")
    out = graph.buffer(name, (rows, columns), "float32", role=role)
    parameters = schedule(rows, depth, columns, width)
    partial = (
        out.view((rows, 1, columns))
        if parameters["parts"] == 1
        else graph.buffer(
            name + ".parts", (rows, parameters["parts"], columns), "float32"
        )
    )
    graph("split_linear", parameters, x, weight, partial)
    if parameters["parts"] > 1:
        graph("split_merge", parameters, partial, out)
    return out


def linear(emit, x, weight, out, *, rows, scales=None, activation_scales=None):
    columns, depth = weight.shape
    parameters = dict(r=rows, k=depth, o=columns)
    bindings = dict(x=x, w=weight, out=out)
    if scales is not None:
        bindings["scales"] = scales
        if activation_scales is not None:
            bindings["activation_scales"] = activation_scales
    elif activation_scales is not None:
        raise ValueError("activation scales require FP8 weight scales")
    emit("bf16_linear" if scales is None else "fp8_linear", parameters, **bindings)


def packed_linear(emit, inputs, weight, out, *, rows, shape, quantization, tile):
    columns, depth = shape
    parameters = dict(r=rows, k=depth, o=columns, type=quantization, **tile)
    arguments = inputs("linear", parameters)
    emit("linear", parameters, *arguments, weight, out)


def split_linear(emit, device, x, weight, out, *, rows, parameters, scratch, views):
    """Emit split/merge calls, retaining a borrowed view for singleton splits."""
    if parameters["parts"] == 1:
        scratch = out.view((rows, 1, weight.shape[0]))
        views.append(scratch)
    emit("split_linear", parameters, x, weight, scratch)
    if parameters["parts"] > 1:
        emit("split_merge", parameters, scratch, out)


def fuse_residual_projection(graph):
    """Join packed decode projection and its private residual addition."""
    uses = Counter(
        (
            name
            for call in graph.calls
            for name in (*call.arguments, *call.bindings.values())
        )
    )
    aliases = {value.alias_of for value in graph.buffers.values() if value.alias_of}
    result, index = ([], 0)
    while index < len(graph.calls):
        pair = graph.calls[index : index + 2]
        if len(pair) == 2:
            projection, addition = pair
            p = projection.parameters
            if (
                projection.kind == "linear"
                and addition.kind == "add"
                and p.get("ggml")
                and (p["r"] == 1)
                and (len(projection.arguments) == len(addition.arguments) == 3)
                and (addition.parameters == dict(r=1, c=p["o"]))
            ):
                temporary = projection.arguments[-1]
                if (
                    temporary in addition.arguments[:2]
                    and uses[temporary] == 2
                    and (temporary not in aliases)
                    and (graph.buffers[temporary].role == "scratch")
                ):
                    residual = (
                        addition.arguments[1]
                        if addition.arguments[0] == temporary
                        else addition.arguments[0]
                    )
                    result.append(
                        replace(
                            projection,
                            kind="linear_add",
                            arguments=(
                                *projection.arguments[:2],
                                residual,
                                addition.arguments[-1],
                            ),
                            label=addition.label,
                        )
                    )
                    index += 2
                    continue
        result.append(graph.calls[index])
        index += 1
    graph.calls = result
    used = {
        name for call in result for name in (*call.arguments, *call.bindings.values())
    }
    graph.buffers = {
        name: spec
        for name, spec in graph.buffers.items()
        if spec.role != "scratch" or name in used or name in aliases
    }
    return graph


def fuse_projections(plan):
    """Fuse private paired projections into the established FFN operation.

    Decode with one row keeps separate projections: the established FP16 GEMV
    route is faster there. Partitioned or externally consumed intermediates
    keep their original calls. The runtime recomposes this same graph.
    """
    from collections import Counter
    from dataclasses import replace

    uses = Counter(
        (
            name
            for call in plan.calls
            for name in (*call.arguments, *call.bindings.values())
        )
    )
    aliases = {value.alias_of for value in plan.buffers.values() if value.alias_of}
    result, index = ([], 0)
    while index < len(plan.calls):
        calls = plan.calls[index : index + 3]
        if len(calls) == 3:
            gate, up, activation = calls
            p = gate.parameters
            if (
                (gate.kind, up.kind, activation.kind) == ("linear", "linear", "swiglu")
                and p == up.parameters
                and p.get("optimized")
                and (p["r"] > 1 or (p.get("ggml") and p.get("type") not in (0, 1)))
                and (not p.get("exact_rows", False))
                and (not p.get("matrix_output"))
                and (p.get("output_offset", 0) == 0)
                and (p.get("output_stride", p["o"]) == p["o"])
                and (
                    len(gate.arguments)
                    == len(up.arguments)
                    == len(activation.arguments)
                    == 3
                )
                and (gate.arguments[0] == up.arguments[0])
                and (activation.arguments[:2] == (gate.arguments[2], up.arguments[2]))
                and (activation.parameters == dict(r=p["r"], c=p["o"]))
                and (uses[gate.arguments[2]] == uses[up.arguments[2]] == 2)
                and all(
                    (
                        plan.buffers[name].role == "scratch" and name not in aliases
                        for name in (gate.arguments[2], up.arguments[2])
                    )
                )
            ):
                result.append(
                    replace(
                        gate,
                        kind="ffn",
                        arguments=(
                            gate.arguments[0],
                            gate.arguments[1],
                            up.arguments[1],
                            activation.arguments[2],
                        ),
                        label=activation.label,
                    )
                )
                index += 3
                continue
        result.append(plan.calls[index])
        index += 1
    plan.calls = result
    used = {
        name for call in result for name in (*call.arguments, *call.bindings.values())
    }
    plan.buffers = {
        name: spec
        for name, spec in plan.buffers.items()
        if spec.role != "scratch" or name in used or name in aliases
    }
    return plan


def schedule(rows, k, o, width):
    m = 64 if rows >= 128 else 32 if rows >= 32 and o > width else 16
    return dict(
        r=rows, k=k, o=o, m=m, n=64, bk=128, parts=8 if o == width and k > width else 1
    )


REWRITES = (fuse_projections, fuse_residual_projection)
ROW_INDEPENDENT = ("linear",)
OUTPUT_ARGUMENTS = {"reference": {"linear": (-1,), "ffn": (-1,), "linear_add": (-1,)}}
OUTPUT_ARGUMENTS["reference"]["matmul"] = OutputABI((-1,), ("out",))

OUTPUT_ARGUMENTS["reference"]["linear_half_input"] = OutputABI((-1,), ("out",))

for _contract in ("reference", "packed", "packed-baseline", "bf16", "block-fp8"):
    OUTPUT_ARGUMENTS.setdefault(_contract, {}).update(
        {
            "linear": OutputABI((-1,), ("out",)),
            "gemv": OutputABI((-1,), ("out",)),
            "ffn": OutputABI((-1,), ("out",)),
            "linear_add": OutputABI((-1,), ("out",)),
            "bf16_linear": OutputABI((-1,), ("out",)),
            "fp8_linear": OutputABI((-1,), ("out",)),
            "fp8_swiglu": OutputABI((-1,), ("out",)),
            "split_linear": OutputABI((-1,), ("out",)),
            "split_merge": OutputABI((-1,), ("out",)),
            "projection_partial": OutputABI((-1,), ("out",)),
            "projection_merge": OutputABI((-1,), ("out",)),
        }
    )
IMPLEMENTATIONS = (
    Implementation(
        "linear_half_input",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        factory="half_input",
        name="linear.webgpu.half_input",
    ),
    Implementation(
        "fp8_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="decode",
        priority=20,
        defaults=(("block_m", 16), ("columns", 64), ("threads", 128)),
        accepts=lambda p: p.get("r", 1) > 8,
        factory="fp8_inline",
        name="linear.cuda.block_fp8",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "packed",
        priority=20,
        space=(
            ("threads", (64, 128, 256)),
            ("unroll", (1, 2, 4, 8)),
            ("f16_values", (4, 8, 16)),
        ),
        factory="linear",
        name="linear.cuda.packed",
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.cuda",
        "packed",
        priority=20,
        factory="linear_add",
        name="linear.cuda.packed",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.cuda",
        "packed",
        priority=20,
        factory="ffn",
        name="linear.cuda.packed",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.kernel",
        "packed-baseline",
        factory="packed_linear",
        name="linear.cuda.packed_baseline",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.kernel",
        "packed",
        priority=0,
        factory="packed_linear",
        name="linear.cuda.packed_baseline",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        factory="packed_linear",
        name="linear.cuda.packed_baseline",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="kernel_linear",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="ffn",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "linear_q16",
        "akas.ops.linear.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="linear_q16",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "ffn_q16",
        "akas.ops.linear.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="ffn_q16",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="linear_add",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "linear_q8",
        "akas.ops.linear.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        accepts=lambda p: p.get("r", 1) == 1 and p["k"] % 128 == 0,
        factory="linear_q8",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "bf16",
        space=(
            ("m", (16, 32, 64)),
            ("n", (64, 128)),
            ("bk", (128, 64, 256)),
            ("stages", (2, 1, 3)),
        ),
        semantic_keys=("r", "k", "o"),
        factory="linear_bf16",
        name="linear.cuda.bf16_batch",
    ),
    Implementation(
        "gemv",
        "akas.ops.linear.cuda",
        "bf16",
        space=(("columns", (16, 8, 32)),),
        semantic_keys=("r", "k", "o"),
        factory="gemv_linear_bf16",
        name="linear.cuda.bf16_batch",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        # One live accumulator per row per lane. Leave register space for
        # reductions and address calculation; large prefills require tiling.
        accepts=lambda p: p["r"] <= 128 or p.get("decode_head", False),
        factory="gemv_native_bf16",
        name="linear.cuda.decode",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="decode",
        priority=5,
        accepts=lambda p: p["r"] <= 4 and p["k"] % 256 == 0 and p["o"] >= 128,
        space=(("vector", (4, 8)), ("threads", (128, 256, 64))),
        factory="vector_gemv_bf16",
        name="linear.cuda.decode:vector-bf16",
    ),
    Implementation(
        "fp8_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="decode",
        factory="native_fp8",
        name="linear.cuda.decode",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="prefill",
        priority=30,
        accepts=lambda p: not p.get("decode_head"),
        factory="native_bf16",
        name="linear.cuda.block_fp8",
    ),
    Implementation(
        "fp8_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="prefill",
        priority=0,
        accepts=lambda p: (
            p["r"] % 128 == 0
            and p["o"] % 128 == 0
            and p["k"] % 128 == 0
            and not p.get("top")
        ),
        factory="aligned_fp8",
        space=(("tile", ((128, 64, 2), (64, 128, 2), (128, 64, 3), (64, 64, 3))),),
        name="linear.cuda.aligned_fp8",
    ),
    Implementation(
        "fp8_swiglu",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="prefill",
        factory="fp8_swiglu",
        space=(
            (
                "tile",
                (
                    (64, 64, 128),
                    (128, 32, 128),
                    (64, 64, 256),
                    (128, 64, 256),
                    (64, 32, 128),
                ),
            ),
        ),
        name="linear.cuda.fp8_swiglu",
    ),
    Implementation(
        "fp8_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="prefill",
        accepts=lambda p: not p.get("bf16_output"),
        defaults=(
            ("columns", 64),
            ("block_m", 16),
            ("threads", 128),
            ("packed_copy", True),
            ("stages", 2),
        ),
        space=(
            ("block_m", (64, 128, 32, 16)),
            ("columns", (128, 64, 32)),
            ("threads", (128, 256)),
            ("stages", (2, 1, 3)),
            ("packed_copy", (True, False)),
        ),
        factory="fp8_prequantized",
        name="linear.cuda.block_fp8",
    ),
    Implementation(
        "split_linear",
        "akas.ops.linear.cuda",
        "bf16",
        space=(
            ("m", (16, 32, 64, 128, 256)),
            ("n", (64, 128, 256)),
            ("bk", (32, 64, 128, 256)),
            ("threads", (128, 256)),
        ),
        semantic_keys=("r", "k", "o", "parts"),
        factory="partial",
        name="linear.cuda.split",
    ),
    Implementation(
        "split_merge",
        "akas.ops.linear.cuda",
        "bf16",
        factory="split",
        name="linear.cuda.split",
    ),
    Implementation(
        "split_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        space=(
            ("m", (16, 32, 64, 128, 256)),
            ("n", (64, 128, 256)),
            ("bk", (32, 64, 128, 256)),
            ("threads", (128, 256)),
        ),
        semantic_keys=("r", "k", "o", "parts"),
        factory="partial",
        name="linear.cuda.block_fp8_split",
    ),
    Implementation(
        "split_merge",
        "akas.ops.linear.cuda",
        "block-fp8",
        factory="split",
        name="linear.cuda.block_fp8_split_merge",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.kernel",
        "reference",
        space=(("threads", (32, 64, 128, 256)),),
        accepts=lambda p: not p.get("ggml", False),
        factory="linear",
        name="linear.reference",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.kernel",
        "reference",
        provider="webgpu",
        space=(("threads", (32, 64, 128, 256)),),
        accepts=lambda p: not p.get("ggml", False),
        factory="linear",
        name="linear.reference",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=20,
        space=(("threads", (32, 64, 128, 256)),),
        accepts=lambda p: not p.get("ggml", False),
        factory="linear",
        name="linear.webgpu.reference",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        priority=30,
        space=(
            ("minimum_mma_groups", (32, 0, 64, 128, 256)),
            ("maximum_gemv_rows", GEMV_ROW_CEILINGS),
            ("block_m", (32, 16, 64)),
            ("block_n", (64, 32, 128)),
            ("block_k", (32, 64, 128)),
            ("stages", (2, 1, 3)),
            ("threads", (128, 256)),
        ),
        accepts=lambda p: (
            not p.get("ggml", False)
            and p.get("optimized", False)
            and (p["k"] % 32 == 0)
        ),
        factory="floating_linear",
        name="linear.cuda.floating",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.cuda",
        "reference",
        priority=30,
        space=(
            ("minimum_mma_groups", (32, 0, 64, 128, 256)),
            ("maximum_gemv_rows", GEMV_ROW_CEILINGS),
            ("block_m", (32, 16, 64)),
            ("block_n", (64, 32, 128)),
            ("block_k", (32, 64, 128)),
            ("stages", (2, 1, 3)),
            ("threads", (128, 256)),
        ),
        accepts=lambda p: (
            not p.get("ggml", False)
            and p.get("optimized", False)
            and (p["k"] % 32 == 0)
        ),
        factory="floating_ffn",
        name="linear.cuda.floating",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=30,
        space=(
            ("minimum_mma_groups", (0, 64, 128, 256, 512, 1024)),
            ("schedule", ("register", "outer")),
            ("outer_shared_dtype", ("float16", "float32")),
        ),
        accepts=lambda p: (
            not p.get("ggml", False)
            and p.get("optimized", False)
            and (p["k"] % 32 == 0)
        ),
        factory="floating_linear",
        name="linear.webgpu.floating",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=30,
        space=(
            ("minimum_mma_groups", (0, 64, 128, 256, 512, 1024)),
            ("schedule", ("register", "outer")),
            ("outer_shared_dtype", ("float16", "float32")),
        ),
        accepts=lambda p: (
            not p.get("ggml", False)
            and p.get("optimized", False)
            and (p["k"] % 32 == 0)
        ),
        factory="floating_ffn",
        name="linear.webgpu.floating",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        priority=40,
        space=(
            ("threads", (64, 128, 256)),
            ("unroll", (1, 2, 4, 8)),
            ("f16_values", (4, 8, 16)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: p.get("ggml", False) and p["r"] == 1,
        factory="linear",
        name="linear.cuda.packed",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.cuda",
        "reference",
        priority=40,
        space=(
            ("threads", (64, 128, 256)),
            ("unroll", (1, 2, 4, 8)),
            ("f16_values", (4, 8, 16)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: p.get("ggml", False) and p["r"] == 1,
        factory="ffn",
        name="linear.cuda.packed",
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.cuda",
        "reference",
        priority=40,
        space=(
            ("threads", (64, 128, 256)),
            ("unroll", (1, 2, 4, 8)),
            ("f16_values", (4, 8, 16)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: p.get("ggml", False) and p["r"] == 1,
        factory="linear_add",
        name="linear.cuda.packed",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        priority=40,
        defaults=(("block_m", 32), ("block_n", 64), ("block_k", 32), ("stages", 2)),
        space=(
            ("block_m", (32, 16, 64, 128)),
            ("block_n", (64, 32, 128, 256)),
            ("block_k", (32, 64, 128)),
            ("stages", (2, 1, 3)),
            ("threads", (128, 256)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        variant="prefill",
        accepts=lambda p: p.get("ggml", False) and p["r"] > 1,
        factory="linear",
        name="linear.cuda.packed:prefill",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.cuda",
        "reference",
        priority=40,
        defaults=(("block_m", 32), ("block_n", 64), ("block_k", 32), ("stages", 2)),
        space=(
            ("block_m", (32, 16, 64, 128)),
            ("block_n", (64, 32, 128, 256)),
            ("block_k", (32, 64, 128)),
            ("stages", (2, 1, 3)),
            ("threads", (128, 256)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        variant="prefill",
        accepts=lambda p: p.get("ggml", False) and p["r"] > 1,
        factory="ffn",
        name="linear.cuda.packed:prefill",
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.cuda",
        "reference",
        priority=40,
        defaults=(("block_m", 32), ("block_n", 64), ("block_k", 32), ("stages", 2)),
        space=(
            ("block_m", (32, 16, 64, 128)),
            ("block_n", (64, 32, 128, 256)),
            ("block_k", (32, 64, 128)),
            ("stages", (2, 1, 3)),
            ("threads", (128, 256)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        variant="prefill",
        accepts=lambda p: p.get("ggml", False) and p["r"] > 1,
        factory="linear_add",
        name="linear.cuda.packed:prefill",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        accepts=lambda p: (
            p.get("ggml", False)
            and (p["r"] != 1 or p["type"] not in (2, 12, 14))
            and p.get("type") != 0
        ),
        factory="kernel_linear",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        accepts=lambda p: (
            p.get("ggml", False)
            and (p["r"] != 1 or p["type"] not in (2, 12, 14))
            and p.get("type") != 0
        ),
        factory="ffn",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        accepts=lambda p: (
            p.get("ggml", False)
            and (p["r"] != 1 or p["type"] not in (2, 12, 14))
            and p.get("type") != 0
        ),
        factory="linear_add",
        name="linear.webgpu.packed",
    ),
    Implementation(
        "linear",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        space=(
            ("sg", (False, True)),
            ("gemv_threads", (128, 64, 256)),
            ("gemv_lanes", (16, 32)),
            ("gemv_unroll", (1, 2, 4, 8)),
            ("gemv_chains", (1, 2, 4)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        variant="quantized-decode",
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] == 1 and (p["type"] in (2, 14))
        ),
        factory="kernel_linear",
        name="linear.webgpu.packed:quantized-decode",
    ),
    Implementation(
        "ffn",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        space=(
            ("sg", (False, True)),
            ("gemv_threads", (128, 64, 256)),
            ("gemv_lanes", (16, 32)),
            ("gemv_unroll", (1, 2, 4, 8)),
            ("gemv_chains", (1, 2, 4)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        variant="quantized-decode",
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] == 1 and (p["type"] in (2, 14))
        ),
        factory="ffn",
        name="linear.webgpu.packed:quantized-decode",
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        space=(
            ("sg", (False, True)),
            ("gemv_threads", (128, 64, 256)),
            ("gemv_lanes", (16, 32)),
            ("gemv_unroll", (1, 2, 4, 8)),
            ("gemv_chains", (1, 2, 4)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        variant="quantized-decode",
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] == 1 and (p["type"] in (2, 14))
        ),
        factory="linear_add",
        name="linear.webgpu.packed:quantized-decode",
    ),
    Implementation(
        "projection_partial",
        "akas.ops.linear.cuda",
        "block-fp8",
        space=(
            ("columns", (64, 32, 128)),
            ("block_m", (16, 32, 64, 128)),
            ("threads", (128, 256)),
            ("stages", (1, 2, 3)),
            ("packed_copy", (False, True)),
            ("combined_scales", (False, True)),
            ("min_blocks", (1, 2, 3, 4)),
            ("tma", (False, True)),
        ),
        semantic_keys=("r", "k", "o", "partitions"),
        factory="fp8_prequantized",
        name="linear.pipeline",
    ),
    Implementation(
        "projection_merge",
        "akas.ops.linear.cuda",
        "block-fp8",
        factory="fp8",
        name="linear.pipeline",
    ),
    Implementation(
        "projection_partial",
        "akas.ops.linear.cuda",
        "block-fp8",
        priority=20,
        targets=("sm_90a",),
        space=(
            ("columns", (64, 128)),
            ("block_m", (16, 32, 64)),
            ("threads", (128, 256)),
            ("stages", (1, 2, 3)),
        ),
        semantic_keys=("r", "k", "o", "partitions"),
        accepts=lambda p: p.get("hopper", False),
        factory="hopper_gemm_partial",
        name="linear.hardware.hopper.projection",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="decode",
        priority=20,
        variant="large-batch",
        accepts=lambda p: p.get("r", 1) > 8 and p["k"] % 64 == 0,
        factory="native_bf16",
        name="linear.cuda.block_fp8:large-batch",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="decode",
        priority=1,
        variant="tiled-decode",
        semantic_keys=("r", "k", "o"),
        space=(
            ("m", (16, 32, 64, 128, 256)),
            ("n", (32, 64, 128)),
            ("depth", (32, 64, 128)),
            ("stages", (1, 2, 3)),
            ("threads", (128, 256)),
        ),
        factory="native_bf16_tiled",
        name="linear.cuda.block_fp8:tiled-decode",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="prefill",
        priority=1,
        variant="tiled-prefill",
        semantic_keys=("r", "k", "o"),
        space=(
            ("m", (16, 32, 64, 128, 256)),
            ("n", (32, 64, 128)),
            ("depth", (32, 64, 128)),
            ("stages", (1, 2, 3)),
            ("threads", (128, 256)),
        ),
        factory="native_bf16_tiled",
        name="linear.cuda.block_fp8:tiled-prefill",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        priority=0,
        targets=("sm_120", "sm_121"),
        accepts=lambda p: p["r"] >= 16 and p["k"] % 128 == 0 and p["o"] >= 32,
        space=(
            (
                "tile",
                (
                    (64, 64, 64),
                    (64, 128, 64),
                    (128, 64, 64),
                    (128, 128, 64),
                    (32, 64, 128),
                    (16, 32, 128),
                ),
            ),
            ("stages", (3, 2, 1)),
            ("threads", (128, 256)),
        ),
        factory="streamed_bf16",
        name="linear.cuda.block_fp8:streamed",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        targets=("sm_89",),
        phase="prefill",
        priority=0,
        accepts=lambda p: (
            p["r"] >= 128
            and p["r"] % 128 == 0
            and p["o"] % 128 == 0
            and p["k"] % 64 == 0
        ),
        space=(
            ("tile", ((128, 128, 32), (128, 64, 64), (64, 128, 64))),
            ("stages", (3, 2)),
        ),
        factory="streamed_bf16",
        name="linear.cuda.block_fp8:ada-streamed",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="decode",
        priority=0,
        accepts=lambda p: p["k"] % 2048 == 0 and p["o"] <= 32,
        space=(("threads", (128, 64, 256)), ("vector", (8, 4))),
        factory="skinny_bf16",
        name="linear.cuda.decode:skinny-bf16",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "block-fp8",
        phase="prefill",
        priority=20,
        required=("decode_head",),
        variant="large-head",
        accepts=lambda p: (
            p.get("decode_head") and p.get("r", 1) > 8 and (p["k"] % 64 == 0)
        ),
        factory="native_bf16",
        name="linear.cuda.block_fp8:large-head",
    ),
)


IMPLEMENTATIONS += tuple(
    Implementation(
        "quantized_linear",
        f"akas.ops.linear.{provider}",
        "quantized",
        factory="quantized",
        provider=provider,
        required=("r", "k", "o"),
    )
    for provider in ("cuda", "webgpu")
)
OUTPUT_ARGUMENTS["quantized"] = {"quantized_linear": OutputABI((-1,), ("out",))}

OUTPUT_ARGUMENTS["reference"]["quantized_linear"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "quantized_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="quantized",
        name="linear.cuda.channel_fp8",
        required=("r", "k", "o"),
        accepts=lambda p: (
            p.get("weight_format") == "fp8"
            and p.get("weight_options", {}).get("scale_layout", "block")
            in ("channel", "block")
        ),
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "linear_half_input",
        "akas.ops.linear.cuda",
        "reference",
        factory="half_input",
        name="linear.cuda.half_input",
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "quantized_projection",
        "akas.ops.linear.cuda",
        "*",
        priority=20,
        accepts=lambda p: (
            len(p.get("weight_parts", ())) and p["weight_parts"][0]["format"] == "nf12"
        ),
        defaults=(("block_m", 16), ("block_n", 64), ("block_k", 32)),
        space=(("block_m", (16, 32)), ("block_n", (32, 64)), ("block_k", (32, 64))),
        semantic_keys=("r", "k", "o", "input_dtype", "weight_parts"),
        factory="nf12_projection",
        name="linear.cuda.nf12",
    ),
)

IMPLEMENTATIONS += tuple(
    Implementation(
        "quantized_projection",
        f"akas.ops.linear.{provider}",
        "*",
        factory="projection",
        provider=provider,
        accepts=lambda p, provider=provider, tiled=tiled: (
            (p["r"] > 1) == tiled
            and (p.get("input_dtype", "bfloat16") != "bfloat16" or provider == "cuda")
        ),
        defaults=tuple(
            zip(
                ("block_m", "block_n", "block_k"),
                (32, 64, 32) if provider == "cuda" else (16, 32, 32),
            )
        )
        if tiled
        else (),
        space=(("block_m", (16, 32)), ("block_n", (32, 64)), ("block_k", (32, 64)))
        if tiled and provider == "cuda"
        else (("block_k", (32, 64)),)
        if tiled
        else (),
        semantic_keys=("r", "k", "o", "input_dtype", "weight_parts"),
        variant="prefill" if tiled else "decode",
    )
    for provider in ("cuda", "webgpu")
    for tiled in (False, True)
)

IMPLEMENTATIONS += (
    Implementation(
        "quantized_projection",
        "akas.ops.linear.cuda",
        "*",
        factory="projection",
        name="linear.cuda.projection:wide-prefill",
        priority=9,
        accepts=lambda p: p["r"] > 1,
        defaults=(
            ("block_m", 64),
            ("block_n", 128),
            ("block_k", 64),
            ("threads", 128),
            ("stages", 2),
        ),
        space=(
            ("block_m", (32, 64, 128)),
            ("block_n", (64, 128, 256)),
            ("block_k", (32, 64, 128)),
            ("threads", (128, 256)),
            ("stages", (2, 1, 3)),
        ),
        semantic_keys=("r", "k", "o", "input_dtype", "weight_parts"),
    ),
)


def _q8_warp_projection(p):
    parts = p.get("weight_parts", ())
    return (
        p["r"] == 1
        and p["k"] % 32 == 0
        and p.get("input_dtype") == "bfloat16"
        and len(parts) == 1
        and parts[0]["format"] == "ggml"
        and parts[0]["options"]
        in (
            {"encoding": 8},
            {"encoding": 8, "layout": "planar"},
        )
        and not (parts[0].get("row_order") or parts[0].get("column_order"))
    )


IMPLEMENTATIONS += (
    Implementation(
        "quantized_projection",
        "akas.ops.linear.cuda",
        "*",
        factory="warp_projection",
        priority=9,
        accepts=_q8_warp_projection,
        defaults=(("threads", 128),),
        space=(("threads", (128, 64, 256)),),
        semantic_keys=("r", "k", "o", "input_dtype", "weight_parts"),
    ),
    Implementation(
        "quantized_projection",
        "akas.ops.linear.cuda",
        "*",
        factory="warp_word_projection",
        priority=8,
        targets=("sm_89",),
        accepts=lambda p: (
            _q8_warp_projection(p)
            and p["k"] % 128 == 0
            and p["weight_parts"][0]["options"].get("layout") == "planar"
        ),
        defaults=(("threads", 128), ("strided", True)),
        space=(("threads", (128, 64, 256)), ("strided", (True, False))),
        semantic_keys=("r", "k", "o", "input_dtype", "weight_parts"),
    ),
    Implementation(
        "quantized_projection",
        "akas.ops.linear.cuda",
        "*",
        factory="warp_word_projection_mlp",
        priority=8,
        targets=("sm_89",),
        accepts=lambda p: (
            _q8_warp_projection(p)
            and p["k"] % 128 == 0
            and p["weight_parts"][0]["options"].get("layout") == "planar"
        ),
        defaults=(("threads", 128), ("strided", True), ("unroll", 2)),
        space=(
            ("threads", (128, 64, 256)),
            ("strided", (True, False)),
            ("unroll", (1, 2, 4)),
        ),
        semantic_keys=("r", "k", "o", "input_dtype", "weight_parts"),
    ),
)
# Packed prefill previously exposed only the register schedule to automatic
# search. Keep that incumbent and independently qualify staged weight reuse.
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=44,
        factory="signed_q8_matrix",
        space=(("q8_blocks", (2, 4, 1)), ("q8_layout", (0, 1, 2))),
        accepts=lambda p: (
            p.get("signed_q8_input", False)
            and p.get("ggml", False)
            and p["r"] > 1
            and p["type"] == 8
            and p["k"] % 64 == 0
        ),
        name="linear.webgpu.packed:q8-signed-matrix",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=44,
        factory="signed_q8_vector",
        space=(("lanes", (16, 8, 32)), ("threads", (128, 256, 64))),
        accepts=lambda p: (
            p.get("signed_q8_input", False)
            and p.get("ggml", False)
            and p["r"] == 1
            and p["type"] == 8
            and p["k"] % 128 == 0
        ),
        name="linear.webgpu.packed:q8-signed-vector",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=42,
        factory="vector_q8",
        space=(("lanes", (16, 8, 32)), ("threads", (128, 256, 64))),
        accepts=lambda p: (
            p.get("vector_q8_webgpu", False)
            and p.get("ggml", False)
            and p["r"] == 1
            and p["type"] == 8
            and p["k"] % 128 == 0
        ),
        name="linear.webgpu.packed:q8-vector",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=39,
        factory="outer_prefill",
        defaults=(("outer_rows", 32),),
        space=(("outer_rows", (32, 64, 16)),),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] > 1 and p["type"] in (1, 2, 14)
        ),
        variant="outer-prefill",
        name="linear.webgpu.packed:outer-prefill",
    )
    for kind in ("linear", "ffn")
)

OUTPUT_ARGUMENTS["*"] = {"quantized_projection": OutputABI((-1,), ("out",))}


IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=43,
        factory="integer_prefill",
        defaults=(("integer_layout", 0), ("integer_k", 32)),
        space=(("integer_layout", tuple(range(5))), ("integer_k", (32, 64, 128))),
        semantic_keys=("r", "k", "o", "type", "ggml", "q16"),
        accepts=lambda p: (
            p.get("ggml", False)
            and p.get("q16", False)
            and p["r"] > 1
            and p["type"] in (2, 8)
        ),
        name="linear.webgpu.two_component",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=43,
        factory="half_prefill",
        defaults=(
            ("half_layout", 0),
            ("half_pad", 1),
            ("half_native", True),
            ("half_k", 16),
        ),
        space=(
            ("half_layout", (0, 1, 2, 3, 4, 5, 6, 7)),
            ("half_pad", (1, 0)),
            ("half_native", (True, False)),
            ("half_k", (16, 32, 64)),
        ),
        semantic_keys=("r", "k", "o", "type", "ggml", "half_accum"),
        accepts=lambda p: (
            p.get("ggml", False)
            and p.get("half_accum", False)
            and p["r"] > 1
            and p["type"] in (1, 2, 8, 12, 13, 14)
        ),
        name="linear.webgpu.short_half",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=38,
        factory="blocked_prefill",
        defaults=(("outer_layout", 0),),
        space=(("outer_layout", tuple(range(9))),),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] > 1 and p["type"] in (1, 2, 14)
        ),
        variant="blocked-prefill",
        name="linear.webgpu.packed:blocked-prefill",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=39,
        factory="vector_decode",
        defaults=(("decode_layout", 0),),
        space=(("decode_layout", tuple(range(8)) + (19,)),),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] == 1 and p["type"] in (2, 12, 14)
        ),
        variant="vector-decode",
        name="linear.webgpu.packed:vector-decode",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=37,
        factory="branched_prefill",
        defaults=(("outer_layout", 0),),
        space=(("outer_layout", tuple(range(9))),),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] > 1 and p["type"] in (1, 2, 14)
        ),
        variant="branch-prefill",
        name="linear.webgpu.packed:branch-prefill",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=37,
        factory="archived_decode",
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: p.get("ggml", False) and p["r"] == 1 and p["type"] in (2, 14),
        variant="archived-decode",
        name="linear.webgpu.packed:archived-decode",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=36,
        factory="padded_prefill",
        defaults=(("shared_layout", 0),),
        space=(("shared_layout", (0, 1, 2, 3)),),
        semantic_keys=("r", "k", "o", "type", "ggml"),
        accepts=lambda p: (
            p.get("ggml", False) and p["r"] >= 128 and p["type"] in (1, 2, 14)
        ),
        variant="padded-prefill",
        name="linear.webgpu.packed:padded-prefill",
    )
    for kind in ("linear", "ffn", "linear_add")
)

IMPLEMENTATIONS += (
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="floating_warp",
        name="linear.cuda.floating_warp",
        priority=25,
        defaults=(("threads", 128),),
        space=(("threads", (128, 256)),),
        accepts=lambda p: (
            "type" not in p and p.get("weight_dtype", "float32") == "float32"
        ),
    ),
    Implementation(
        "matmul",
        "akas.ops.linear.cuda",
        "reference",
        factory="matmul",
        name="linear.cuda.canonical_matmul",
        accepts=lambda p: p.get("dtype", "float32") == "float32",
        semantic_keys=("r", "k", "o", "dtype", "reduction_lanes"),
        space=(
            ("block_m", (8, 16, 32, 64)),
            ("block_n", (8, 16, 32, 64)),
            ("block_k", (128, 64, 32)),
            ("threads", (128, 256)),
            ("stages", (2, 1, 3)),
            ("orientation", ("activation", "weight")),
        ),
    ),
)


# Independent columns expose small F32 projections to more workgroups. CUDA
# retains its established warp specialization until this alternative is timed.
IMPLEMENTATIONS += tuple(
    Implementation(
        "linear",
        "akas.ops.linear.kernel",
        "reference",
        provider=provider,
        factory="column_projection",
        name=f"linear.{provider}.column_projection",
        priority=30 if provider == "webgpu" else -10,
        defaults=(("threads", 256),),
        space=(("threads", (32, 64, 128, 256)),),
        accepts=lambda p: (
            p["r"] == 1
            and p["k"] >= 128
            and p["o"] <= 256
            and not p.get("ggml", False)
            and "type" not in p
            and p.get("weight_dtype", "float32") == "float32"
        ),
    )
    for provider in ("cuda", "webgpu")
)

IMPLEMENTATIONS += (
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="q8_linear",
        name="linear.cuda.q8",
        priority=45,
        accepts=lambda p: (
            p.get("vector_q8", False)
            and p.get("ggml", False)
            and p.get("type") == 8
            and p["r"] == 1
            and p["k"] % 256 == 0
        ),
        space=(("threads", (128, 256)), ("unroll", (4, 2, 8))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="short_packed_linear",
        name="linear.cuda.short_packed",
        space=(
            ("short_rows", (32, 16)),
            ("short_columns", (64, 32)),
            ("short_k", (128, 256)),
            ("short_threads", (128, 256)),
        ),
        priority=46,
        targets=("sm_89",),
        accepts=lambda p: (
            p.get("short_packed", False)
            and p.get("ggml", False)
            and 1 < p["r"] <= 64
            and p["k"] % 512 == 0
            and p.get("type") in (2, 8, 12, 14, 30)
        ),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="tiled_packed_linear",
        name="linear.cuda.tiled_packed",
        priority=47,
        targets=("sm_89",),
        accepts=lambda p: (
            p.get("tiled_packed", False)
            and p.get("ggml", False)
            and p["r"] >= 128
            and p["k"] % 512 == 0
            and p.get("type") in (2, 8, 12, 14, 30)
        ),
        space=(
            ("tile_m", (128, 64, 256)),
            ("tile_n", (64, 128)),
            ("tile_k", (64, 128)),
            ("tile_stages", (1, 2)),
            ("tile_threads", (256, 128)),
        ),
    ),
)


OUTPUT_ARGUMENTS["reference"]["geglu_linear"] = OutputABI((-1,), ("out",))
ROW_INDEPENDENT += ("geglu_linear",)
IMPLEMENTATIONS += (
    Implementation(
        "geglu_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="packed_geglu",
        name="linear.cuda.packed_geglu",
        targets=("sm_89",),
        accepts=lambda p: (
            p.get("ggml")
            and p["r"] >= 128
            and p["k"] % 128 == 0
            and p.get("type") in (8, 12, 14, 30)
        ),
        space=(("tile_m", (256, 128)), ("tile_n", (64, 128))),
    ),
)

# Larger paired Q4_0 tiles reuse decoded coefficients across more prefill rows.
IMPLEMENTATIONS += (
    Implementation(
        "ffn",
        "akas.ops.linear.cuda",
        "reference",
        factory="tiled_packed_ffn",
        name="linear.cuda.tiled_packed_ffn",
        priority=47,
        targets=("sm_89",),
        accepts=lambda p: (
            p.get("tiled_packed", False)
            and p.get("ggml", False)
            and p["r"] >= 32
            and p["k"] % 128 == 0
            and p.get("type") == 2
        ),
        space=(
            ("tile_m", (128, 64, 256, 32)),
            ("tile_n", (64, 32)),
            ("tile_k", (64, 128, 256)),
            ("tile_stages", (1, 2)),
            ("tile_threads", (256, 128)),
        ),
    ),
)


OUTPUT_ARGUMENTS["reference"]["q4_q8_linear"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "q4_q8_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="q4_q8_projection",
        name="linear.cuda.q4_q8",
        targets=("sm_89",),
        space=(("block_m", (64, 128)), ("block_n", (64, 32)), ("threads", (128, 256))),
    ),
)


OUTPUT_ARGUMENTS["reference"]["q4_q8_ffn"] = OutputABI((-2, -1), ("out", "out_scales"))
IMPLEMENTATIONS += (
    Implementation(
        "q4_q8_ffn",
        "akas.ops.linear.cuda",
        "reference",
        factory="q4_q8_ffn",
        name="linear.cuda.q4_q8_ffn",
        targets=("sm_89",),
        space=(("block_m", (64, 128)), ("block_n", (64, 32)), ("threads", (128, 256))),
    ),
)

# The same block-scaled projection is usable by floating inference graphs.
IMPLEMENTATIONS += (
    Implementation(
        "fp8_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="fp8_inline",
        name="linear.cuda.fp8:reference",
        defaults=(("block_m", 16), ("columns", 64)),
        space=(
            ("block_m", (16, 32, 64)),
            ("columns", (64, 32, 128)),
            ("threads", (128, 256)),
        ),
    ),
    Implementation(
        "fp8_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="native_fp8",
        name="linear.cuda.fp8-gemv:reference",
        priority=20,
        accepts=lambda p: p["r"] <= 8,
        space=(("columns", (2, 4, 8, 16)), ("threads", (64, 128, 256))),
    ),
)

# A promoted operand preserves every FP8 code while allowing full FP32 tensor
# core accumulation on targets whose FP8 accumulator has lower precision.
IMPLEMENTATIONS = tuple(
    replace(item, space=(*item.space, ("mma_dtype", ("float8_e4m3fn", "float16"))))
    if item.module_name == "akas.ops.linear.cuda"
    and item.factory in ("fp8_inline", "fp8_prequantized")
    else item
    for item in IMPLEMENTATIONS
)

# Both graph contracts lower to the same prequantized projection ABI.
IMPLEMENTATIONS += tuple(
    replace(item, contract="reference", name=item.identifier + ":reference")
    for item in IMPLEMENTATIONS
    if item.contract == "block-fp8"
    and item.kind in ("projection_partial", "projection_merge")
)

from dataclasses import replace as _with_algorithm_choice

IMPLEMENTATIONS = tuple(
    replace(item, space=(*item.space, ("mma_orientation", ("activation", "weight"))))
    if item.module_name == "akas.ops.linear.cuda"
    and item.factory in ("fp8_inline", "fp8_prequantized")
    else item
    for item in IMPLEMENTATIONS
)
IMPLEMENTATIONS = tuple(
    _with_algorithm_choice(
        item,
        space=(
            *item.space,
            ("algorithm", ("auto", "mma", "gemv")),
            ("tma", (False, True)),
        ),
    )
    if item.provider == "cuda" and item.factory == "floating_linear"
    else item
    for item in IMPLEMENTATIONS
)
IMPLEMENTATIONS += (
    Implementation(
        "linear",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        priority=50,
        factory="tiled_f32",
        accepts=lambda p: p.get("ggml", False) and p.get("type") == 0 and p["r"] > 1,
        semantic_keys=("r", "k", "o", "type", "ggml"),
        space=(
            ("tile_k", (16, 32)),
            ("unroll", (4, 8)),
            ("dot_width", (1, 2, 4)),
            (
                "tile_geometry",
                (
                    (32, 64, 4, 4),
                    (64, 64, 4, 4),
                    (32, 64, 2, 4),
                    (64, 64, 8, 8),
                    (32, 64, 4, 8),
                ),
            ),
        ),
    ),
)


OUTPUT_ARGUMENTS["reference"]["linear_bias_activation"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "linear_bias_activation",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        factory="tiled_f32_bias",
        name="linear.webgpu.tiled_f32_bias",
        accepts=lambda p: (
            p.get("weight_dtype", "float32") == "float32"
            and p.get("activation") not in ("relu", "silu")
        ),
        space=(
            (
                "tile_geometry",
                ((32, 64, 4, 4), (32, 64, 4, 8), (64, 64, 8, 8), (64, 64, 4, 4)),
            ),
            ("tile_k", (16, 32)),
            ("unroll", (4, 8)),
            ("dot_width", (1, 2, 4)),
        ),
    ),
)

OUTPUT_ARGUMENTS["reference"]["linear_w16a16"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        factory=factory,
        name=f"linear.webgpu.{factory}",
        accepts=lambda p: (
            p.get("weight_dtype") == "float16"
            and p.get("activation") not in ("relu", "silu")
        ),
        space=(
            ("tile_k", (32, 16)),
            ("unroll", (4, 8)),
            ("tile_geometry", ((64, 128, 4, 8), (32, 64, 4, 4), (64, 64, 4, 4))),
        ),
    )
    for kind, factory in (
        ("linear_w16a16", "tiled_w16a16"),
        ("linear_bias_activation", "tiled_w16a16_bias"),
    )
)

IMPLEMENTATIONS += (
    Implementation(
        "linear_bias_activation",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        factory="tiled_bias_post_activation",
        name="linear.webgpu.tiled_f32_post_activation",
        accepts=lambda p: (
            p.get("weight_dtype", "float32") == "float32"
            and p.get("activation") in ("relu", "silu")
        ),
        space=(
            (
                "tile_geometry",
                ((32, 64, 4, 4), (32, 64, 4, 8), (64, 64, 8, 8), (64, 64, 4, 4)),
            ),
            ("tile_k", (16, 32)),
            ("unroll", (4, 8)),
            ("dot_width", (1, 2, 4)),
        ),
    ),
    Implementation(
        "linear_bias_activation",
        "akas.ops.linear.webgpu",
        "reference",
        provider="webgpu",
        factory="tiled_bias_post_activation",
        name="linear.webgpu.tiled_w16a16_post_activation",
        accepts=lambda p: (
            p.get("weight_dtype") == "float16"
            and p.get("activation") in ("relu", "silu")
        ),
        space=(
            ("tile_k", (32, 16)),
            ("unroll", (4, 8)),
            ("tile_geometry", ((64, 128, 4, 8), (32, 64, 4, 4), (64, 64, 4, 4))),
        ),
    ),
)


_floating_matmuls = floating_matmuls

IMPLEMENTATIONS += (
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "bf16",
        phase="prefill",
        priority=5,
        variant="tiled-prefill",
        semantic_keys=("r", "k", "o"),
        space=(
            ("m", (16, 32, 64, 128, 256)),
            ("n", (32, 64, 128)),
            ("depth", (32, 64, 128)),
            ("stages", (1, 2, 3)),
            ("threads", (128, 256)),
        ),
        factory="native_bf16_tiled",
        name="linear.cuda.bf16:tiled-prefill",
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="linear_bf16",
        priority=15,
        accepts=lambda p: p.get("output_dtype", "float32") == "float32",
        space=(("m", (16, 32, 64)), ("n", (64, 128)), ("bk", (64, 128))),
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="linear_bf16_bf16",
        name="linear.cuda.bf16_batch_bf16",
        priority=16,
        accepts=lambda p: p.get("output_dtype") == "bfloat16",
        space=(("m", (16, 32, 64)), ("n", (64, 128)), ("bk", (64, 128))),
        semantic_keys=("r", "k", "o", "output_dtype"),
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="gemv_linear_bf16_bf16",
        name="linear.cuda.bf16_gemv_bf16",
        priority=21,
        accepts=lambda p: p["r"] < 8 and p.get("output_dtype") == "bfloat16",
        space=(("columns", (8, 16, 32)),),
        semantic_keys=("r", "k", "o", "output_dtype"),
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="gemv_linear_bf16",
        priority=20,
        accepts=lambda p: p["r"] < 8 and p.get("output_dtype", "float32") == "float32",
        space=(("columns", (8, 16, 32)),),
    ),
    Implementation(
        "bf16_linear",
        "akas.ops.linear.cuda",
        "reference",
        factory="gemv_native_bf16",
        priority=18,
        accepts=lambda p: (
            p["r"] < 8
            and p["k"] % 32 == 0
            and p.get("output_dtype", "float32") == "float32"
        ),
    ),
)


def _q4_i8_rows(p):
    return (
        not p.get("q8_residual", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and p.get("r") == 16
        and p["k"] % 512 == 0
        and p.get("output_dtype") in ("float16", "float32")
        and p.get("weight_layout", "raw") in ("raw", "planar", "planar8", "planar16")
        and (
            (p.get("q8_stripe", 0) in (0, 8) and not p.get("q4_interleave"))
            or (
                p.get("q8_stripe") in (0, 1)
                and p.get("q4_interleave") in (8, 16)
                and p["o"] % p["q4_interleave"] == 0
                and p.get("weight_layout") in ("planar", "planar8", "planar16")
                and (not p.get("q8_correction") or p["q4_interleave"] in (8, 16))
            )
        )
        and not p.get("exact_rows", False)
    )


def _q6_k_i8_rows(p):
    return (
        not p.get("q8_residual", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 14
        and p.get("r") == 16
        and p["k"] % 256 == 0
        and p.get("output_dtype") in ("float16", "float32")
        and p.get("weight_layout", "raw") == "raw"
        and p.get("q6_interleave", 0) in (0, 32)
        and not p.get("exact_rows", False)
    )


def _q6_k_i8_rows_residual(p):
    return (
        p.get("q8_residual", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 14
        and p.get("r") == 16
        and p["k"] % 256 == 0
        and p.get("output_dtype") == "float32"
        and p.get("q6_interleave", 0) == 32
        and not p.get("exact_rows", False)
    )


def _q6_k_i8_rows_residual_fp32(p):
    return (
        p.get("q8_residual", False)
        and p.get("residual_planes", 2) == 2
        and p.get("fp32_accumulation", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 14
        and 2 <= p.get("r", 0) <= 16
        and p["k"] % 256 == 0
        and p.get("output_dtype") == "float32"
        and p.get("q6_interleave", 0) == 32
        and not p.get("exact_rows", False)
    )


def _q6_k_i8_rows_residual3_fp32(p):
    return (
        p.get("q8_residual", False)
        and p.get("residual_planes", 2) == 3
        and p.get("fp32_accumulation", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 14
        and 2 <= p.get("r", 0) <= 16
        and p["k"] % 256 == 0
        and p.get("output_dtype") == "float32"
        and p.get("q6_interleave", 0) == 32
        and not p.get("exact_rows", False)
    )


def _q6_k_i8_rows_adaptive(p):
    return (
        not p.get("q8_residual", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 14
        and 2 <= p.get("r", 0) <= 16
        and p["k"] % 256 == 0
        and p.get("output_dtype") in ("float16", "float32")
        and p.get("weight_layout", "raw") == "raw"
        and p.get("q6_interleave", 0) in (0, 32)
        and not p.get("exact_rows", False)
    )


def _q4_i8_rows_residual(p):
    return (
        p.get("q8_residual", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and p.get("r") == 16
        and p["k"] % 512 == 0
        and p.get("output_dtype") == "float32"
        and p.get("weight_layout") == "planar16"
        and p.get("q4_interleave") == 16
        and p["o"] % 16 == 0
        and p.get("q8_correction", False)
        and not p.get("exact_rows", False)
    )


def _q4_i8_rows_residual_adaptive(p):
    return (
        p.get("q8_residual", False)
        and p.get("residual_planes", 2) == 2
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and 2 <= p.get("r", 0) <= 16
        and p["k"] % 512 == 0
        and p.get("output_dtype") == "float32"
        and p.get("weight_layout") == "planar16"
        and p.get("q4_interleave") == 16
        and p["o"] % 16 == 0
        and p.get("q8_correction", False)
        and not p.get("exact_rows", False)
    )


def _q4_i8_rows_residual3_adaptive(p):
    return (
        p.get("q8_residual", False)
        and p.get("residual_planes", 2) == 3
        and p.get("fp32_accumulation", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and 2 <= p.get("r", 0) <= 16
        and p["k"] % 512 == 0
        and p.get("output_dtype") == "float32"
        and p.get("weight_layout") == "planar16"
        and p.get("q4_interleave") == 16
        and p["o"] % 16 == 0
        and p.get("q8_correction", False)
        and not p.get("exact_rows", False)
    )


def _q4_i8_rows_adaptive(p):
    return (
        not p.get("q8_residual", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and 2 <= p.get("r", 0) <= 16
        and p["k"] % 32 == 0
        and p.get("output_dtype") in ("float16", "float32")
        and p.get("weight_layout") == "planar16"
        and p.get("q4_interleave") == 16
        and p["o"] % 16 == 0
        and p.get("fp32_accumulation", False)
        and not p.get("serial_reduction", False)
        and not p.get("exact_rows", False)
    )


def _q4_i8_flat(p):
    return (
        p.get("flat_k", False)
        and p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and p.get("r") == 16
        and p["k"] % 32 == 0
        and p.get("output_dtype") == "float16"
        and p.get("weight_layout") == "planar"
        and p.get("q8_stripe") == 1
        and p.get("q8_correction", False)
        and p.get("q4_interleave") in (8, 16, 32, 64, 128, 256)
        and p["o"] % p["q4_interleave"] == 0
        and not p.get("exact_rows", False)
    )


def _exact_q4_rows(p):
    return (
        2 <= p.get("r", 0) <= 16
        and not p.get("signed_q8_input", False)
        and p.get("ggml", False)
        and p.get("type") == 2
        and p.get("exact_rows", False)
        and p["k"] % 256 == 0
        and p.get("input_dtype", "float32") == "float32"
        and p.get("weight_layout", "raw") == "raw"
    )


IMPLEMENTATIONS += (
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows",
        name="linear.hip.q4_i8_rows",
        targets=("gfx1031",),
        priority=51,
        accepts=lambda p: _q4_i8_rows(p) and not p.get("q4_interleave"),
        space=(
            ("wave_columns", (2, 1, 4)),
            ("wave_threads", (64, 128)),
            ("block_lanes", (16, 8, 32)),
        ),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows",
        name="linear.hip.q4_i8_interleaved",
        targets=("gfx1031",),
        priority=51,
        accepts=lambda p: (
            _q4_i8_rows(p)
            and p.get("q4_interleave") in (8, 16)
            and not p.get("q8_correction")
        ),
        space=(("wave_columns", (2, 1)), ("block_lanes", (16, 8))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows",
        name="linear.hip.q4_i8_bias_corrected",
        targets=("gfx1031",),
        priority=52,
        accepts=lambda p: _q4_i8_rows(p) and p.get("q8_correction", False),
        space=(("wave_columns", (8, 4, 2, 1)), ("block_lanes", (16, 32, 8))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows_adaptive",
        name="linear.hip.q4_i8_rows_adaptive",
        targets=("gfx1031",),
        priority=62,
        accepts=_q4_i8_rows_adaptive,
        space=(("wave_columns", (2, 4)), ("block_lanes", (16, 32))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows_residual3_adaptive",
        name="linear.hip.q4_i8_rows_residual3_adaptive",
        targets=("gfx1031",),
        priority=64,
        accepts=_q4_i8_rows_residual3_adaptive,
        space=(("wave_columns", (2, 4)), ("block_lanes", (16, 32))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows_residual_adaptive",
        name="linear.hip.q4_i8_rows_residual_adaptive",
        targets=("gfx1031",),
        priority=62,
        accepts=_q4_i8_rows_residual_adaptive,
        space=(("wave_columns", (2, 4)), ("block_lanes", (16, 32))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_rows_residual",
        name="linear.hip.q4_i8_rows_residual",
        targets=("gfx1031",),
        priority=60,
        accepts=_q4_i8_rows_residual,
        space=(("wave_columns", (2, 4)), ("block_lanes", (16, 32))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q4_i8_flat",
        name="linear.hip.q4_i8_flat",
        targets=("gfx1031",),
        priority=53,
        accepts=_q4_i8_flat,
        space=(("block_lanes", (16, 32, 8)), ("split_k", (1, 2, 4, 8, 16))),
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q6_k_i8_rows_residual3_fp32",
        name="linear.hip.q6_k_i8_rows_residual3_fp32",
        targets=("gfx1031",),
        priority=64,
        accepts=_q6_k_i8_rows_residual3_fp32,
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q6_k_i8_rows_residual_fp32",
        name="linear.hip.q6_k_i8_rows_residual_fp32",
        targets=("gfx1031",),
        priority=63,
        accepts=_q6_k_i8_rows_residual_fp32,
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q6_k_i8_rows_adaptive",
        name="linear.hip.q6_k_i8_rows_adaptive",
        targets=("gfx1031",),
        priority=62,
        accepts=_q6_k_i8_rows_adaptive,
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q6_k_i8_rows_residual",
        name="linear.hip.q6_k_i8_rows_residual",
        targets=("gfx1031",),
        priority=61,
        accepts=_q6_k_i8_rows_residual,
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        factory="q6_k_i8_rows",
        name="linear.hip.q6_k_i8_rows",
        targets=("gfx1031",),
        priority=60,
        accepts=_q6_k_i8_rows,
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        priority=50,
        factory="_kernel_shfl_gemv_rows",
        name="linear.hip.shfl_gemv_rows",
        space=(("columns_per_warp", (4, 2, 1)), ("row_threads", (256, 128, 64))),
        accepts=_exact_q4_rows,
    ),
    Implementation(
        "linear",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        priority=45,
        factory="_kernel_shfl_gemv",
        name="linear.hip.shfl_gemv",
        accepts=lambda p: (
            p.get("r") == 1
            and p.get("ggml", False)
            and p.get("type") == 2
            and p["k"] % 256 == 0
            and p.get("weight_layout", "raw") == "raw"
        ),
    ),
    Implementation(
        "linear_add",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        priority=45,
        factory="_kernel_shfl_gemv_add",
        name="linear.hip.shfl_gemv_add",
        accepts=lambda p: (
            p.get("r") == 1
            and p.get("ggml", False)
            and p.get("type") == 2
            and p["k"] % 256 == 0
            and p.get("weight_layout", "raw") == "raw"
        ),
    ),
)


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
SHARED_KERNELS = {"linear": "simt_linear", "projection": "simt_projection"}
HIP_DIRECT_KERNELS = {"quantized": "quantized", "projection": "projection"}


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
        defaults = item.defaults
        if item.factory in ("tiled_f32_bias", "tiled_w16a16_bias"):
            defaults = defaults + (("approximate_gelu", True),)
        if item.factory == "tiled_bias_post_activation":
            defaults = defaults + (("reciprocal_activation", True),)
        accepts = item.accepts
        if item.kind == "linear":
            # Portable prefill rounds operands to FP16, changing greedy verification.
            def accepts(p, original=item.accepts):
                if p.get("signed_q8_input") and p.get("type") == 2:
                    return False
                return not _exact_q4_rows(p) and (original is None or original(p))

        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
                defaults=defaults,
                accepts=accepts,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += (
    Implementation(
        "linear_bias_activation",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        priority=58,
        targets=("gfx1031",),
        factory="exact_tiled_blocked",
        name="linear.hip.exact_tiled_blocked",
        accepts=lambda p: (
            p.get("activation") in ("silu", "identity", "gelu", "relu")
            and not p.get("mkl_small_n", False)
            and (
                not p.get("serial_k", False)
                or p.get("k_block", 0)
                or p.get("k", 0) <= 192
            )
        ),
        space=(
            ("block_m", (16, 32, 64)),
            ("block_n", (16, 32, 64)),
            ("thread_m", (1, 2, 4, 8)),
            ("thread_n", (1, 2, 4, 8)),
        ),
    ),
    Implementation(
        "linear_bias_activation",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        priority=59,
        targets=("gfx1031",),
        factory="exact_tiled",
        name="linear.hip.exact_tiled",
        accepts=lambda p: (
            p.get("activation") in ("silu", "identity", "gelu", "relu")
            and not p.get("mkl_small_n", False)
            and (
                not p.get("serial_k", False)
                or p.get("k_block", 0)
                or p.get("k", 0) <= 192
            )
        ),
    ),
    Implementation(
        "linear_bias_activation",
        "akas.ops.linear.hip",
        "reference",
        provider="hip",
        priority=60,
        targets=("gfx1031",),
        factory="linear_reference",
        name="linear.hip.linear_reference",
        accepts=lambda p: p.get("activation") in ("silu", "identity", "gelu", "relu"),
    ),
)


IMPLEMENTATIONS += _hip_implementations()
