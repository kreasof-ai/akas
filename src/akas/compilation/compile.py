"""One graph compilation and program publication coordinator."""

from pathlib import Path
from uuid import uuid4
from dataclasses import asdict

from akas.artifacts.schema import Bundle
from akas.benchmarking.provenance import digest as checksum
from akas.artifacts.write import publish
from akas.compilation.emit import compile_kernel
from akas.compilation.selection import kernels as assemble
from akas.parallel import apply_parallel, kernel_requirements


def _apply_external_parallel(graph, parallel, parallelism):
    graph, applied = apply_parallel(graph, parallel)
    if applied is not None and parallelism is not None and applied != parallelism:
        raise ValueError("parallel recipe and explicit parallelism disagree")
    return graph, applied or parallelism


def _apply_external_shard(graph, shard, parallelism):
    from akas.compilation.sharding import apply_sharding

    sharded = apply_sharding(graph, shard)
    if sharded.parallelism is not None:
        if parallelism is not None and sharded.parallelism != parallelism:
            raise ValueError("shard recipe and explicit parallelism disagree")
        parallelism = sharded.parallelism
    return sharded.graph, sharded.weight_shards, parallelism


def build(
    bundle: Bundle,
    out,
    *,
    progress=None,
    search=True,
    search_settings=None,
    device=None,
    latency_history=None,
    bitwise_references=None,
):
    """Build any profile's kernel declarations through one common pipeline."""
    if bitwise_references and (not search or "forward" not in bundle.manifest):
        raise ValueError("bitwise comparisons require a searched forward graph")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / bundle.filename
    if not destination.resolve().is_relative_to(out.resolve()):
        raise ValueError("manifest path must remain inside the output bundle")
    if len({kernel.key for kernel in bundle.kernels}) != len(bundle.kernels):
        raise ValueError("duplicate kernel declaration")
    destination.unlink(missing_ok=True)
    manifest = dict(bundle.manifest)
    if "forward" in manifest:
        if search:
            from akas.compilation.selection import kernels
            from akas.compilation.tuning import qualify
            from akas.graph import Graph

            schedules, report = qualify(
                bundle,
                out,
                settings=search_settings,
                device=device,
                latency_history=latency_history,
                bitwise_references=bitwise_references,
            )
            graph = Graph.from_metadata(manifest["forward"])
            retained = {
                k.key: k for k in bundle.kernels if k.key in report.get("excluded", ())
            }
            mappings = {
                item.key: item.mapping
                for item in bundle.kernels
                if item.mapping is not None
            }
            bundle.kernels = kernels(
                kernel_requirements(graph),
                contract=graph.contract,
                provider=bundle.provider,
                phase=graph.phase,
                target=bundle.target,
                schedules=schedules,
                catalog=bundle.catalog,
                record_implementation=True,
            )
            if mappings:
                from dataclasses import replace

                from akas.compilation.state import mapped_source

                bundle.kernels = [
                    replace(
                        item,
                        source=mapped_source(item.source, mappings[item.key]),
                        mapping=mappings[item.key],
                    )
                    if item.key in mappings
                    else item
                    for item in bundle.kernels
                ]
            if retained:
                bundle.kernels = [retained.get(k.key, k) for k in bundle.kernels]
            manifest["tuning"] = report
        else:
            manifest["tuning"] = {"status": "explicitly disabled"}
    records = dict(manifest.get("kernels", {}))
    if bundle.provider == "hip" and len(bundle.kernels) > 1:
        from concurrent.futures import ThreadPoolExecutor
        import os

        workers = int(os.environ.get("AKAS_COMPILE_WORKERS", "4"))
        workers = max(1, min(workers, len(bundle.kernels)))

        def compile_one(kernel):
            return kernel, compile_kernel(
                out,
                kernel,
                target=kernel.target or bundle.target,
                provider=bundle.provider,
                source_directory=bundle.source_directory,
                artifact_directory=bundle.artifact_directory,
                path_field=bundle.path_field,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(compile_one, kernel) for kernel in bundle.kernels]
            for future in futures:
                kernel, record = future.result()
                records[kernel.key] = record
                if progress:
                    progress(kernel.kind, kernel.parameters)
    else:
        for kernel in bundle.kernels:
            records[kernel.key] = compile_kernel(
                out,
                kernel,
                target=kernel.target or bundle.target,
                provider=bundle.provider,
                source_directory=bundle.source_directory,
                artifact_directory=bundle.artifact_directory,
                path_field=bundle.path_field,
            )
            if progress:
                progress(kernel.kind, kernel.parameters)
    manifest["kernels"] = records
    if "status" in manifest:
        manifest["status"] = "built"
    publish(destination, manifest)
    return manifest


def plan(
    forward,
    *,
    provider="cuda",
    target=None,
    filename="forward.json",
    schedules=None,
    catalog=None,
):
    from akas.compilation.buffers import scratch_slots

    from akas.compilation.targets import resolve_target

    target = resolve_target(provider, target)
    kernels = assemble(
        kernel_requirements(forward),
        contract=forward.contract,
        provider=provider,
        phase=forward.phase,
        target=target,
        schedules=schedules,
        catalog=catalog,
        record_implementation=True,
    )
    from akas.compilation.state import map_requests
    from akas.compilation.liveness import prune_buffers
    from akas.graph import Graph

    forward, kernels = map_requests(forward, kernels)
    forward = prune_buffers(
        Graph.from_metadata(forward.metadata()),
        preserve_roles=("input", "output", "weight", "state", "journal"),
    )
    return Bundle(
        dict(
            schema="akas.forward.v1",
            target=target,
            provider=provider,
            forward=forward.metadata(),
            allocations=scratch_slots(forward),
        ),
        filename,
        kernels,
        provider=provider,
        catalog=None if catalog is None else tuple(catalog),
    )


def produce(forward, out, *, search=True, search_settings=None, device=None, **options):
    return build(
        plan(forward, **options),
        out,
        search=search,
        search_settings=search_settings,
        device=device,
    )


def compile_forwards(
    checkpoint,
    out,
    *,
    definition,
    provider="webgpu",
    device=None,
    search_settings=None,
    search=True,
    parallel=None,
    parallelism=None,
    shard=None,
    **model_options,
):
    """Build a model-declared set of forwards with an atomic, versioned index."""
    from contextlib import nullcontext

    from akas.artifacts.read import read_forward_set

    filename, schema = definition.forward_index
    from akas.compilation.targets import graph_provider

    metadata, graphs = definition.forward_phases(
        checkpoint, provider=graph_provider(provider), **model_options
    )
    from akas.compilation.tuning import SearchSettings

    if isinstance(search_settings, dict):
        search_settings = SearchSettings(**search_settings)
    scope = nullcontext(device)
    if device is None and provider == "webgpu":
        from akas.tensor.device import vulkan_device

        scope = vulkan_device()
    elif device is None and provider == "hip":
        from tensor.providers.hip.device import Device

        scope = Device()
    folder = Path(out)
    version = uuid4().hex
    phases = {}
    program_parallelism = None
    program_shards = {}
    with scope as adapter:
        for name, rows, graph in graphs:
            if not name.isidentifier() or type(rows) is not int or rows < 1:
                raise ValueError("invalid forward phase identity")
            if shard is not None and name == "verify":
                raise NotImplementedError("sharded verification programs")
            records = phases.setdefault(name, {})
            if str(rows) in records:
                raise ValueError(f"duplicate forward phase: {name} at {rows} rows")
            graph, shard_map, rank_parallelism = _apply_external_shard(
                graph, shard, parallelism
            )
            graph, rank_parallelism = _apply_external_parallel(
                graph, parallel, rank_parallelism
            )
            if rank_parallelism is not None:
                if program_parallelism is None:
                    program_parallelism = rank_parallelism
                elif rank_parallelism != program_parallelism:
                    raise ValueError("parallelism must be constant across phases")
            if shard_map:
                if program_shards and shard_map != program_shards:
                    raise ValueError("weight shards must be constant across phases")
                program_shards = shard_map
            phase_directory = f"phases/{version}/{name}-{rows}"
            path = f"{phase_directory}/forward.json"
            print(f"Compiling {name} with {rows} rows", flush=True)
            bundle = plan(graph, filename=path, provider=provider)
            bundle.source_directory = f"{phase_directory}/sources"
            bundle.artifact_directory = f"{phase_directory}/kernels"
            build(
                bundle,
                folder,
                device=adapter,
                search=search,
                search_settings=search_settings,
            )
            records[str(rows)] = {"path": path, "sha256": checksum(folder / path)}
    manifest = dict(metadata, schema=schema, provider=provider, phases=phases)
    if program_parallelism is not None:
        manifest["parallelism"] = asdict(program_parallelism)
    if program_shards:
        manifest["upload_options"] = {
            **manifest.get("upload_options", {}),
            "weight_shards": {
                name: shard.metadata() for name, shard in program_shards.items()
            },
        }
    read_forward_set(folder, manifest, schema=schema, provider=provider)
    publish(folder / filename, manifest)
    return manifest


def compile_model(
    checkpoint,
    out,
    *,
    definition,
    batch=1,
    capacity=4096,
    provider="cuda",
    target=None,
    kv_dtype="float16",
    schedules=None,
    max_weight_bytes=64 * 1024 * 1024,
    prefill_chunk=1,
    search=True,
    search_settings=None,
    device=None,
    parallel=None,
    parallelism=None,
    shard=None,
):

    from akas.compilation.phases import graphs, token_phases

    from akas.compilation.targets import graph_provider

    options = dict(
        batch=batch,
        capacity=capacity,
        provider=graph_provider(provider),
        kv_dtype=kv_dtype,
        max_weight_bytes=max_weight_bytes,
        **getattr(checkpoint, "definition_options", {}),
    )
    result = None
    for phase, forward in graphs(
        definition, checkpoint.config, token_phases(prefill_chunk), options
    ):
        if shard is not None and phase.name == "verify":
            raise NotImplementedError("sharded verification programs")
        forward, shard_map, rank_parallelism = _apply_external_shard(
            forward, shard, parallelism
        )
        forward, rank_parallelism = _apply_external_parallel(
            forward, parallel, rank_parallelism
        )
        bundle = plan(
            forward,
            provider=provider,
            target=target,
            schedules=schedules,
            filename=phase.filename,
        )
        bundle.source_directory = f"phases/{phase.name}/sources"
        bundle.artifact_directory = f"phases/{phase.name}/kernels"
        bundle.manifest["reference"] = dict(
            batch=batch,
            capacity=capacity,
            kv_dtype=kv_dtype,
            max_weight_bytes=max_weight_bytes,
            **({"prefill_chunk": prefill_chunk} if prefill_chunk > 1 else {}),
            **(
                {"matrix_dtype": "float16"}
                if any(
                    b.role == "weight" and b.dtype == "float16"
                    for b in forward.buffers.values()
                )
                else {}
            ),
        )
        if rank_parallelism is not None:
            bundle.manifest["parallelism"] = asdict(rank_parallelism)
        if shard_map:
            bundle.manifest["upload_options"] = {
                **bundle.manifest.get("upload_options", {}),
                "weight_shards": {
                    name: shard.metadata() for name, shard in shard_map.items()
                },
            }
        built = build(
            bundle, out, search=search, search_settings=search_settings, device=device
        )
        if phase.name == "decode":
            result = built
    return result


def compile_program(
    checkpoint,
    out,
    *,
    definition,
    geometries=(),
    dynamic_prefill=False,
    reuse_from=(),
    max_requests,
    max_context,
    inputs=None,
    prediction=None,
    reset_buffers=(),
    upload_options=None,
    provider="cuda",
    target=None,
    search=True,
    search_settings=None,
    round_windows=(),
    deferred=False,
    scratch_arena=False,
    model_options=None,
    schedules=None,
    rewrite_schedules=None,
    device=None,
    policy=None,
    catalog=None,
    latency_history=None,
    parallel=None,
    parallelism=None,
    shard=None,
):
    """Compile all model-supplied phase graphs through the common pipeline.

    Definitions receive geometry and state-pool bounds, not a runtime adapter.
    Input roles and reset declarations are data; no model-owned tuner is needed.
    ``parallel`` adds external communication placements; ``shard`` applies a
    compiler-owned canonical weight/graph sharding recipe and records the
    resulting per-rank weight slices in ``upload_options``.

    ``rewrite_schedules`` can supply the selected profiles of an unfused
    program by (phase, rows, chunk). This lets a rewrite preserve the actual
    component algorithms while leaving search seeds for unchanged calls intact.
    """
    from dataclasses import asdict
    from uuid import uuid4

    from akas.benchmarking.provenance import digest as checksum

    out = Path(out)
    operation_policy = dict(policy or {})
    dispatch = operation_policy.pop("dispatch", {})
    from akas.compilation.policy import dispatch_queues

    queues = dispatch_queues(dispatch, provider)
    scratch_queues = queues if dispatch.get("concurrent_scratch") else 1
    if queues > 1 and (parallel or parallelism or shard):
        raise ValueError("concurrent dispatch requires a single-device HIP program")
    if type(scratch_arena) is not bool or (scratch_arena and provider != "cuda"):
        raise ValueError("scratch arenas require a CUDA program")
    if shard is not None and (deferred or round_windows):
        raise NotImplementedError("sharded verification/deferred programs")
    if any(
        type(value) is not int or value < 1 for value in (max_requests, max_context)
    ):
        raise ValueError("program capacities must be positive integers")
    from akas.compilation.tuning import SearchSettings

    if isinstance(search_settings, dict):
        defaults = (
            {"cover_implementations": True} if dynamic_prefill is not False else {}
        )
        search_settings = SearchSettings(**{**defaults, **search_settings})
    geometries = tuple(geometries)
    if dynamic_prefill is not False:
        from akas.compilation.phases import prefill_portfolio

        if geometries:
            raise ValueError("select dynamic_prefill or explicit geometries")
        geometries = prefill_portfolio(
            dynamic_prefill, max_requests=max_requests, max_context=max_context
        )
        if search_settings is None:
            search_settings = SearchSettings(cover_implementations=True)
    if not geometries:
        raise ValueError("program needs at least one geometry")
    if reuse_from:
        from akas.compilation.cache import seed

        if not isinstance(reuse_from, (tuple, list)) or any(
            not Path(path).is_dir() or Path(path).resolve() == out.resolve()
            for path in reuse_from
        ):
            raise ValueError("reuse_from must list other program directories")
        seed(out, reuse_from, include_search_cache=False, qualified_operations=True)
    # Each build owns immutable phase/artifact paths. A failed replacement must
    # leave the previously published program usable, including its kernel bytes.
    generation = f"programs/{uuid4().hex}"
    model_options = dict(model_options or {})
    if set(model_options) & {
        "rows",
        "chunk",
        "max_requests",
        "max_context",
        "provider",
        "phase",
    }:
        raise ValueError("model options cannot override program geometry or target")
    records = []
    state_specs = {}
    weight_specs = {}
    identities = set()
    resets = set(reset_buffers)
    program_parallelism = None
    program_shards = None
    from akas.compilation.targets import graph_provider

    composition_provider = graph_provider(provider)
    for geometry in geometries:
        if len(geometry) not in (2, 3):
            raise ValueError(
                "program geometry requires rows, chunk, and optional phase"
            )
        rows, chunk = geometry[:2]
        purpose = geometry[2] if len(geometry) == 3 else None
        if (
            type(rows) is not int
            or type(chunk) is not int
            or not 1 <= rows <= max_requests
            or not 1 <= chunk <= max_context
        ):
            raise ValueError("invalid program geometry")
        phase = purpose or ("decode" if chunk == 1 else "prefill")
        if not isinstance(phase, str) or not phase.isidentifier():
            raise ValueError("program phase must be an identifier")
        if shard is not None and phase == "verify":
            raise NotImplementedError("sharded verification programs")
        if (phase, rows, chunk) in identities:
            raise ValueError("duplicate program geometry")
        identities.add((phase, rows, chunk))
        # A position-zero prefill can use dense current-chunk attention while
        # continuation chunks use the compressed-history kernel.  Keep the
        # runtime phase distinct so the executor can select it by position.
        definition_phase = "prefill" if phase == "prefill_start" else phase
        definition_options = dict(model_options)
        if phase == "prefill_start":
            definition_options["prefill_start"] = True
        composed = definition(
            checkpoint,
            rows=rows,
            chunk=chunk,
            max_requests=max_requests,
            max_context=max_context,
            provider=composition_provider,
            **definition_options,
            **({"phase": definition_phase} if purpose is not None else {}),
        )
        from akas.models.definition import Composition

        if isinstance(composed, Composition):
            graph, commit = composed.graph, composed.commit
        else:
            graph, commit = (
                composed if isinstance(composed, tuple) else (composed, None)
            )
        from akas.compilation.policy import lower, resolve

        policy_phase = "prefill" if phase == "prefill_start" else phase
        phase_policy = resolve(
            operation_policy,
            schedules,
            dict(phase=policy_phase, rows=rows, chunk=chunk),
            provider=provider,
            target=target,
        )
        graph, commit = lower(
            graph,
            commit,
            policy=phase_policy,
            provider=provider,
            target=target,
            schedules=(
                schedules
                if rewrite_schedules is None
                else rewrite_schedules[policy_phase, rows, chunk]
            ),
        )
        graph, shard_map, rank_parallelism = _apply_external_shard(
            graph, shard, parallelism
        )
        graph, rank_parallelism = _apply_external_parallel(
            graph, parallel, rank_parallelism
        )
        if rank_parallelism is not None:
            if program_parallelism is None:
                program_parallelism = rank_parallelism
            elif rank_parallelism != program_parallelism:
                raise ValueError("parallelism must be constant across geometries")
        if shard_map:
            if program_shards is not None and shard_map != program_shards:
                raise ValueError("weight shards must be constant across geometries")
            program_shards = shard_map
        bindings = graph.request or {}
        phase_inputs = inputs if inputs is not None else bindings.get("inputs")
        phase_prediction = (
            prediction if prediction is not None else bindings.get("prediction")
        )
        if phase_inputs is None or phase_prediction is None:
            raise ValueError("program graph needs request bindings")
        feedback = False
        if phase == "decode":
            from akas.compilation.rewrites import token_feedback

            feedback = token_feedback(graph, phase_inputs, phase_prediction, rows)
        resets.update(bindings.get("reset", ()))
        if graph.phase == "forward":
            graph.phase = "decode" if chunk == 1 else "prefill"
        for name, spec in graph.buffers.items():
            if spec.role == "weight" and spec.alias_of is None:
                previous = weight_specs.setdefault(name, spec)
                if (previous.shape, previous.dtype) != (spec.shape, spec.dtype):
                    raise ValueError("weight layout differs across program geometries")
            if spec.role == "state" and spec.alias_of is None:
                previous = state_specs.setdefault(name, spec)
                if (previous.shape, previous.dtype) != (spec.shape, spec.dtype):
                    raise ValueError("state layout differs across program geometries")
        filename = f"{generation}/phases/{phase}-b{rows}-t{chunk}.json"
        bundle = plan(
            graph,
            provider=provider,
            target=target,
            filename=filename,
            schedules=schedules,
            catalog=catalog,
        )
        bundle.source_directory = (
            f"{generation}/phases/{phase}-b{rows}-t{chunk}/sources"
        )
        bundle.artifact_directory = (
            f"{generation}/phases/{phase}-b{rows}-t{chunk}/kernels"
        )
        if queues > 1:
            bundle.manifest["dispatch"] = {"version": 1, "queues": queues}
            if scratch_queues > 1:
                from akas.compilation.buffers import scratch_slots
                from akas.graph import Graph

                bundle.manifest["allocations"] = scratch_slots(
                    Graph.from_metadata(bundle.manifest["forward"]),
                    queues=scratch_queues,
                )
            phase_policy["dispatch"] = dispatch
        built = build(
            bundle,
            out,
            search=search,
            search_settings=search_settings,
            device=device,
            latency_history=latency_history,
        )
        record = dict(
            phase=phase,
            rows=rows,
            chunk=chunk,
            path=filename,
            sha256=checksum(out / filename),
            inputs=dict(phase_inputs),
            prediction=phase_prediction,
            feedback=feedback,
        )
        if dynamic_prefill is not False and phase == "prefill":
            record["dynamic_prefill"] = True
        if phase_policy != dict(policy or {}):
            record["policy"] = phase_policy
        if bindings.get("features"):
            record["features"] = bindings["features"]
        if rank_parallelism is not None:
            record["parallelism"] = asdict(rank_parallelism)
        if commit is not None and commit.calls:
            used = {
                name
                for call in commit.calls
                for name in (*call.arguments, *call.bindings.values())
            }
            # Row-local state kernels acquire mapping during plan(), so preserve
            # that declared input even before its explicit call binding exists.
            if "mapping" in commit.buffers:
                used.add("mapping")
            commit.buffers = {
                name: spec for name, spec in commit.buffers.items() if name in used
            }
            commit.phase = "commit"
            commit_file = f"{generation}/phases/commit-{phase}-b{rows}-t{chunk}.json"
            commit_bundle = plan(
                commit,
                provider=provider,
                target=built["target"],
                filename=commit_file,
                catalog=catalog,
            )
            commit_bundle.source_directory = (
                f"{generation}/phases/commit-{phase}-b{rows}-t{chunk}/sources"
            )
            commit_bundle.artifact_directory = (
                f"{generation}/phases/commit-{phase}-b{rows}-t{chunk}/kernels"
            )
            build(
                commit_bundle,
                out,
                search=search,
                search_settings=search_settings,
                device=device,
                latency_history=latency_history,
            )
            record["commit"] = dict(
                path=commit_file, sha256=checksum(out / commit_file)
            )
        records.append(record)
        if phase == "prefill":
            from akas.compilation.buffers import scratch_slots
            from akas.compilation.liveness import state_prefill
            from akas.graph import Graph

            state_graph = state_prefill(Graph.from_metadata(built["forward"]))
            if state_graph is not None:
                state_file = f"{generation}/phases/prefill-state-b{rows}-t{chunk}.json"
                state_manifest = {
                    **built,
                    "forward": state_graph.metadata(),
                    "allocations": scratch_slots(state_graph, queues=scratch_queues),
                    "kernels": {
                        key: value
                        for key, value in built["kernels"].items()
                        if key in kernel_requirements(state_graph)
                    },
                }
                state_manifest["tuning"] = {
                    **built.get("tuning", {}),
                    "inherited_from": filename,
                }
                publish(out / state_file, state_manifest)
                records.append(
                    dict(
                        phase="prefill_state",
                        rows=rows,
                        chunk=chunk,
                        path=state_file,
                        sha256=checksum(out / state_file),
                        inputs=dict(phase_inputs),
                        prediction=phase_prediction,
                        state_only=True,
                        **(
                            {"policy": phase_policy}
                            if phase_policy != dict(policy or {})
                            else {}
                        ),
                        **(
                            {"features": state_graph.request["features"]}
                            if state_graph.request.get("features")
                            else {}
                        ),
                    )
                )
        target = built["target"]
    if not records:
        raise ValueError("program needs at least one geometry")
    if deferred:
        import json

        from akas.compilation.rewrites import deferred_state
        from akas.graph import Graph

        for record in records:
            if record["phase"] != "verify":
                continue
            original = Graph.from_metadata(
                json.loads((out / record["path"]).read_text())["forward"]
            )
            variant = deferred_state(original)
            if variant is None:
                continue
            verification, commit, materialize, clear = variant
            descriptor = {}
            for name, graph in (
                ("verify", verification),
                ("commit", commit),
                ("materialize", materialize),
            ):
                filename = f"{generation}/journals/{name}-b{record['rows']}-w{record['chunk']}.json"
                bundle = plan(
                    graph,
                    provider=provider,
                    target=target,
                    filename=filename,
                    catalog=catalog,
                )
                bundle.source_directory = f"{generation}/journals/{name}-b{record['rows']}-w{record['chunk']}/sources"
                bundle.artifact_directory = f"{generation}/journals/{name}-b{record['rows']}-w{record['chunk']}/kernels"
                build(
                    bundle,
                    out,
                    search=search,
                    search_settings=search_settings,
                    device=device,
                    latency_history=latency_history,
                )
                descriptor[name] = dict(path=filename, sha256=checksum(out / filename))
            record["journal"] = descriptor
            resets.update(clear)
            for name, spec in verification.buffers.items():
                if spec.role == "state":
                    previous = state_specs.setdefault(name, spec)
                    if (previous.shape, previous.dtype) != (spec.shape, spec.dtype):
                        raise ValueError("journal state differs across geometries")
    reset_record = None
    if resets:
        from math import prod

        from akas.graph import Graph

        reset_graph = Graph(contract="state", phase="reset")
        mapping = reset_graph.buffer("mapping", (1,), "int32", role="input")
        for name in sorted(resets):
            spec = state_specs[name]
            if spec.shape[0] != max_requests:
                raise ValueError("reset state needs a request dimension")
            state = reset_graph.buffer(name, spec.shape, spec.dtype, role="state")
            width = prod(spec.shape[1:])
            rows = reset_graph.view(name + ".rows", state, (max_requests, width))
            reset_graph(
                "clear_rows_tiled" if width > 256 * 65535 else "clear_rows",
                dict(rows=1, pool=max_requests, width=width, dtype=spec.dtype),
                mapping,
                rows,
            )
        filename = f"{generation}/phases/reset.json"
        reset_bundle = plan(
            reset_graph,
            provider=provider,
            target=target,
            filename=filename,
            catalog=catalog,
        )
        reset_bundle.source_directory = f"{generation}/phases/reset/sources"
        reset_bundle.artifact_directory = f"{generation}/phases/reset/kernels"
        build(
            reset_bundle,
            out,
            search=search,
            search_settings=search_settings,
            device=device,
            latency_history=latency_history,
        )
        reset_record = dict(
            path=filename, sha256=checksum(out / filename), mapping="mapping"
        )
    rounds = []
    for window in round_windows:
        from math import prod

        from akas.compilation.phases import round_controls
        from akas.graph import Graph

        if type(window) is not int or window < 2:
            raise ValueError("invalid speculative round window")
        for phase in records:
            if phase["phase"] != "verify" or phase["chunk"] != window:
                continue
            import json

            verification = Graph.from_metadata(
                json.loads((out / phase["path"]).read_text())["forward"]
            )
            feature = verification.buffers[phase["features"]["hidden"]]
            width = prod(feature.shape) // (phase["rows"] * window)
            controls = round_controls(
                slots=phase["rows"],
                window=window,
                width=width,
                dtype=feature.dtype,
            )
            filename = f"{generation}/rounds/control-b{phase['rows']}-w{window}.json"
            control_bundle = plan(
                controls,
                provider=provider,
                target=target,
                filename=filename,
                catalog=catalog,
            )
            control_bundle.source_directory = (
                f"{generation}/rounds/b{phase['rows']}-w{window}/sources"
            )
            control_bundle.artifact_directory = (
                f"{generation}/rounds/b{phase['rows']}-w{window}/kernels"
            )
            build(
                control_bundle,
                out,
                search=search,
                search_settings=search_settings,
                device=device,
                latency_history=latency_history,
            )
            rounds.append(
                dict(
                    rows=phase["rows"],
                    window=window,
                    path=filename,
                    sha256=checksum(out / filename),
                )
            )
    if upload_options is None and hasattr(checkpoint, "program_upload_options"):
        upload_options = checkpoint.program_upload_options(
            weight_specs, model_options=model_options
        )
    if program_shards:
        upload_options = {
            **(upload_options or {}),
            "weight_shards": {
                name: shard.metadata() for name, shard in program_shards.items()
            },
        }
    manifest = dict(
        schema="akas.program.v1",
        provider=provider,
        target=target,
        config=asdict(checkpoint.config),
        max_requests=max_requests,
        max_context=max_context,
        phases=records,
        reset=reset_record,
        rounds=rounds,
        upload_options=upload_options or {},
        model_options=model_options,
        policy=dict(policy or {}),
    )
    if scratch_arena:
        manifest["scratch_arena"] = True
    if program_parallelism is not None:
        manifest["parallelism"] = asdict(program_parallelism)
    from akas.artifacts.read import read_program

    read_program(out, manifest=manifest)
    publish(out / "program.json", manifest)
    return manifest
