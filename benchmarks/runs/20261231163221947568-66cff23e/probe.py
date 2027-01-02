"""Measure a compiled CUDA text program through the shared stream collector."""

import asyncio
import os

from akas.benchmarking.streaming import engine_burst
from tools.baselines.common import main, measurements, synthetic_prompts


def _decision(config):
    """One non-autoregressive forward per request, batched at the compiled geometry."""
    import time

    import numpy as np
    import tensor

    from akas.execution.executor import Executor
    from akas.memory.transfer import write_many
    from akas.optimization.context import discover, symbol

    checkpoint = config["checkpoint"]
    definition = (
        symbol(config["definition"])
        if config.get("definition")
        else symbol(discover(checkpoint))
    )
    with tensor.Device(provider="cuda") as device:
        executor = Executor.from_program(
            definition.checkpoint_type(checkpoint),
            config["bundle"],
            device,
            graphs=config.get("optimized", False),
        )
        multimodal = config.get("multimodal", False)
        if multimodal:
            vision = json_vision(checkpoint)
            patches = (config["image_size"] // vision["patch_size"]) ** 2
            patch_dim = 3 * vision["temporal_patch_size"] * vision["patch_size"] ** 2
        try:

            def invoke(batch, prefix):
                chunk = executor.prefill_geometry(prefix)
                if chunk < prefix:
                    raise ValueError("A decision prompt must fit in one forward pass")
                micro = config.get("microbatch") or batch
                if micro < 1 or micro > batch or batch % micro:
                    micro = batch
                if multimodal:
                    prompts = [
                        [vision["image_token_id"]] * config["image_tokens"]
                        + row[config["image_tokens"] :]
                        for row in synthetic_prompts(config["vocab"], batch, prefix)
                    ]
                else:
                    prompts = synthetic_prompts(config["vocab"], batch, prefix)
                elapsed = 0.0
                predicted = []
                for begin in range(0, batch, micro):
                    group = prompts[begin : begin + micro]
                    slots = [executor.admit() for _ in range(len(group))]
                    if multimodal:
                        frame = executor.batch(len(group), chunk)
                        pixels = np.random.default_rng(
                            17 + batch * 4099 + prefix + begin
                        ).uniform(-1, 1, (len(group) * patches, patch_dim))
                        write_many(
                            executor.device,
                            [(frame.buffers["pixels"], pixels.astype(np.float32))],
                        )
                    started = time.perf_counter()
                    values = executor.prefill(slots, group, chunk=chunk)
                    executor.device.synchronize()
                    elapsed += time.perf_counter() - started
                    for row in values:
                        if isinstance(row, (int, np.integer)):
                            predicted.append(float(row))
                            continue
                        slots_logits = np.asarray(row[:2], dtype=np.float64)
                        slots_logits -= slots_logits.max()
                        probability = np.exp(slots_logits)
                        predicted.append(float(probability[0] / probability.sum()))
                    for slot in slots:
                        executor.release(slot)
                return [[value] for value in predicted], dict(
                    phase_protocol="decision-forward-v1",
                    forward_seconds=elapsed,
                    prefill_tokens_per_second=batch * prefix / elapsed,
                    decode_tokens_per_second=0.0,
                    ttft_seconds=elapsed,
                    microbatch=micro,
                )

            from tools.baselines.common import measurements

            report = dict(
                runtime="akas",
                settings=dict(
                    bundle=config["bundle"],
                    decision=True,
                    multimodal=multimodal,
                    graphs=config.get("optimized", False),
                ),
                cases=[],
            )
            measurements(config, invoke, report)
            return report
        finally:
            executor.close()


def json_vision(checkpoint):
    import json
    from pathlib import Path

    value = json.loads((Path(checkpoint) / "config.json").read_text())
    value = value.get("backbone_config", value)
    vision = value["vision_config"]
    return dict(
        patch_size=vision["patch_size"],
        temporal_patch_size=vision["temporal_patch_size"],
        image_token_id=value["image_token_id"],
    )


def run(config):
    if config.get("decision"):
        return _decision(config)
    import tensor

    from akas.artifacts.read import read_program
    from akas.config import EngineConfig
    from akas.engine import Engine
    from akas.optimization.context import discover, symbol

    bundle = config["bundle"]
    program = read_program(bundle)
    if (
        max(prefix for _, prefix in config["shapes"]) + config["output_tokens"]
        > program["max_context"]
    ):
        raise ValueError("compiled context is too small for the workload")
    checkpoint = config["checkpoint"]
    definition = symbol(discover(checkpoint))
    prefill = [phase for phase in program["phases"] if phase["phase"] == "prefill"]
    chunk = config.get("prefill_chunk", max((phase["chunk"] for phase in prefill), default=1))
    group = max(
        (phase["rows"] for phase in prefill if phase["chunk"] == chunk), default=1
    )
    # The compiled phase rows are the kernel's slot geometry.  Admission and
    # token budgets follow the program's request capacity, matching the
    # archived serving harness rather than throttling each burst to one tile.
    requests = max(group, program.get("max_requests", group))
    prefill_priority = os.environ.get("AKAS_PREFILL_PRIORITY", "1") == "1"
    engine_config = EngineConfig(
        prefill_chunk=chunk,
        prefill_requests=requests,
        prefill_token_budget=chunk * requests,
        decode_prefill_token_budget=requests,
        prefill_priority=prefill_priority,
    )
    settings = dict(
        bundle=bundle,
        max_requests=program["max_requests"],
        max_context=program["max_context"],
        prefill_chunk=chunk,
        prefill_requests=requests,
        prefill_token_budget=chunk * requests,
        decode_prefill_token_budget=requests,
        graphs=True,
    )
    report = dict(runtime="akas", settings=settings, cases=[])
    with (
        tensor.Device(
            provider=config["provider"],
            **(dict(max_buffer_size=1024**3) if config["provider"] == "webgpu" else {}),
        ) as device,
        Engine.from_checkpoint(
            definition,
            checkpoint,
            bundle,
            device,
            config=engine_config,
            checkpoint_options={"tokenizer": False},
        ) as engine,
    ):

        def invoke(batch, prefix):
            return asyncio.run(
                engine_burst(
                    engine,
                    synthetic_prompts(config["vocab"], batch, prefix),
                    config["output_tokens"],
                )
            )

        measurements(config, invoke, report)
    return report


if __name__ == "__main__":
    main(run)
