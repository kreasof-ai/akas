"""Batch-level restore diagnostic for the cache-bench runner."""

from contextlib import ExitStack
from dataclasses import asdict, replace
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from akas.benchmarking.scaling import timed
from akas.benchmarking.workload import synthetic_prompts
from akas.cache import CacheConfig, CacheManager
from akas.requests import Request


def _prefixes(model, prompts, prefix, chunk):
    """Keep an uninterrupted reference for each independent request."""
    slots = [model.admit() for _ in prompts]
    source = CacheManager(
        model, CacheConfig(gpu_slots=0, ram_bytes=0, small_gpu_bytes=0)
    )
    try:
        prefixes = [p[:prefix] for p in prompts]
        predicted = model.prefill(slots, prefixes, chunk=chunk)
        checkpoints = []
        for slot, tokens, token in zip(slots, prefixes, predicted):
            request = Request(tokens, 1)
            request.slot = slot
            source.capture_prompt(model, request, token)
            checkpoints.append(request.cache_prompt_checkpoint)
        first = model.prefill(slots, [p[prefix:] for p in prompts], chunk=chunk)
        second = model.decode(slots, first)
        return checkpoints, first, second
    finally:
        for slot in slots:
            model.release(slot)
        source.close()


def _trial(model, manager, prompts, prefix, chunk, first, second, mode):
    requests = [Request(prompt, 2) for prompt in prompts]
    suffixes = [p[prefix:] for p in prompts]
    slots = []
    before = manager.stat("restored_bytes")
    model.last_restore = None

    def restore():
        for request in requests:
            slot, token = manager.admit(model, request)
            slots.append(slot)
            request.slot = slot
            if request.cached_tokens != prefix or token is not None:
                raise ValueError("expected a partial-prefix hit")
        return model.prefill_batch(requests, suffixes, chunk)

    try:
        model.device.synchronize()
        output, elapsed, _, _ = timed(model.device, restore)
        decision = model.last_restore or {"streamed": False}
        if mode != "auto" and decision["streamed"] != (mode == "stream"):
            raise ValueError("requested restore path did not execute")
        if model.last_frame.rows != len(prompts) or any(
            model.positions[slot] != prefix + chunk for slot in slots
        ):
            raise ValueError("continuation did not use the specified physical batch")
        if output != first or model.decode(slots, output) != second:
            raise ValueError(
                "continuation or decode differs from uninterrupted execution"
            )
        return dict(
            seconds=elapsed,
            restored_bytes=manager.stat("restored_bytes") - before,
            decision=decision,
        )
    finally:
        for slot in slots:
            model.release(slot)


def _compare(model, workload, tier, directory, prompts, prefix, reference):
    checkpoints, first, second = reference
    modes = workload["modes"]
    chunk = workload["suffix_tokens"]
    samples = {m: [] for m in modes}
    with ExitStack() as stack:
        managers = {}
        for mode in modes:
            config = CacheConfig(
                **workload.get("calibration", {}),
                gpu_slots=0,
                ram_bytes=sum(c.nbytes for c in checkpoints) if tier == "ram" else 0,
                ssd_path=str(directory / mode) if tier == "ssd" else None,
                ssd_bytes=sum(c.nbytes for c in checkpoints) + 2**20,
                layer_streaming=mode != "bulk",
            )
            if mode == "stream":
                config = replace(
                    config,
                    streaming_cost=None,
                    streaming_min_kv_bytes=0,
                    streaming_min_suffix=0,
                )
            managers[mode] = manager = CacheManager(model, config)
            stack.callback(manager.close)
            for checkpoint in checkpoints:
                manager.put(checkpoint, tiers=(tier,))
        for iteration in range(workload["repeats"] + 1):
            start = iteration % len(modes)
            for mode in modes[start:] + modes[:start]:
                if tier == "ssd":
                    for path in (directory / mode).glob("*.akc"):
                        with path.open("rb") as file:
                            os.posix_fadvise(
                                file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED
                            )
                sample = _trial(
                    model, managers[mode], prompts, prefix, chunk, first, second, mode
                )
                if iteration:
                    samples[mode].append(sample)
    for mode, runs in samples.items():
        seconds = median(r["seconds"] for r in runs)
        label = f"{tier}-{mode}-b{len(prompts)}-p{prefix}"
        print(label, round(seconds * 1000, 2), "ms", runs[0]["decision"], flush=True)
        yield (
            label,
            dict(
                batch=len(prompts),
                prompt_tokens=prefix + chunk,
                cached_tokens=prefix,
                prompt_tokens_computed=chunk,
                completion_tokens=1,
                output_ids=first,
                verified_decode_ids=second,
                ttft_seconds=seconds,
                total_seconds=seconds,
                restored_bytes=runs[0]["restored_bytes"],
                samples=runs,
            ),
        )


def compare(model, workload, *, ssd_root=None):
    results = {}
    chunk = workload["suffix_tokens"]
    for batch in workload["batches"]:
        for prefix in workload["prompt_tokens"]:
            if batch > model.capacity or prefix + chunk + 1 > model.context:
                raise ValueError("restore workload exceeds the compiled program")
            prompts = synthetic_prompts(model.config.vocab, batch, prefix + chunk)
            reference = _prefixes(model, prompts, prefix, chunk)
            for tier in workload["tiers"]:
                with TemporaryDirectory(dir=ssd_root) as directory:
                    results.update(
                        _compare(
                            model,
                            workload,
                            tier,
                            Path(directory),
                            prompts,
                            prefix,
                            reference,
                        )
                    )
            del reference
    return asdict(CacheConfig(**workload.get("calibration", {}))), results
