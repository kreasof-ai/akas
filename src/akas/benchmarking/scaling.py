"""Prefix-length scaling for cold prefill and tiered restore latency."""

from pathlib import Path
import shutil
import tempfile
import time

from akas.benchmarking.cache import PeakMemory
from akas.cache import CacheConfig, CacheManager
from akas.requests import Request


def timed(device, action):
    with PeakMemory(device) as peak:
        start = time.perf_counter()
        value = action()
        elapsed = time.perf_counter() - start
    return value, elapsed, peak.peak, peak.host_peak


def _row(
    *,
    length,
    computed,
    cached,
    restored,
    seconds,
    token,
    gpu_peak,
    host_peak,
    kv_dtype,
):
    return dict(
        prompt_tokens=length,
        completion_tokens=1,
        prompt_tokens_computed=computed,
        cached_tokens=cached,
        restored_bytes=restored,
        queue_seconds=0.0,
        prefill_seconds=seconds if computed else 0.0,
        prefill_tokens_per_second=(computed / seconds if computed else 0.0),
        ttft_seconds=seconds,
        decode_seconds=0.0,
        decode_tokens_per_second=0.0,
        total_seconds=seconds,
        throughput_tokens_per_second=1.0 / seconds,
        peak_gpu_bytes=gpu_peak,
        peak_host_rss_bytes=host_peak,
        kv_dtype=kv_dtype,
        output_ids=[int(token)],
    )


def sweep(executor, lengths, *, ssd_root=None, kv_dtype="", prefill_chunk=2048):
    """Measure cold prefill and GPU/RAM/SSD full-prefix restore.

    The longest prompt can fill the compiled context exactly; that case is
    prefill-only because no generated token can follow it.
    """
    lengths = [int(length) for length in lengths]
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("scaling lengths must be positive")
    if any(length > executor.context for length in lengths):
        raise ValueError("scaling lengths exceed the compiled context")
    device = executor.device
    # Warm every compiled prefill geometry, including the state-only graph
    # used for intermediate chunks, before taking cold measurements.
    records = getattr(executor.batches, "records", ())
    if prefill_chunk < 1 or (
        records
        and not any(
            row["phase"] == "prefill" and row["chunk"] == prefill_chunk
            for row in records
        )
    ):
        raise ValueError("scaling requires a compiled prefill chunk")
    for chunk in sorted(
        {int(row["chunk"]) for row in records if row["phase"] == "prefill"}
    ):
        warm_slot = executor.admit()
        executor.positions[warm_slot] = 0
        warm_length = min(2 * chunk, executor.context)
        executor.prefill([warm_slot], [[1] * warm_length], chunk=chunk)
        executor.release(warm_slot)
    # Position-zero prefill has its own dense-attention phase.  Warm it with a
    # single full chunk so the first cold measurement excludes frame setup.
    for chunk in sorted(
        {int(row["chunk"]) for row in records if row["phase"] == "prefill_start"}
    ):
        warm_slot = executor.admit()
        executor.positions[warm_slot] = 0
        warm_length = min(chunk, executor.context)
        executor.prefill([warm_slot], [[1] * warm_length], chunk=chunk)
        executor.release(warm_slot)
    results = {}
    for length in lengths:
        prompt = [(index * 7 + 1) % 1000 for index in range(length)]
        request = Request(prompt, 1)
        slot = executor.admit()
        executor.positions[slot] = 0
        request.slot = slot
        request.offset = 0
        token, cold, gpu_peak, host_peak = timed(
            device, lambda: executor.prefill([slot], [prompt], chunk=prefill_chunk)[0]
        )
        request.output = [token]
        source = CacheManager(executor, CacheConfig(gpu_slots=0, ram_bytes=4 * 1024**3))
        key = source.capture_prompt(executor, request, token)
        checkpoint = source.get(key)[0]
        source.discard(key)
        source.close()
        executor.release(slot)
        results[f"cold-p{length}"] = _row(
            length=length,
            computed=length,
            cached=0,
            restored=0,
            seconds=cold,
            token=token,
            gpu_peak=gpu_peak,
            host_peak=host_peak,
            kv_dtype=kv_dtype,
        )

        gpu = CacheManager(executor, CacheConfig(gpu_slots=1, ram_bytes=0))
        gpu.put(checkpoint, tiers=())
        gpu.warm_gpu(checkpoint)
        request = Request(prompt, 1)
        (slot, token), elapsed, gpu_peak, host_peak = timed(
            device, lambda: gpu.admit(executor, request)
        )
        executor.release(slot)
        results[f"gpu-p{length}"] = _row(
            length=length,
            computed=0,
            cached=length,
            restored=0,
            seconds=elapsed,
            token=token,
            gpu_peak=gpu_peak,
            host_peak=host_peak,
            kv_dtype=kv_dtype,
        )
        gpu.close()

        ram = CacheManager(executor, CacheConfig(gpu_slots=0, ram_bytes=4 * 1024**3))
        ram.put(checkpoint, tiers=("ram",))
        request = Request(prompt, 1)
        (slot, token), elapsed, gpu_peak, host_peak = timed(
            device, lambda: ram.admit(executor, request)
        )
        executor.release(slot)
        results[f"ram-p{length}"] = _row(
            length=length,
            computed=0,
            cached=length,
            restored=ram.stat("restored_bytes"),
            seconds=elapsed,
            token=token,
            gpu_peak=gpu_peak,
            host_peak=host_peak,
            kv_dtype=kv_dtype,
        )
        ram.close()

        directory = (
            Path(ssd_root) / f"p{length}"
            if ssd_root is not None
            else Path(tempfile.mkdtemp(prefix=f"akas-scale-{length}-"))
        )
        ssd = CacheManager(
            executor,
            CacheConfig(
                gpu_slots=0,
                ram_bytes=0,
                ssd_path=str(directory),
                ssd_bytes=4 * 1024**3,
            ),
        )
        ssd.put(checkpoint, tiers=("ssd",))
        request = Request(prompt, 1)
        (slot, token), elapsed, gpu_peak, host_peak = timed(
            device, lambda: ssd.admit(executor, request)
        )
        executor.release(slot)
        results[f"ssd-p{length}"] = _row(
            length=length,
            computed=0,
            cached=length,
            restored=ssd.stat("restored_bytes"),
            seconds=elapsed,
            token=token,
            gpu_peak=gpu_peak,
            host_peak=host_peak,
            kv_dtype=kv_dtype,
        )
        ssd.close()
        if ssd_root is None:
            shutil.rmtree(directory, ignore_errors=True)
        print(
            length,
            f"cold={cold:.4f}",
            f"gpu={results[f'gpu-p{length}']['ttft_seconds']:.4f}",
            f"ram={results[f'ram-p{length}']['ttft_seconds']:.4f}",
            f"ssd={results[f'ssd-p{length}']['ttft_seconds']:.4f}",
            flush=True,
        )
    return results


def staged_prefill_cost(
    tokens,
    *,
    chunk,
    layers,
    query_heads,
    kv_heads,
    depth,
    query_rows,
    key_rows,
    compute_tflops,
    bandwidth_gbs,
    base_seconds_per_token,
    miss_fraction,
    batch=1,
    prefix=0,
    stage_bandwidth_gbs=None,
):
    """Roofline for full causal QK/PV and staged SealKV, not a benchmark.

    `base_seconds_per_token` excludes attention and staging. `miss_fraction`
    models the share of requested KV tile bytes reaching DRAM after L2 reuse.
    Rates are sustained or peak decimal units as supplied by the caller.
    `stage_bandwidth_gbs` can supply a measured logical rate including
    decompression; otherwise staging is charged at the DRAM bandwidth.
    The attention MMA count includes padded tiles; the useful count does not.
    Cache staging traffic counts logical payload, metadata and workspace bytes,
    not cache-line amplification. Assumes full staged chunks and no dense
    start phase (as in multi-chunk state-only prefill).
    """
    if stage_bandwidth_gbs is None:
        stage_bandwidth_gbs = bandwidth_gbs
    if not 0 <= miss_fraction <= 1 or prefix < 0 or base_seconds_per_token < 0:
        raise ValueError("invalid cache-miss fraction, prefix or base cost")
    if (
        min(
            tokens,
            chunk,
            layers,
            query_heads,
            kv_heads,
            depth,
            query_rows,
            key_rows,
            compute_tflops,
            bandwidth_gbs,
            stage_bandwidth_gbs,
            batch,
        )
        <= 0
        or query_heads % kv_heads
    ):
        raise ValueError("invalid model geometry or hardware rate")
    if tokens % chunk or depth != 64 or chunk < 512:
        raise ValueError("expected full staged SealKV chunks with depth 64")
    pairs = tokens * (2 * prefix + tokens + 1) // 2
    useful = batch * layers * query_heads * 4 * depth * pairs
    tiles = stage_rows = history = sinks = 0
    group = 4 * key_rows
    for offset in range(0, tokens, chunk):
        size = min(chunk, tokens - offset)
        start = prefix + offset
        stage_rows += (start + size + 511) // 512 * 512
        history += start
        sinks += min(start, 128)
        for row in range(0, size, query_rows):
            end = start + min(row + query_rows, size)
            tiles += (end + group - 1) // group * group
    kv_reads = batch * layers * query_heads * 4 * depth * tiles
    issued = query_rows * kv_reads
    # By the time the stage runs, a full chunk has sealed all non-sink
    # history. Count the allocated 72-byte mean record and flag per block.
    planes = batch * layers * kv_heads * 2
    compressed = planes * (
        (history - sinks) * (depth / 2 + 2 + 73 / 16) + sinks * depth * 2
    )
    workspace = planes * stage_rows * depth * 2
    stage = compressed + planes * tokens * depth * 4 + workspace
    compute = issued / (compute_tflops * 1e12)
    transfer = kv_reads * miss_fraction / (bandwidth_gbs * 1e9)
    stage_transfer = stage / (stage_bandwidth_gbs * 1e9)
    base = batch * tokens * base_seconds_per_token
    return dict(
        useful_flops=useful,
        issued_flops=issued,
        kv_tile_bytes=kv_reads,
        stage_bytes=stage,
        history_bytes=compressed,
        workspace_bytes=workspace,
        compute_seconds=compute,
        kv_seconds=transfer,
        staging_seconds=stage_transfer,
        base_seconds=base,
        projected_tokens_per_second=batch
        * tokens
        / (base + stage_transfer + max(compute, transfer)),
    )
