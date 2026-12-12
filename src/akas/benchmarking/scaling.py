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


def sweep(executor, lengths, *, ssd_root=None, kv_dtype=""):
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
            device, lambda: executor.prefill([slot], [prompt], chunk=2048)[0]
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
