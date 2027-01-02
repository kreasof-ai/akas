"""Cold/warm/tier cache measurements with scheduler-visible accounting."""

import json
from functools import cache
from pathlib import Path
import subprocess
import sys
import threading


def _gpu_memory_used():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return max(int(value) for value in result.stdout.split()) * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _allocated_device_bytes(device):
    buffers = getattr(device, "_buffers", None)
    if buffers is None:
        return 0
    total = 0
    for buffer in tuple(buffers):
        if getattr(buffer, "memory_kind", None) == "mapped_host":
            continue
        total += int(getattr(buffer, "nbytes", 0))
    return total


def peak_rss_bytes():
    """Process high-water mark, including the Windows peak working set."""
    if sys.platform != "win32":
        import resource

        scale = 1 if sys.platform == "darwin" else 1024
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale

    return _windows_rss_reader()()


@cache
def _windows_rss_reader():
    import ctypes as ct
    from ctypes import wintypes

    class Counters(ct.Structure):
        # PROCESS_MEMORY_COUNTERS ends with seven additional SIZE_T fields.
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ct.c_size_t),
            ("remaining", ct.c_size_t * 7),
        ]

    api = ct.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.argtypes = []
    api.GetCurrentProcess.restype = wintypes.HANDLE
    query = api.K32GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ct.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL

    def read():
        counters = Counters(ct.sizeof(Counters))
        if not query(api.GetCurrentProcess(), ct.byref(counters), counters.cb):
            raise ct.WinError(ct.get_last_error())
        return counters.PeakWorkingSetSize

    return read


class PeakMemory:
    """Sample device occupancy while preserving an allocation-only fallback."""

    def __init__(self, device):
        self.device = device
        self.peak = _allocated_device_bytes(device)
        self.host_peak = peak_rss_bytes()
        self.stopped = threading.Event()
        self.thread = None

    def _sample(self):
        while not self.stopped.is_set():
            used = _gpu_memory_used()
            if used is not None:
                self.peak = max(self.peak, used)
            self.peak = max(self.peak, _allocated_device_bytes(self.device))
            self.host_peak = max(self.host_peak, peak_rss_bytes())
            self.stopped.wait(0.01)

    def __enter__(self):
        if self.device is not None:
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *error):
        self.stopped.set()
        if self.thread is not None:
            self.thread.join()
        self.peak = max(self.peak, _allocated_device_bytes(self.device))
        self.host_peak = max(self.host_peak, peak_rss_bytes())


def request_metrics(request, *, cache=None, computed_tokens=0, started=None):
    """Timing and byte metrics for one completed scheduler request."""
    finished = request.finished_at
    first = request.first_token_at
    if finished is None or first is None:
        raise ValueError("request did not produce tokens")
    start = request.submitted_at if started is None else started
    restored = 0 if cache is None else int(cache.stats.get("restored_bytes", 0))
    admitted = request.admitted_at or start
    prefill_seconds = max(0.0, first - admitted)
    decode_tokens = max(0, len(request.output) - 1)
    return dict(
        prompt_tokens=len(request.prompt),
        completion_tokens=len(request.output),
        prompt_tokens_computed=int(computed_tokens),
        cached_tokens=int(request.cached_tokens),
        restored_bytes=restored,
        queue_seconds=max(0.0, admitted - start),
        prefill_seconds=prefill_seconds,
        prefill_tokens_per_second=(
            int(computed_tokens) / prefill_seconds
            if computed_tokens and prefill_seconds > 0
            else 0.0
        ),
        ttft_seconds=max(0.0, first - start),
        decode_seconds=max(0.0, finished - first),
        decode_tokens_per_second=(
            decode_tokens / (finished - first) if finished > first else 0.0
        ),
        total_seconds=max(0.0, finished - start),
        throughput_tokens_per_second=(
            len(request.output) / (finished - start) if finished > start else 0.0
        ),
    )


def measure_request(engine, prompt, *, max_tokens, monitor_memory=True):
    """Submit one request, drain its owner-thread scheduler, and measure it."""
    if not prompt:
        raise ValueError("cache benchmark prompt must be nonempty")
    cache = getattr(engine, "cache", None)
    before_computed = engine.scheduler.stats["prefill_tokens"]
    before_restored = 0 if cache is None else cache.stats["restored_bytes"]
    request = engine.submit(list(prompt), max_tokens=max_tokens)
    with PeakMemory(getattr(engine.model, "device", None) if monitor_memory else None) as peak:
        while engine.step():
            pass
    if request.finished_at is None:
        raise RuntimeError("cache benchmark request did not finish")
    result = request_metrics(
        request,
        cache=cache,
        computed_tokens=engine.scheduler.stats["prefill_tokens"] - before_computed,
    )
    result["restored_bytes"] = (
        0 if cache is None else cache.stats["restored_bytes"] - before_restored
    )
    result["peak_gpu_bytes"] = peak.peak
    result["peak_host_rss_bytes"] = peak.host_peak
    result["cache_ram_bytes"] = 0 if cache is None else cache.ram.nbytes
    result["cache_ssd_bytes"] = (
        0 if cache is None or cache.ssd is None else cache.ssd.nbytes
    )
    result["output_ids"] = list(request.output)
    return result


def compare_tiers(factories, prompt, *, max_tokens, warmup=True, turns=1):
    """Run cold and warmed tiers using caller-provided engine factories.

    ``factories`` maps tier names to context managers that yield an open
    Engine. A GPU/RAM/SSD factory should isolate its tier from the other
    warm configurations so the reported hit source is unambiguous.
    """
    if type(turns) is not int or turns < 1:
        raise ValueError("cache comparison turns must be positive")
    results = {}
    for tier, factory in factories.items():
        with factory() as engine:
            if warmup:
                warm_prompt = prompt
                if tier == "cold":
                    vocab = engine.model.config.vocab
                    warm_prompt = [
                        (int(token) + 1) % vocab for token in prompt
                    ]
                measure_request(engine, warm_prompt, max_tokens=max_tokens)
            current = list(prompt)
            for turn in range(turns):
                row = measure_request(engine, current, max_tokens=max_tokens)
                row["tier"] = tier
                row["turn"] = turn + 1
                key = tier if turns == 1 else f"{tier}-turn{turn + 1}"
                results[key] = row
                current = current + row["output_ids"]
    return results


def record(history, metadata, results, *, dependency_sources=None, change=None, recorder=None):
    """Persist cache measurements through the canonical forensic Recorder."""
    from akas.benchmarking.history import Recorder

    recorder = recorder or Recorder(
        history,
        metadata,
        dependency_sources=dependency_sources,
        change=change,
        kind="configuration",
    )
    rows = []
    for tier, metrics in results.items():
        row = {
            key: value for key, value in metrics.items() if key != "tier"
        }
        # Match by both turn and prompt geometry, even if one tier returned
        # a different sequence length on a previous turn.
        _, sep, suffix = tier.partition("-")
        cold = results.get("cold" + sep + suffix)
        mismatch = cold is not None and cold.get("output_ids") != row.get("output_ids")
        if mismatch:
            row["error"] = "generated token IDs differ from the cold run"
        rows.append(
            dict(
                case=dict(
                    batch=metrics.get("batch", 1),
                    prompt=metrics["prompt_tokens"],
                    generated=metrics["completion_tokens"],
                    depth=int(metrics.get("cached_tokens", 0)),
                    mixed=False,
                ),
                status="error" if mismatch else "ok",
                tier=tier,
                **row,
            )
        )
    report = dict(
        schema="akas.cache-benchmark.v1",
        metadata=dict(metadata),
        results=rows,
    )
    recorder.update(report, final=True)
    return recorder


def load_workload(path):
    path = Path(path)
    data = json.loads(path.read_text())
    if data.get("schema") != "akas.cache-workload.v1":
        raise ValueError("unsupported cache workload")
    return data
