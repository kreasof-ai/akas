# Automatic prefix checkpoints

`akas.cache` owns checkpoint identity, exact token-prefix lookup, request-slot
reuse, and GPU/RAM/SSD placement. The executor owns live state; Tensor remains a
generic buffer/transfer runtime.

## Enable

```python
from akas import Engine, EngineConfig
from akas.cache import CacheConfig

cache = CacheConfig(
    namespace="tenant-a",
    model=None,                 # defaults to checkpoint/program identity
    gpu_slots=2,                # retained prompt/turn slots
    gpu_bytes=None,             # optional byte budget
    ram_bytes=8 * 1024**3,
    ssd_path="/var/cache/akas",
    ssd_bytes=64 * 1024**3,
    policy="value",             # prefill tokens saved per byte, or "lru"
    prefill_tokens_per_second=None,  # enables fetch-vs-recompute gating
)
engine = Engine(model, config=EngineConfig(), cache=cache)
```

`cache=None` preserves the historical empty-cache lifecycle. The serving
factory can pass `cache=` to `akas.optimization.deployment.service`, or set
`EngineConfig.cache`.

## Lifecycle

1. Prefill completes. AKAS exports that request's committed prompt boundary
   before decode advances recurrent state.
2. Completion exports the turn boundary (the last emitted token is still the
   pending next input). Prompt state is therefore reusable by repeated prompts;
   recurrent state is never rolled back.
3. Warm GPU slots are retained and reclaimed by generation. Otherwise the
   longest exact prefix is restored from RAM/SSD into a free slot.
4. RAM/SSD eviction is byte-bounded. RAM eviction demotes to SSD. SSD files are
   written to a temporary file, `fsync`ed, and atomically renamed; a startup
   scan indexes only committed files.

The checkpoint layout is slot-major and includes every persistent state buffer:
full/sliding KV, quantization scales and SealKV metadata, convolution or
recurrent state, positions, and any proposer state. SealKV bytes are copied as
opaque storage and are not decoded/re-encoded between tiers.

## Fetch versus recompute

When `prefill_tokens_per_second` is set, admission uses arXiv:2610.21500v1
Eq. (1):

```
T_recompute = n / R
T_load      = T0 + n*s/B
B*          = s*R
n_min       = R*T0 / (1 - B*/B)    when B > B*
```

`T0` and `B` are tier-specific. A slow remote/SSD tier can therefore be skipped
in favor of recomputation. `CostModel.queue_utilization()` exposes the paper's
synchronous-loader stability check.

## Benchmark

`akas cache-bench` uses the versioned `multi-turn-cache-v1` workload and records
through `Recorder`. It reports prompt tokens actually computed, cached/restored
bytes, queue delay, TTFT, prefill tokens/s, decode tokens/s, end-to-end output
throughput, and peak GPU/host memory for cold, GPU-resident, RAM-restored, and
SSD-restored requests, including the multi-turn continuation. Cold runs perform
an untimed setup request first; their rates remain specific to the configured
request shape and are not canonical peak-throughput claims.

For RAM/SSD partial-prefix hits, AKAS restores the small recurrent/linear state
first and streams KV by transformer layer. A bounded prefetch window (five
layers by default) overlaps pinned-memory HtoD copies with earlier-layer
compute, while CUDA graph segments are captured before replay. Small state is
also kept in a byte-bounded GPU pool; the backend retains a fallback copy.
Streaming defaults to SSD-tier hits with at least 256 suffix tokens; RAM hits,
short suffixes, and compressed KV below 32 MiB use the faster full restore.
