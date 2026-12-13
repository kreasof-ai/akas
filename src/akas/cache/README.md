# Workload and prefix checkpoints

`akas.cache` shares byte budgets, LRU/value eviction, promotion, SSD recovery,
and checkpoint spacing across adapters. A workload declares what is safe to
reuse. Registration alone does not imply causal or deterministic execution.

## Array workloads

`WorkloadCache` takes named numeric arrays and uses RAM and SSD. It needs no
tokenizer, prediction, request slot, or KV layout. Each SSD directory has one
active owner. Pass a `CacheConfig` as `cache=` to either audio service:

- **Voice Isolator** reuses complete enhancement windows before crossfading.
- **Qwen3 ASR** reuses embeddings of complete log-Mel windows before language
  conditioning. Changing a single frame invalidates its entire window.

Both adapters bind the forward index, weight file digests and device identity.
`profile=True` bypasses reuse so the phase timings measure execution.

For another deterministic transform, include every dependency in the execution
identity or named inputs. For example, a stochastic phase would also require
the exact RNG state. Prefer caching deterministic conditioning instead.

```python
from akas.cache import CacheConfig, WorkloadCache

cache = WorkloadCache(
    CacheConfig(ram_bytes=64 << 20), identity=program_and_weights_digest
)
try:
    conditioning = cache.phase(
        "image-encoder-v1",
        {"pixels": pixels},
        {"features": ((256, 768), "float32")},
        lambda: {"features": encode(pixels)},
    )["features"]
finally:
    cache.close()
```

`phase` keys cover the full logical C-order bytes, dtype, shape and name of
each input and the declared output layout. `recompute_seconds=` enables
fetch-versus-recompute selection. The `akas.array-checkpoint.v1` manifest
stores checksummed outputs and the input digest. Hits return writable copies.

For a causal reduction, `advance(state, block, offset)` must return **all**
state needed to resume, including any history, phase, RNG or accumulated
result. The initial state defines the fixed layout. Use leading-axis units
such as samples, frames or simulation steps:

```python
import numpy as np
from akas.cache import CacheConfig, WorkloadCache


def advance(state, block, offset):
    for frame in block:
        state["memory"] *= np.float32(0.9)
        state["memory"] += frame
    return state


cache = WorkloadCache(CacheConfig(), identity="smoother-f32-v1")
try:
    result = cache.reduce(
        "smoother-v1",
        frames,
        {"memory": np.zeros(frames.shape[1:], np.float32)},
        advance,
        chunk=16,
        units_per_second=measured_frames_per_second,
    )
finally:
    cache.close()
```

The reducer hashes frame prefixes incrementally at stored positions. It
includes the initial state, chunk geometry and optional static `inputs=`.
Short terminal chunks can only satisfy an exact request. The selector
compares saved execution time with tier setup and actual state bytes.
`CacheConfig.spacing()` plans in the same units, reserving the final state.
The scheduler's token minimum and attention calibration do not apply.
GPU slot retention, layer streaming and immutable SealKV extents belong to
the token adapter.

## Token programs

```python
from akas import Engine, EngineConfig
from akas.cache import CacheConfig

cache = CacheConfig(
    namespace="tenant-a",
    model=None,  # defaults to checkpoint/program identity
    gpu_slots=2,  # retained prompt/turn slots
    gpu_bytes=None,  # optional byte budget
    ram_bytes=8 * 1024**3,
    ssd_path="/var/cache/akas",
    ssd_bytes=64 * 1024**3,
    policy="lru",  # or "value" for tokens saved per byte
    checkpoint_interval="auto",  # None disables intermediate checkpoints
    checkpoint_min_tokens=2048,
    checkpoint_expected_hits=1.0,
    prefill_tokens_per_second=None,  # override the base continuation rate
)
engine = Engine(model, config=EngineConfig(), cache=cache)
```

`cache=None` preserves the historical empty-cache lifecycle. The serving
factory can pass `cache=` to `akas.optimization.deployment.service`, or set
`EngineConfig.cache`.

## Lifecycle

1. During prefill, the scheduler publishes selected committed chunk boundaries.
   AKAS exports the final prompt boundary
   before decode advances recurrent state.
2. Completion exports the turn boundary (the last emitted token is still the
   pending next input). Prompt state is therefore reusable by repeated prompts;
   recurrent state is never rolled back.
3. A path-compressed radix tree enumerates exact token-prefix boundaries.
   Choose the greatest net avoided work across GPU/RAM/SSD and cold
   recomputation. A full hit also requires a saved next-token prediction.
4. RAM/SSD eviction is byte-bounded. RAM eviction demotes to SSD. SSD files are
   written to a temporary file, `fsync`ed, and atomically renamed; a startup
   scan indexes only committed files.

### Adaptive state checkpoints

The scheduler observes existing prefill launches; it never subdivides a
forward to meet a checkpoint interval. The interval is a token target. A
fixed positive integer selects the first committed boundary at or beyond
each target. `None` retains prompt and turn boundaries only. `"auto"` uses
`checkpoint_interval()` in `akas.cache.cost` to select a multiple of the
execution budget. Per-request `cache_interval` exposes this choice (zero
means no intermediate captures). Shorter turns and ragged rows can round
the actual boundary up. If 9,500 tokens match and the latest affordable
boundary is 8,192, replay 1,308 matched tokens along with the new suffix.

Let `N` be prompt length, `S` incremental snapshot bytes, `H` projected
reuse count, `W` write bandwidth and `B` fetch bandwidth. The estimated
time saved per extra matched token is `d = 1/R - history_bytes_per_token/B`
at effective continuation rate `R`. Under uniform divergence the continuous
spacing estimate is `sqrt(2*N*S/(H*d*W))`. Compare nearby aligned spacings
using the finite tail, reserve space for the terminal checkpoint, limit
snapshot count by remaining tier capacity, and include a no-snapshot option.
Nonpositive `d` disables intermediate captures. The planner accounts for
the physical ring, headers, small state and a conservative token-vector
allowance. It uses observed hits on the restored parent as a lower bound on
`H`. `checkpoint_write_bandwidth` overrides the chosen tier's read rate for
writes. This is a per-request budget estimate; shared capacity across
requests and serialized file overhead are enforced by the backends.

Reuse moves the selected key to the recent end of retained RAM and SSD
queues and refreshes GPU recency. Demotion skips an existing SSD copy.
RAM/SSD eviction removes a boundary independently of the immutable bytes
still referenced by other boundaries. The SSD directory has a single owner;
recency after restart starts in file modification order.

The checkpoint layout is slot-major and includes every persistent state buffer:
full/sliding KV, quantization scales and SealKV metadata, convolution or
recurrent state, positions, and any proposer state. SealKV bytes are copied as
opaque storage and are not decoded/re-encoded between tiers.

### Compact SealKV checkpoints

For SealKV, the GPU slot has a fixed stride but host checkpoints use the
committed prefix length. `sealkv-prefix-v1` stores the header, occupied BF16
sink/ring rows, and the codes, scales, mean records and flags of every sealed
block. The first write past 384 tokens seals 16 rows. A partial final block
is therefore rounded **up**. Small state, token IDs and auxiliary records
remain complete. For depth 64 the stored bytes per head, layer and K or V
plane are `16 + 128*min(n,384) + 617*ceil(max(n-384,0)/16)`.

Transfers gather/scatter these ranges directly at the physical head strides.
Restore clears unused space on the destination device. Streaming thresholds
and pinned staging use the stored KV size. GPU retention still charges the
whole slot; RAM charges payload bytes and SSD charges the serialized file.
Full-capacity exports and legacy checkpoints use the original full layout.

For scheduled intermediate SealKV checkpoints, the `.akc` file holds only
private state (including the original physical BF16 ring, header, recurrent
state and position), token IDs, auxiliary records and a list of immutable
`.akv` extents. Each extent stores newly occupied sink rows and newly sealed
codes, scales, means and flags across all layers. The extent hash chains the
parent identity, namespace, model, layout, interval, token IDs and encoded
content digest. Reads recompute the offsets from codec geometry; layerwise
restore gathers directly into the pinned group. Every boundary references
its entire extent list and survives removal of earlier manifests. Only
SealKV uses this split; other layouts keep complete state at each boundary.
Engine-created SealKV caches scope identities by resolved prefill chunk
because changing the dense/history split can change outputs.

## Fetch versus recompute

When `prefill_tokens_per_second` is set, admission starts from arXiv:2610.21500v1
Eq. (1):

```
T_recompute = n / R
T_load      = T0 + n*s/B
B*          = s*R
n_min       = R*T0 / (1 - B*/B)    when B > B*
```

`T0` and `B` are tier-specific. A slow remote/SSD tier can therefore be skipped
in favor of recomputation. `CostModel.queue_utilization()` exposes the paper's
synchronous-loader stability check. SealKV uses the indexed checkpoint payload
size for `n*s` unless `kv_bytes_per_token` is set explicitly.
With automatic scheduled SealKV checkpoints the default rate comes from
`streaming_cost`. The selector adds the calibrated attention pair cost,
estimates exposed transfer for the first forward, and compares the GPU
alternative before opening a backend file. Actual layerwise scheduling is
decided after physical batching. Without a cost model, choose the longest
restorable match, preferring GPU then RAM at equal length.

## Benchmark

`akas cache-bench` uses the versioned `multi-turn-cache-v1` workload and records
through `Recorder`. It reports prompt tokens actually computed, cached/restored
bytes, queue delay, TTFT, prefill tokens/s, decode tokens/s, end-to-end output
throughput, and peak GPU/host memory for cold, GPU-resident, RAM-restored, and
SSD-restored requests, including the multi-turn continuation. Cold runs perform
an untimed setup request first; their rates remain specific to the configured
request shape and are not canonical peak-throughput claims.

## Batched layer restore

Admission restores small recurrent/linear state first, from the GPU pool
when available. For a partial-prefix hit the executor decides between bulk
and pipelined KV upload **after** grouping requests into actual forwards.
Only the first forward can hide the initial restore. Full hits, GPU-resident
slots and suffixes shorter than `streaming_min_suffix` (256) bypass this path.
Both RAM and SSD are eligible. `streaming_min_kv_bytes` (32 MiB) counts the
aggregate compact KV payload of the pending slots in that forward.

For an SSD hit too large for RAM promotion, read-only file views keep the
checkpoint alive across atomic replacement or eviction. Admission touches
the manifest, tokens and any required small state. A host worker copies
successive layer groups from the views into two reusable pinned buffers per
slot. SSD read-ahead and page residency are controlled by the OS. Hits that
fit the configured RAM promotion budget are read eagerly, so their subsequent
upload is modeled as RAM. The owner thread issues async DMA and inserts a
CUDA event wait before the first use of each group. A pinned buffer is not
recycled until its previous DMA has finished. With ten equal KV layers and
two layers per group, staging needs 40% of the compact KV bytes; per-slot
allocations retain their high-water mark until cache teardown.

`StreamingCost.estimate(groups, sequences, ssd_bandwidth=...)` returns both
predictions in seconds. Each group supplies `(total_bytes, file_backed_bytes)`
and each executing row supplies `(prior_tokens, query_tokens)`. Let `G` be
the number of groups, `b_i` the group's bytes, and `r_i` its file-backed
bytes divided by estimated SSD bandwidth. Starting with zero ready times:

```
C      = sum(q/R + a*q*(p + (q+1)/2) for p,q in sequences)
bulk   = C + ranges*bulk_range_seconds + sum(r_i + b_i/B_bulk)
host_i = max(host_(i-1), dma_(i-2)) + r_i + b_i/B_stage
dma_i  = max(dma_(i-1), host_i) + b_i/B_DMA
done_i = max(done_(i-1), dma_i) + C/G
stream = setup + G*group_overhead + done_last
```

Stream only if there are multiple groups and `bulk - stream > margin`.
These are steady-state estimates: common admission costs cancel, compute is
assumed evenly distributed, and cold graph capture, allocation and OS cache
effects can change the result. Configure rates in bytes/s and seconds via
`CacheConfig(streaming_cost=StreamingCost(...), ssd_bandwidth=...)`.
`layer_streaming=False` forces bulk; `streaming_cost=None` bypasses the
cost gate but keeps the eligibility thresholds. `executor.last_restore`
reports the latest planned forward's decision and estimated times.

The L40S calibration run `20261213055628250638-3793debe` observed
approximately 11 ms of fixed bulk-vs-stream overhead per compact slot
(640 pageable scatter ranges) and 0.104 seconds/GB of incremental
difference in the compute-limited RAM regime. The effective bulk model
uses 17 µs per range and 7.25 GB/s, allowing for the first of five groups
to stage and upload before compute. These are fitted costs, not hardware
specifications. The holdout workload sets SSD bandwidth to 240 MB/s from
the observed bulk SSD-minus-RAM slope on this filesystem. The generic
configuration still uses the deployment's `ssd_bandwidth` setting.

Use `akas cache-bench --workload src/akas/benchmarking/workloads/cache-layer-streaming-v2.json`
with the usual definition, checkpoint, bundle, SSD path and Tensor source.
The diagnostic compares bulk, streaming and automatic decisions for distinct
prefixes, rotating order and recording all samples after warmup. It times
admission through the continuation prediction, excluding checkpoint creation
and the subsequent verification decode. SSD files get a cache-drop advisory,
not a guarantee of uncached physical I/O. These are not client burst timings.
