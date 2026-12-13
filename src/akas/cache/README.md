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
synchronous-loader stability check. SealKV uses the indexed checkpoint payload
size for `n*s` unless `kv_bytes_per_token` is set explicitly.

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
