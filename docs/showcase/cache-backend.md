# Tiered prefix caching on SWE-bench

[All showcases](README.md) · [Cache internals](../../src/akas/cache/README.md)

**LFM2.5-24B-A2B-FP8 · SealKV · one NVIDIA L40S · 64 serving slots**

At 128 users, AKAS reused **88.8 million of 92.7 million prompt tokens**.
With a 16 GiB RAM tier, RAM supplied 3,954 of 4,219 requests and local NVMe
supplied 70. The median request waited **24.96 seconds** for a serving slot,
down from 77.31 seconds in the previous 8 GiB configuration.

![Share of requests by cache tier. RAM supplied most hits at every cohort. At 128 users, RAM supplied 93.7% and local NVMe supplied 1.7%.](../assets/cache-backend/tiers.svg)

## What the cache restored

Each run started with an empty cache: one GPU checkpoint slot, 16 GiB of RAM
and 64 GiB of local EC2 NVMe instance storage. The 64 serving slots are
separate from the GPU checkpoint slot. Successful reuse refreshes recency
for LRU eviction.

| Logical users | GPU hits | RAM hits | NVMe hits | Misses | Prompt tokens reused | Restore failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 53 | 83 | 0 | 1 | 94.63% | 0 |
| 32 | 208 | 719 | 0 | 1 | 94.40% | 0 |
| 128 | 194 | 3,954 | 70 | 1 | 95.78% | 0 |

A hit can cover part of a prompt. The hit counts identify the tier chosen
per request; reuse divides cached tokens by all prompt tokens. At 128 users,
these hits accounted for 497 GiB of logical checkpoint restores. Physical
disk reads can differ because the OS caches pages.

Checkpoints include KV, scales, SealKV metadata, recurrent and convolution
state, positions and ring state. A separate 64 MiB GPU pool holds small
state. For a partial hit, the executor uses the actual prefill batch to
choose between a bulk upload and [streaming KV in layer groups](../../src/akas/cache/README.md#batched-layer-restore)
while computing the uncached suffix.

## Where the time went

The replay now uses the B64 decode program and a 16 GiB RAM tier. The
comparisons below include both changes; they are not kernel-only speedups.

| Users | Requests | Wall before | Wall now | Reduction | Requests/s | Generated tokens | Output tok/s | Mean outstanding | Mean active decode rows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 137 | 6.97 min | **5.98 min** | 14.3% | 0.382 | 26,258 | 73.2 | 1.62 | 1.81 |
| 32 | 928 | 20.85 min | **14.13 min** | 32.2% | 1.095 | 176,516 | 208.2 | 17.80 | 11.24 |
| 128 | 4,219 | 76.12 min | **47.30 min** | 37.9% | 1.487 | 739,646 | 260.6 | 83.56 | 31.89 |

Rates use the full replay wall time, including recorded gaps and the tail
as users finish, excluding model startup. Mean outstanding requests include
queued time. Active decode rows are averaged over decode rounds only.

| Users | Decode tok/s, full wall | Decode tok/s, active intervals | Duration-weighted per stream |
| ---: | ---: | ---: | ---: |
| 4 | 72.85 | 112.05 | 48.79 |
| 32 | 207.12 | 224.01 | 12.24 |
| 128 | 259.15 | 282.91 | 5.08 |

At 128 users, duration-weighted per-stream throughput was 5.40 tok/s in the
previous run. B64 keeps more streams active concurrently, so aggregate decode
throughput rises even though this per-stream measure declines.

| Users | Queue p50 / p95 | Time to first token p50 / p95 | Median time to first token after queue |
| ---: | ---: | ---: | ---: |
| 4 | 3 / 121 ms | 200 / 671 ms | 186 ms |
| 32 | 40 / 399 ms | 336 / 1,085 ms | 241 ms |
| 128 | 24.96 / 33.55 s | 25.64 / 33.99 s | 411 ms |

At 128 users, queueing still accounted for **96.4% of aggregate time to first
token**, compared with 99.0% before. The last column subtracts queue time for
each request before taking the median. It includes admission, restoration,
prefill and delivery of the first token.

<details>
<summary>Physical decode batch sizes (% of rounds) and row occupancy</summary>

| Users | B1 | B2 | B4 | B8 | B16 | B32 | B64 | Occupancy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 59.03% | 12.45% | 28.51% | — | — | — | — | 91.6% |
| 32 | 23.85% | 9.77% | 6.72% | 15.84% | 11.10% | 32.71% | — | 79.1% |
| 128 | 36.72% | 1.04% | 1.95% | 2.39% | 4.06% | 5.70% | 48.13% | 94.0% |

The scheduler picks the smallest compiled batch that fits the active rows.
Occupancy is the fraction of launched rows doing useful work, including
padding in the denominator. It is not a GPU utilization measurement.

</details>

## Long-context decode tuning

The B64 program retains the archived non-attention schedules and tunes only
decode attention and merge. B8 through B64 use 128 KV partitions and the
tensor-core SealKV implementation. All 1,250 non-attention binary references
were retained byte-for-byte, and every selected non-attention schedule matches
the archived seed.

| Batch | 2K decode tok/s, before → now | 20K decode tok/s, before → now |
| ---: | ---: | ---: |
| B16 | 628.6 → 578.7 (−8.0%) | 361.1 → **432.9** (+19.9%) |
| B32 | 904.4 → 814.5 (−10.0%) | 432.6 → **547.3** (+26.5%) |
| B64 | — → 1,241.0 | — → **693.7** |

These are fixed-batch streaming results with 128 outputs, one warmup and three
repeats. The short-context regressions are real; the selected program targets
the 15K–40K trace traffic. B64 had no geometry in the previous program.

The deployed decode geometries passed **33,386,496 full-context checks with
zero mismatches**. The exact partial and merge binaries also passed independent
unsplit FP64 attention checks on ragged positions, nonzero BF16 sink/ring
state, means and scales: **260,096 outputs with zero mismatches**.

## Replay protocol and evidence

The [frozen workload](../../src/akas/benchmarking/workloads/cache-swebench-v1.json)
selects nested cohorts with peak prompts of 15,000–40,000 tokens from the
[LMCache Agentic Dataset Collection](https://huggingface.co/buckets/ChavyvAkvar/lmcache-agentic-traces-bucket)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Each user runs
one session, waiting the recorded gap after the previous final token.
No repository operations or tools run during replay.

Each streaming `/generate` request runs inference for the recorded output
length with EOS ignored. The next turn uses the recorded history. Only an
exact matching prefix of committed state can be reused. All 5,284 requests
matched the frozen prompt hashes and output lengths. This measures serving
under trace traffic, not SWE-bench task accuracy or agreement of generated text.

**December 13, 2026 records:** [4 users][four] · [32 users][thirty-two] ·
[128 users][full] · [B64 build settings and schedules][build] ·
[Full-context checks][checks] · [Ragged FP64 checks][fp64] ·
[B16/B32 streaming][stream-small] · [B64 streaming][stream-wide]

The [earlier 32-slot, 8 GiB runs][prior-runs] are the comparison baseline.
Its [warm rebuild][warm] took 95.9 seconds after a 37 min 6 s compiler-cache
migration. All 1,230 kernel references matched byte for byte, with zero new
CUDA images. These build times are separate from replay timing.

<details>
<summary>Rebuild the 64-slot program and replay all three cohorts</summary>

From the repository root, follow [setup](../../README.md#getting-started)
and the [trace preparation steps](../benchmarking.md#replay-swe-bench-cache-traffic)
through `cache-prepare`. Keep `CKPT`, `TRACES`, `TENSOR` and `TENSOR_NVRTC_HOME` set.
On an L40S, use the archived schedule inputs and search settings to build a
fresh program. Search can select different binaries on a new run.

```sh
export RUN=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261213144614217639-5b1f31bf)
export BUNDLE=build/showcase-sealkv-replay64
uv run --no-sync python - <<'PY'
import json, os
from pathlib import Path
from akas.compilation import compile_checkpoint
from akas.compilation.tuning import SearchSettings
from akas.models.lfm2.model import LFM2MoE
from tensor.compiler.search import ScheduleProfile

run = Path(os.environ["RUN"])
meta = json.loads((run / "run.json").read_text())["metadata"]
seed = ScheduleProfile(json.loads((run / "schedule-input.json").read_text()))
assert seed.sha256 == meta["seed"]
settings = {**meta["search_settings"], "only": tuple(meta["search_settings"]["only"])}
compile_checkpoint(
    LFM2MoE, Path(os.environ["CKPT"]), Path(os.environ["BUNDLE"]),
    checkpoint_options={"tokenizer": False}, scratch_arena=True,
    search=True, schedules=seed, search_settings=SearchSettings(**settings),
    **{key: meta[key] for key in ("geometries", "max_requests", "max_context",
                                  "provider", "target", "model_options", "policy")},
)
PY
```

Set `SSD` to a writable directory on the local NVMe mount. Each invocation
uses a fresh private directory. The workload selects 2,048-token prefill chunks
within the program's 40,960-token context.

```sh
export SSD=/mnt/sagemaker-nvme/replay-cache
for users in 4 32 128; do
  uv run --no-sync akas cache-bench --definition akas.models.lfm2.model:LFM2MoE \
    --checkpoint "$CKPT" --bundle "$BUNDLE" \
    --config '{"checkpoint_options":{"tokenizer":false}}' \
    --trace "$TRACES/swebench-v1.jsonl" --users "$users" --trace-gaps \
    --cache-options '{"gpu_slots":1}' --ram-bytes 17179869184 \
    --ssd-bytes 68719476736 --ssd-path "$SSD" \
    --tensor-source "$TENSOR" --history build/replay64-history
done
```

</details>

[four]: https://github.com/kreasof-ai/akas/blob/06bc46300a47770ce7a7e4f503af2e38256c8594/benchmarks/runs/20261213153441942336-fbe3eb41/report.json
[thirty-two]: https://github.com/kreasof-ai/akas/blob/06bc46300a47770ce7a7e4f503af2e38256c8594/benchmarks/runs/20261213154358980713-a7ea5abd/report.json
[full]: https://github.com/kreasof-ai/akas/blob/06bc46300a47770ce7a7e4f503af2e38256c8594/benchmarks/runs/20261213155840778927-945a6654/report.json
[build]: https://github.com/kreasof-ai/akas/tree/854c09706d90c5743672a2464dedd5426c671251/benchmarks/runs/20261213144614217639-5b1f31bf
[checks]: https://github.com/kreasof-ai/akas/blob/854c09706d90c5743672a2464dedd5426c671251/benchmarks/runs/20261213145645019397-ac71d313/report.json
[fp64]: https://github.com/kreasof-ai/akas/blob/854c09706d90c5743672a2464dedd5426c671251/benchmarks/runs/20261213150526667034-79e28ca6/report.json
[stream-small]: https://github.com/kreasof-ai/akas/blob/854c09706d90c5743672a2464dedd5426c671251/benchmarks/runs/20261213145745074748-45593057/report.json
[stream-wide]: https://github.com/kreasof-ai/akas/blob/854c09706d90c5743672a2464dedd5426c671251/benchmarks/runs/20261213151148726050-3ceb356d/report.json
[prior-runs]: https://github.com/kreasof-ai/akas/tree/20663b87e03dcd5497c2ec2dbdf78e1eec0e9d5e/benchmarks/runs
[warm]: https://github.com/kreasof-ai/akas/blob/558cfc1c2f5d3fa3879c782364ab7d2b50158a47/benchmarks/runs/20261213123819914837-947875b3/run.json