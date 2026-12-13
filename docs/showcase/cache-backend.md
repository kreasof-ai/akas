# Tiered prefix caching on SWE-bench

[All showcases](README.md) · [Cache internals](../../src/akas/cache/README.md)

**LFM2.5-24B-A2B-FP8 · SealKV · one NVIDIA L40S · 32 serving slots**

At 128 users, AKAS reused **88.9 million of 92.7 million prompt tokens**.
Local NVMe supplied a prefix for 3,289 of 4,219 requests. Only one request
missed all three tiers, but the median request still waited **77.31 seconds**
for a serving slot.

![Share of requests by cache tier. RAM supplied most hits at 4 and 32 users. At 128 users, local NVMe supplied 78% of requests.](../assets/cache-backend/tiers.svg)

## What the cache restored

Each run started with an empty cache: one GPU checkpoint slot, 8 GiB of RAM
and 64 GiB of local EC2 NVMe instance storage. The 32 serving slots are
separate from the GPU checkpoint slot. Successful reuse refreshes recency
for LRU eviction.

| Logical users | GPU hits | RAM hits | NVMe hits | Misses | Prompt tokens reused | Restore failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 58 | 78 | 0 | 1 | 94.63% | 0 |
| 32 | 253 | 671 | 3 | 1 | 94.40% | 0 |
| 128 | 45 | 884 | 3,289 | 1 | 95.90% | 0 |

A hit can cover part of a prompt. The hit counts identify the tier chosen
per request; reuse divides cached tokens by all prompt tokens. At 128 users,
NVMe hits accounted for 421 GiB of logical checkpoint restores. Physical
disk reads can differ because the OS caches pages.

Checkpoints include KV, scales, SealKV metadata, recurrent and convolution
state, positions and ring state. A separate 64 MiB GPU pool holds small
state. For a partial hit, the executor uses the actual prefill batch to
choose between a bulk upload and [streaming KV in layer groups](../../src/akas/cache/README.md#batched-layer-restore)
while computing the uncached suffix.

## Where the time went

| Users | Requests | Wall time | Requests/s | Generated tokens | Output tok/s | Mean outstanding | Mean active decode rows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 137 | 6.97 min | 0.328 | 26,258 | 62.8 | 1.73 | 1.87 |
| 32 | 928 | 20.85 min | 0.742 | 176,516 | 141.1 | 16.95 | 11.74 |
| 128 | 4,219 | 76.12 min | 0.924 | 739,646 | 162.0 | 91.49 | 26.46 |

Rates use the full replay wall time, including recorded gaps and the tail
as users finish, excluding model startup. Mean outstanding requests include
queued time. Active decode rows are averaged over decode rounds only.

| Users | Queue p50 / p95 | Time to first token p50 / p95 | Median time to first token after queue |
| ---: | ---: | ---: | ---: |
| 4 | 10 / 157 ms | 233 / 764 ms | 207 ms |
| 32 | 54 / 471 ms | 385 / 1,146 ms | 279 ms |
| 128 | 77.31 / 93.31 s | 77.88 / 93.98 s | 485 ms |

At 128 users, queueing accounted for **99.0% of aggregate time to first token**.
The last column subtracts queue time for each request before taking the median.
It includes admission, restoration, prefill and delivery of the first token.

<details>
<summary>Physical decode batch sizes (% of rounds) and row occupancy</summary>

| Users | B1 | B2 | B4 | B8 | B16 | B32 | Occupancy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 59.72% | 6.48% | 33.81% | — | — | — | 90.1% |
| 32 | 19.86% | 11.22% | 10.24% | 13.42% | 10.16% | 35.10% | 79.5% |
| 128 | 8.96% | 2.94% | 1.94% | 2.12% | 2.27% | 81.78% | 98.3% |

The scheduler picks the smallest compiled batch that fits the active rows.
Occupancy is the fraction of launched rows doing useful work, including
padding in the denominator. It is not a GPU utilization measurement.

</details>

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
[128 users][full] · [Build settings and schedules][build] ·
[Full-context checks for the six deployed decode attention kernels][checks]

The [warm rebuild][warm] took 95.9 seconds after a 37 min 6 s compiler-cache
migration. All 1,230 kernel references matched byte for byte, with zero new
CUDA images. These build times are separate from replay timing.

<details>
<summary>Rebuild the 32-slot program and replay all three cohorts</summary>

From the repository root, follow [setup](../../README.md#getting-started)
and the [trace preparation steps](../benchmarking.md#replay-swe-bench-cache-traffic)
through `cache-prepare`. Keep `CKPT`, `TRACES` and `TENSOR_NVRTC_HOME` set.
On an L40S, use the archived schedule inputs and search settings to build a
fresh program. Search can select different binaries on a new run.

```sh
export RUN=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261213101135646923-a97cd2e8)
export BUNDLE=build/showcase-sealkv-replay32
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
compile_checkpoint(
    LFM2MoE, Path(os.environ["CKPT"]), Path(os.environ["BUNDLE"]),
    checkpoint_options={"tokenizer": False}, scratch_arena=True,
    search=True, schedules=seed, search_settings=SearchSettings(**meta["search_settings"]),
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
    --cache-options '{"gpu_slots":1}' --ram-bytes 8589934592 \
    --ssd-bytes 68719476736 --ssd-path "$SSD" --history build/replay32-history
done
```

</details>

[four]: https://github.com/kreasof-ai/akas/blob/20663b87e03dcd5497c2ec2dbdf78e1eec0e9d5e/benchmarks/runs/20261213104912925813-99e000f3/report.json
[thirty-two]: https://github.com/kreasof-ai/akas/blob/20663b87e03dcd5497c2ec2dbdf78e1eec0e9d5e/benchmarks/runs/20261213105725999178-7af82e22/report.json
[full]: https://github.com/kreasof-ai/akas/blob/20663b87e03dcd5497c2ec2dbdf78e1eec0e9d5e/benchmarks/runs/20261213111932317008-7f6824ff/report.json
[build]: https://github.com/kreasof-ai/akas/tree/20663b87e03dcd5497c2ec2dbdf78e1eec0e9d5e/benchmarks/runs/20261213101135646923-a97cd2e8
[checks]: https://github.com/kreasof-ai/akas/blob/20663b87e03dcd5497c2ec2dbdf78e1eec0e9d5e/benchmarks/runs/20261213104841923508-29fa5223/report.json
[warm]: https://github.com/kreasof-ai/akas/blob/558cfc1c2f5d3fa3879c782364ab7d2b50158a47/benchmarks/runs/20261213123819914837-947875b3/run.json
