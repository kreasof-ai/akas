<p align="center">
  <img src="logo/logo-black.svg#gh-light-mode-only" alt="AKAS" width="420">
  <img src="logo/logo-white.svg#gh-dark-mode-only" alt="AKAS" width="420">
</p>

<h1 align="center">Compiler-first model inference.</h1>

<p align="center">
  <a href="https://deepwiki.com/kreasof-ai/akas"><img src="https://deepwiki.com/badge.svg" alt="Ask DeepWiki"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"></a>
  <a href="https://kreasof.my.id/projects/tensor"><img alt="Documentation" src="https://img.shields.io/website/http/kreasof.my.id/projects/akas.svg?down_color=red&down_message=offline&up_message=online"></a>
</p>


<p align="center">
  Compose models in pure Python, fuse a whole model at compile time. <br> 
  Serve AOT-compiled .tbin programs without PyTorch or TileLang at runtime.
</p>

<p align="center">
  <code>Model Graph</code> → <code>Graph Compiler</code> → <code>akas optimize</code> → <code>akas serve</code>
</p>


AKAS is an inference engine built on [Tensor](https://github.com/kreasof-ai/tensor).
It owns model definitions, checkpoint loading, request scheduling, persistent state,
generation and serving. Tensor provides compilation and device execution.

## Benchmark showcase

### ZONOS3-Mini streaming speech on NVIDIA L40S

Native BF16 language-model weights and the compact FP32 `keep2_plain` codec.
Both servers streamed 44.1 kHz float32 PCM over HTTP for the same fixed
30-word English prompt (50 prompt frames, `max_tokens=384`, prefix decoding).
Each row is one request burst; throughput is total generated audio duration
divided by client wall time.

[Full benchmark report](https://github.com/kreasof-ai/akas/blob/71eaf6e680f9d5ec85a5043cc5e35433ac144232/benchmarks/reports/20261117T224439Z-2426baf919b1/README.md)

![ZONOS3-Mini on L40S: burst completion time on a linear scale, audio throughput, and throughput speedup relative to Zyphra's native CUDA runtime at matched concurrency.](https://raw.githubusercontent.com/kreasof-ai/akas/45bc9c006efd1a00dfb76df133ab3b1dfb348e5a/benchmarks/runs/20261117231016345646-b1f74c89/figures/throughput.svg)

<details>
<summary>Audio throughput, relative speedup, and median time to first audio</summary>

| Concurrent requests | AKAS audio seconds/s | Zyphra native audio seconds/s | Speedup | AKAS median time to first audio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.80 | 15.53 | 1.85× | 43 ms |
| 4 | 52.10 | 42.46 | 1.23× | 20 ms |
| 16 | 68.73 | 47.81 | 1.44× | 51 ms |
| 64 | 115.60 | 68.12 | 1.70× | 287 ms |
| 256 | **142.11** | 17.35 | **8.19×** | 911 ms |

</details>

AKAS returned finite, non-silent audio for all 341 requests. At C256 it
completed the burst in 20.15 seconds and delivered **2.09×** Zyphra's best
measured throughput (C64). The matched C256 speedup also reflects Zyphra's
prefill budget, which serialized admission into waves in that run.

On the same CUDA bundle, greedy and seeded sampled requests reproduced their
token rows and PCM bitwise on slot reuse at every tested concurrency. Codec
probes matched Zyphra's `ISTFTStream` within tolerance (worst RMS error
`1.53e-4`). These checks do not establish end-to-end equivalence with Zyphra.
Evidence:
[Zyphra baseline](https://github.com/kreasof-ai/akas/blob/1042dbbe1dee7c0e6ad519374ecfd8ef85183f65/benchmarks/reports/20261117T160518Z-59b3379b9d08/README.md) ·
[AKAS measurements](https://github.com/kreasof-ai/akas/blob/092e255f32f6bd5cb3f8e03fd1e8bc95802e033c/benchmarks/runs/20261117224439048177-b767426d/report.json) ·
[correctness checks](https://github.com/kreasof-ai/akas/blob/72bb2dc8a1fee29e3cfe2f1a40e967e6228c58f5/benchmarks/runs/20261117224224262017-91925158/report.json).

<details>
<summary>Regenerate the plot from the benchmark archive</summary>

```sh
akas_run=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261117224439048177-b767426d)
native_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261117T160518Z-59b3379b9d08)
uv run --no-sync python -m tools.plot_comparison "$akas_run" build/zonos3-streaming.svg \
  --native-baseline "$native_report"
```

</details>

### Decision-model inference

**Elephant-1 · BF16 and block-scaled FP8 weights · NVIDIA L40S (46,068 MiB) · CUDA**

Elephant-1 is a decision model, not a next-token generator. Each request runs
one non-autoregressive `slot_lm` forward and reads the answer-slot logits for
`noul`, `choice` and `score` questions. Measurements use the
`decision-forward-v1` protocol at concurrency 1, 4, 16 and 64, with three
retained repetitions after one warmup. Text prompts contain 2,048 tokens;
multimodal requests use a 1024×1024 image plus 128 text tokens. OneJev is the
frozen BF16 baseline, measured once and reused unchanged.

![Elephant-1 decision throughput for text and multimodal requests, comparing AKAS BF16, AKAS FP8 and OneJev BF16 on NVIDIA L40S.](docs/assets/elephant-1/throughput.svg)

<details>
<summary>Decision-forward throughput (tokens per second)</summary>

**Text · 2048 tokens per request**

| Concurrent requests | AKAS BF16 | AKAS FP8 | OneJev BF16 | FP8 / BF16 | FP8 / OneJev |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11,208.6 | 14,283.3 | 7,492.7 | 1.27× | 1.91× |
| 4 | 10,779.1 | 13,510.0 | 7,498.2 | 1.25× | 1.80× |
| 16 | 10,677.2 | 13,500.5 | 7,488.9 | 1.26× | 1.80× |
| 64 | 10,383.4 | 13,461.1 | 7,456.3 | 1.30× | 1.81× |

**Vision · 1024×1024 image + 128 tokens per request**

| Concurrent requests | AKAS BF16 | AKAS FP8 | OneJev BF16 | FP8 / BF16 | FP8 / OneJev |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6,852.4 | 8,492.0 | 6,462.5 | 1.24× | 1.31× |
| 4 | 6,918.0 | 7,981.4 | 6,480.8 | 1.15× | 1.23× |
| 16 | 6,913.0 | 7,978.8 | 6,450.6 | 1.15× | 1.24× |
| 64 | 6,889.4 | 8,019.6 | 6,444.0 | 1.16× | 1.25× |

</details>

FP8 is **1.25–1.30×** faster than BF16 on text and **1.15–1.24×** on
multimodal requests. Against OneJev it reaches **1.80–1.91×** on text and
**1.23–1.31×** on multimodal requests; BF16 also exceeds OneJev at every
measured shape. These are decision-forward token rates, not autoregressive
prefill/decode rates.

The optional FP8 path follows the Qwen3.5-27B-FP8 projection recipe: attention
QKV/Z/O and MLP projections use E4M3 with 128×128 scales, while embeddings,
norms, the answer head, recurrent gate coefficients, convolutions and the vision
tower remain BF16. The text path reaches about **70–74% MFU** under
`2 × 9.4B` parameter accounting; multimodal remains about **41–44%**.
[Model package and decision interface](src/akas/models/elephant1/) ·
[Benchmark declaration](benchmarks/models/elephant-1.json) ·
[Text report](https://github.com/kreasof-ai/akas/blob/0a336aaae67fdfd6f688cda7dee78989ee36fd5a/benchmarks/reports/20261207T010534Z-bb2f492907c7/README.md) ·
[Vision report](https://github.com/kreasof-ai/akas/blob/0a336aaae67fdfd6f688cda7dee78989ee36fd5a/benchmarks/reports/20261207T011128Z-f871093b36eb/README.md) ·
[Retained run index](benchmarks/RESULTS.md)

<details>
<summary>Regenerate the plot from the benchmark archive</summary>

```sh
text_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261207T010534Z-bb2f492907c7)
vision_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261207T011128Z-f871093b36eb)
uv run --no-sync python -m tools.plot_comparison \
  "$text_report/report.json" \
  --decision-vision "$vision_report/report.json" \
  --out docs/assets/elephant-1/throughput.svg \
  --title 'Elephant-1 decision inference on NVIDIA L40S' \
  --subtitle 'BF16 and block-scaled FP8 weights  ·  CUDA  ·  2,048-token text / 1024² image + 128 tokens  ·  December 7, 2026' \
  --footer 'One non-autoregressive slot_lm forward per request · decision-forward-v1
Median and observed range of 3 measured requests after 1 warmup. Higher is better.' \
  --hashsalt akas-elephant-decision-showcase
```

</details>

### Language-model inference

**Qwen4-35B-A3B-FP8 · FP8 weights · NVIDIA RTX PRO 6000 Blackwell (97,887 MiB) · CUDA**

Qualified AKAS deployment with BF16 KV and INT8 GDN recurrent state, measured
December 5, 2026 under `client-stream-burst-v1` at concurrency 1 through 256.
Each request uses 2,048 synthetic prompt tokens and 128 output tokens with greedy
decode and no prefix cache. AKAS values are medians of two retained repetitions;
each frozen baseline contributes one retained measurement. The candidate passed
operation, workload and full-model reference checks.

![Qwen4-35B-A3B-FP8 prefill and decode throughput across concurrent requests 1 through 256, comparing AKAS, vLLM and SGLang on NVIDIA RTX PRO 6000 Blackwell.](docs/assets/qwen4-35b-a3b-fp8/throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

**Prefill tok/s**

| Concurrent requests | AKAS prefill tok/s | vLLM prefill tok/s | SGLang prefill tok/s |
|---:|---:|---:|---:|
| 1 | 21,643.2 | 27,441.4 | 24,230.0 |
| 4 | 24,830.5 | 32,079.4 | 29,372.2 |
| 16 | 24,985.9 | 34,643.8 | 29,826.3 |
| 64 | 25,009.0 | 34,461.4 | 30,874.0 |
| 256 | 24,968.1 | 32,834.4 | 31,003.4 |

**Decode tok/s**

| Concurrent requests | AKAS decode tok/s | vLLM decode tok/s | SGLang decode tok/s |
|---:|---:|---:|---:|
| 1 | 136.4 | 152.5 | 149.6 |
| 4 | 429.7 | 367.4 | 476.9 |
| 16 | 1,170.8 | 908.0 | 928.4 |
| 64 | 3,072.3 | 1,281.2 | 1,231.1 |
| 256 | 6,003.3 | 1,706.6 | 1,392.8 |

**Complete-burst output tok/s**

| Concurrent requests | AKAS complete-burst tok/s | vLLM complete-burst tok/s | SGLang complete-burst tok/s |
|---:|---:|---:|---:|
| 1 | 124.7 | 141.0 | 137.1 |
| 4 | 338.2 | 332.7 | 381.8 |
| 16 | 671.3 | 782.0 | 805.1 |
| 64 | 1,038.2 | 1,176.8 | 1,176.4 |
| 256 | 1,239.8 | 1,519.0 | 1,380.1 |

</details>

AKAS decode throughput exceeds the faster frozen baseline at **B=16 (1.26×),
B=64 (2.40×) and B=256 (3.52×)**. Prefill remains below the frozen baselines at
these shapes, so this showcase does not claim a prefill or latency win.

The qualified BOS, chat and canonical-prefill probes match the FP64-expert oracle
and SGLang. The frozen vLLM runtime selects token `2` for the single-token BOS
probe while SGLang and the oracle select `3710`; that cross-runtime disagreement
is retained in the [baseline lock](benchmarks/campaigns/qwen4-35b-a3b-fp8-blackwell.baseline-lock.json)
rather than hidden. See the
[qualified campaign report](https://github.com/kreasof-ai/akas/blob/3e3a48b658a4a781719a425c1d80579c5d4a0dab/benchmarks/reports/20261205T081522Z-07fa06a96392/README.md),
[qualified run](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/report.json)
and [full-model qualification](https://github.com/kreasof-ai/akas/blob/88e3dccf0b8209b4ceeb0f78755b57ea6247f212/benchmarks/runs/20261205081054910180-1c638b60/report.json)
for raw samples, selected schedules and logit comparisons.

<details>
<summary>Regenerate the plot from the benchmark archive</summary>

```sh
report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261205T081522Z-07fa06a96392)
uv run --no-sync python -m tools.plot_comparison "$report/report.json" \
  docs/assets/qwen4-35b-a3b-fp8/throughput.svg \
  --title 'Qwen4-35B-A3B-FP8 on NVIDIA RTX PRO 6000 Blackwell' \
  --subtitle 'FP8 weights · GDN INT8 state · CUDA · 2,048 prompt × 128 output tokens · December 5, 2026' \
  --footer 'Median and observed range · AKAS 2 repetitions, baselines 1 · client-stream-burst-v1
Identical checkpoint and synthetic input IDs. Decode counts the remaining 127 tokens after the first.' \
  --hashsalt akas-qwen4-blackwell-showcase \
  --akas-label 'AKAS · BF16 KV + INT8 GDN' \
  --vllm-label 'vLLM · NVFP4 KV' \
  --sglang-label 'SGLang · FP4 KV'
```

Replace the shell variable with the verified directory printed by the fetch
command if your shell does not support command substitution.

</details>

**LFM2.5-24B-A2B-FP8 · Block-scaled FP8 weights · NVIDIA L40S (46,068 MiB) · CUDA**

Results from the [November 1, 2026 comparison](https://github.com/kreasof-ai/akas/blob/f19575adf59fa682eb15ac3756de0f62a8320728/benchmarks/reports/20261101T074055Z-ad51ac551826/COMPARISON.md),
with the [qualified SealKV K4V4 run](https://github.com/kreasof-ai/akas/blob/8686bb7f179a95a8bf95ddcd7fdd61cc6b397266/benchmarks/runs/20261211222707860152-c1001d42/run.json)
added as a fourth configuration, across concurrent batch sizes 1 through 256 with
2,048 prompt tokens and 128 total output tokens per request. All four
configurations use identical official checkpoint bytes, deterministic synthetic
prompt IDs and pure autoregressive decoding. AKAS FP16, vLLM 0.31.0 and SGLang
0.5.21 use 16-bit KV; SealKV K4V4 uses a BF16 sink/window and CPTC-4 sealed blocks.
Rates are medians of three retained repetitions after one warmup.

![LFM2.5-24B-A2B-FP8 prefill and decode throughput with observed sample ranges across concurrent requests 1 through 256, comparing AKAS FP16, AKAS SealKV K4V4, vLLM and SGLang on NVIDIA L40S.](docs/assets/lfm2.5-24b-a2b-fp8-l40s/throughput.svg)

<details>
<summary>Measurements (tokens per second) and median TTFT</summary>

| Concurrent requests | AKAS prefill tok/s | SealKV prefill tok/s | vLLM prefill tok/s | SGLang prefill tok/s | AKAS decode tok/s | SealKV decode tok/s | vLLM decode tok/s | SGLang decode tok/s | AKAS TTFT ms | SealKV TTFT ms | vLLM TTFT ms | SGLang TTFT ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26,018.8 | 23,054.3 | 28,016.3 | 25,915.5 | 140.2 | 130.8 | 159.7 | 146.7 | 78.7 | 88.8 | 73.1 | 79.0 |
| 4 | 31,975.3 | 27,758.5 | 27,059.3 | 27,521.3 | 201.2 | 194.1 | 357.0 | 316.6 | 256.2 | 295.1 | 302.7 | 297.7 |
| 16 | 31,990.3 | 27,694.0 | 28,078.3 | 28,033.2 | 722.5 | 653.3 | 600.2 | 550.6 | 1,024.3 | 1,183.2 | 1,167.0 | 1,168.9 |
| 64 | 31,888.5 | 27,605.3 | 27,312.1 | 28,369.9 | 1,627.9 | 1,460.1 | 1,169.9 | 905.4 | 4,110.3 | 4,748.1 | 4,799.0 | 4,620.1 |
| 256 | 31,797.5 | 27,278.6 | 23,224.5 | 28,358.3 | 3,698.0 | 3,453.6 | 2,890.9 | 1,266.4 | 16,488.4 | 19,219.7 | 22,574.7 | 18,488.0 |

</details>

AKAS FP16 prefill medians exceed both vLLM and SGLang at **B=4 through B=256** (by
**12.1–16.2%** over the faster baseline), with lower median TTFT at **4/5 batch
sizes**. Decode medians exceed both baselines at **B=16 (+20.4%), B=64 (+39.1%)
and B=256 (+27.9%)**, while trailing at B=1 and B=4.

SealKV K4V4 trades throughput for capacity. At C256 it uses **30.48 GiB** versus
**36.89 GiB** for the [matched local FP16 control](https://github.com/kreasof-ai/akas/blob/c3763e984088ad5dd8a785b7b5f93a5cc99b34f3/benchmarks/runs/20261211202245481404-408aa3bc/run.json),
a **6.41 GiB (17.4%) reduction**. Its [C512 run](https://github.com/kreasof-ai/akas/blob/8686bb7f179a95a8bf95ddcd7fdd61cc6b397266/benchmarks/runs/20261211224622937917-87725ba6/run.json)
reaches 27,265.7 prefill and 4,457.3 decode tok/s; [C1024 remains OOM](https://github.com/kreasof-ai/akas/blob/8d5e8e2a9a2760805098a67379e3c04bda273130/benchmarks/runs/20261211203921602423-fe690f45/run.json).

All four configurations are measured through `client-stream-burst-v1`: TTFT includes
queueing and token delivery, prefill rate is total prompt tokens divided by maximum
TTFT, and decode counts the remaining 127 output tokens after the first prediction.
Model loading and compilation are excluded. The original three-way numerical
qualification matches **16/16** greedy first tokens across BOS-prefixed and
chat-template probes with matching FP8 Tensor Core logit noise floor across all
three engines. See the
[campaign report](https://github.com/kreasof-ai/akas/blob/f19575adf59fa682eb15ac3756de0f62a8320728/benchmarks/reports/20261101T074055Z-ad51ac551826/README.md)
and [three-way numerical qualification](https://github.com/kreasof-ai/akas/blob/8ce8c3da31b2c74f0cd757be3bf152b2e25bc239/benchmarks/runs/20261101113717922004-dcb7262b/report.json)
for raw samples, selected kernel schedules and logit comparisons. SealKV's
[separate numerical qualification](https://github.com/kreasof-ai/akas/blob/8686bb7f179a95a8bf95ddcd7fdd61cc6b397266/benchmarks/runs/20261211222033204592-0c04a050/run.json)
also matches **16/16** BOS/chat first tokens against the same retained references.

Regenerate the plot with `uv run python tools/plot_comparison.py REPORT_JSON
OUTPUT_SVG --sealkv-report SEAL_KV_RUN_JSON`.

**LFM2.5-24B-A2B-FP8 · Block-scaled FP8 weights · NVIDIA H200 (143,771 MiB) · CUDA**

Results from the [November 3, 2026 comparison](https://github.com/kreasof-ai/akas/blob/2e8d1df4513b30ad7806606e0f47b09d8e5485f7/benchmarks/reports/20261103T091207Z-e3686524dce5/COMPARISON.md),
across concurrent batch sizes 1 through 256 with 2,048 prompt tokens and 128 total
output tokens per request. All runtimes use identical official checkpoint bytes,
deterministic synthetic prompt IDs, pure autoregressive decoding and 16-bit KV
(AKAS FP16 KV; vLLM 0.31.0 and SGLang 0.5.21 BF16 KV).

![LFM2.5-24B-A2B-FP8 prefill and decode throughput across concurrent requests 1 through 256, comparing AKAS, vLLM and SGLang on NVIDIA H200.](https://raw.githubusercontent.com/kreasof-ai/akas/9a0a9fe89bd88e078ca230a1d01ad65a0fa41a53/benchmarks/runs/20261103091212903514-d753d574/figures/throughput.svg)

<details>
<summary>Measurements (tokens per second) and median TTFT</summary>

| Concurrent requests | AKAS prefill tok/s | vLLM prefill tok/s | SGLang prefill tok/s | AKAS decode tok/s | vLLM decode tok/s | SGLang decode tok/s | AKAS TTFT ms | vLLM TTFT ms | SGLang TTFT ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64,458.8 | 25,618.1 | 34,099.5 | 319.3 | 333.8 | 250.8 | 31.8 | 79.9 | 60.1 |
| 4 | 87,152.9 | 51,464.2 | 57,952.2 | 932.5 | 998.5 | 755.5 | 94.0 | 159.2 | 141.4 |
| 16 | 92,201.5 | 78,728.2 | 92,650.8 | 2,207.9 | 2,107.2 | 1,705.6 | 355.4 | 416.2 | 353.7 |
| 64 | 90,179.5 | 87,455.9 | 98,686.5 | 6,343.1 | 3,699.2 | 3,253.0 | 1,453.5 | 1,498.7 | 1,328.2 |
| 256 | 89,432.5 | 86,126.2 | 100,233.6 | 14,799.1 | 5,071.3 | 4,479.9 | 5,862.4 | 6,087.4 | 5,230.7 |

</details>

AKAS prefill rates exceed vLLM at **5/5 batch sizes** (up to **2.52x** at B=1 and
**+17.1%** at B=16) and exceed SGLang at **B=1 (+89.0%) and B=4 (+50.4%)**, reaching
**92,201.5 tok/s** at B=16. Decode rates exceed SGLang at **5/5 batch sizes** and
exceed both baselines at **B=16 (+4.8%, 49.7% MBU), B=64 (+71.5%, 56.1% MBU) and
B=256 (+191.8%, 14,799.1 tok/s, 43.1% MBU)**. See the
[campaign report](https://github.com/kreasof-ai/akas/blob/2e8d1df4513b30ad7806606e0f47b09d8e5485f7/benchmarks/reports/20261103T091207Z-e3686524dce5/README.md)
and [selected schedules](https://github.com/kreasof-ai/akas/blob/2e8d1df4513b30ad7806606e0f47b09d8e5485f7/benchmarks/reports/20261103T091207Z-e3686524dce5/SCHEDULES.json)
for full provenance, MFU/MBU estimates and kernel configurations.

Regenerate the plot after retrieving the archived report:

```sh
python -m tools.benchmark_archive fetch reports 20261103T091207Z-e3686524dce5
uv run python -m tools.plot_comparison REPORT_DIRECTORY/report.json build/throughput-h200.svg
```

**LFM2.5-2.6B · Q4_0 weights · AMD Radeon RX 6700 XT (12 GB) · Vulkan**

Results from the [October 25, 2026 comparison](https://github.com/kreasof-ai/akas/blob/1313601fac2716250811b46f727493a64df4b82d/benchmarks/reports/20261024T191042Z-60f28059ed28/COMPARISON.md),
with one request generating 128 tokens. All rates are tokens per second;
both runtimes use FP16 KV.

![Prefill and decode throughput across prefixes 32 through 130,944, comparing AKAS and llama.cpp with FP16 KV on AMD Radeon RX 6700 XT.](https://raw.githubusercontent.com/kreasof-ai/akas/1313601fac2716250811b46f727493a64df4b82d/benchmarks/reports/20261024T191042Z-60f28059ed28/throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

| Mode | Phase | Prefix tokens | AKAS FP16 KV | llama.cpp FP16 KV |
| --- | --- | ---: | ---: | ---: |
| Autoregressive | Prefill | 32 | 458.0 | 921.0 |
| Autoregressive | Prefill | 512 | 974.8 | 2,596.5 |
| Autoregressive | Prefill | 2,048 | 953.1 | 2,470.2 |
| Autoregressive | Prefill | 8,192 | 835.6 | 1,997.9 |
| Autoregressive | Prefill | 16,384 | 712.8 | 1,556.3 |
| Autoregressive | Prefill | 32,768 | 556.0 | 1,068.5 |
| Autoregressive | Prefill | 65,536 | 386.2 | 655.5 |
| Autoregressive | Prefill | 130,944 | 239.5 | 367.6 |
| Autoregressive | Decode | 32 | 169.8 | 165.4 |
| Autoregressive | Decode | 512 | 168.5 | 161.5 |
| Autoregressive | Decode | 2,048 | 163.3 | 160.8 |
| Autoregressive | Decode | 8,192 | 152.9 | 151.5 |
| Autoregressive | Decode | 16,384 | 139.8 | 144.0 |
| Autoregressive | Decode | 32,768 | 122.2 | 127.9 |
| Autoregressive | Decode | 65,536 | 97.1 | 105.2 |
| Autoregressive | Decode | 130,944 | 68.2 | 78.2 |

</details>

These are reported phase rates with one retained sample per prefix. AKAS preloads
its phases; llama.cpp has one warmup per prefix. Timing boundaries differ, and
complete-burst throughput was not measured for AKAS. See the
[tuning report](https://github.com/kreasof-ai/akas/blob/1313601fac2716250811b46f727493a64df4b82d/benchmarks/reports/20261024T191042Z-60f28059ed28/TUNING.md)
for mixed-precision prefill, FP32 decode arithmetic, qualification and output
agreement, and the [replay instructions](https://github.com/kreasof-ai/akas/blob/2a5fff2394e5822373e18fdb9f072c9d204169e8/benchmarks/runs/20261025123404575934-98dca4dc/REPRODUCE.md)
for retained programs and plotting commands.

Regenerate the plot after retrieving the archived report:

```sh
python -m tools.benchmark_archive fetch reports 20261024T191042Z-60f28059ed28
uv run python -m tools.vulkan_plot REPORT_DIRECTORY/report.json build/throughput.png
```

Replace `REPORT_DIRECTORY` with the verified directory printed by the fetch command.

**Spark X2.6-4B · Q4_K_M weights · NVIDIA L4 (23,034 MiB) · CUDA**

Results from the [October 26, 2026 compact packed-weight comparison](https://github.com/kreasof-ai/akas/blob/409fb009fc0429da6e6a67576c446cfe55487724/benchmarks/reports/20261026T141034Z-d68a20ede35c/README.md).
Both runtimes were measured with one request generating 128 total output tokens,
identical official checkpoint bytes, synthetic prompt IDs and FP16 KV. Rates
are medians of three retained repetitions after one warmup. Quantized weights
stay packed; no persistent FP16 weight copy is allocated.

![Spark X2.6 Q4_K_M prefill and decode throughput with observed sample ranges.](https://raw.githubusercontent.com/kreasof-ai/akas/6243760e7784bcf2e62fe4819696ed64c3d0f62d/benchmarks/runs/20261026155042227779-0a568a08/figures/throughput.svg)

<details>
<summary>Measurements (tokens per second) and estimated prefill MFU</summary>

| Prefix tokens | AKAS prefill tok/s | llama.cpp prefill tok/s | AKAS decode tok/s | llama.cpp decode tok/s | Estimated AKAS prefill MFU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1,085.6 | 839.9 | 71.2 | 63.8 | 6.80% |
| 512 | 4,238.4 | 4,195.7 | 69.8 | 65.7 | 26.99% |
| 2,048 | 4,632.6 | 4,536.1 | 68.5 | 50.7 | 30.25% |
| 8,192 | 4,406.6 | 4,351.3 | 64.9 | 41.0 | 30.50% |
| 16,384 | 4,061.0 | 4,041.3 | 60.3 | 55.4 | 30.15% |
| 32,768 | 3,507.1 | 3,135.5 | 51.9 | 46.9 | 29.55% |
| 65,536 | 2,724.4 | 2,139.1 | 41.6 | 37.3 | 28.39% |
| 130,944 | 1,879.4 | 1,336.2 | 30.1 | 27.6 | 27.08% |

</details>

Peak GPU memory was **7.71 GiB for AKAS and 7.73 GiB for llama.cpp**
with the full 131072-token context reservation. Both keep the input embedding
on the CPU; AKAS maps 640 MiB of pinned host memory. All transformer weights
and the output head remain on the GPU. The earlier packed-weight AKAS run
peaked at 9.50 GiB. Shared allocations and scratch, compact rotary tables,
fused prefill, compact sliding rings and FP16 activation staging reduce memory and prefill traffic.

Prefill medians meet or exceed llama.cpp at 8/8 prefixes. Decode medians
exceed it at 8/8, with all retained decode samples ahead at 8/8.
These observations describe this measured configuration. AKAS uses a maximum
2048-token prefill chunk and llama.cpp uses 512. Native synchronized AKAS
phases and llama-server eval phases have different timing boundaries; loading
is excluded. The sealed llama.cpp run from earlier in this session is reused
with its pinned binary and matching workload unchanged. Estimated MFU counts
useful model math against L4’s 121 TFLOP/s
dense FP16 peak and is not a hardware instruction counter.

[Spark model support and usage](src/akas/models/spark/README.md) also cover BF16
safetensors and native FP8 weights with channel scales. See the
[memory assessment, MFU method and GPU telemetry](https://github.com/kreasof-ai/akas/blob/6243760e7784bcf2e62fe4819696ed64c3d0f62d/benchmarks/runs/20261026155042227779-0a568a08/analysis/README.md)
and [full report](https://github.com/kreasof-ai/akas/blob/409fb009fc0429da6e6a67576c446cfe55487724/benchmarks/reports/20261026T141034Z-d68a20ede35c/README.md) for raw samples, output comparisons and selected
schedules. Earlier results remain immutable in [the archive catalog](benchmarks/archive.json).

**LFM3-1.7B · QAD Q4_0 weights · NVIDIA L4 (23,034 MiB) · CUDA**

Results from the [October 28, 2026 comparison](https://github.com/kreasof-ai/akas/blob/2f19a43426682bc9dbeff464b988b2544cec000c/benchmarks/reports/20261027T185932Z-b917d23ac845/COMPARISON.md),
with one request generating 128 total output tokens. Both runtimes use identical
official checkpoint bytes, deterministic synthetic prompt IDs and FP16 KV.
Rates are medians of three retained repetitions after one warmup.

![LFM3 QAD Q4_0 prefill and decode throughput with observed sample ranges across prefixes 32 through 130,944, comparing AKAS and llama.cpp on NVIDIA L4.](https://raw.githubusercontent.com/kreasof-ai/akas/add6c98ed1b924e3f73e0acbc72257cac00c1db3/benchmarks/runs/20261028074859417380-248050ca/figures/throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

| Prefix tokens | AKAS prefill tok/s | llama.cpp prefill tok/s | AKAS decode tok/s | llama.cpp decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 3,315.6 | 3,206.4 | 204.6 | 190.1 |
| 512 | 13,932.3 | 13,559.7 | 203.7 | 186.1 |
| 2,048 | 14,363.0 | 12,957.2 | 200.9 | 183.5 |
| 8,192 | 13,293.5 | 12,381.4 | 190.0 | 172.8 |
| 16,384 | 12,041.7 | 11,565.9 | 177.4 | 160.3 |
| 32,768 | 10,176.7 | 9,988.2 | 150.9 | 140.2 |
| 65,536 | 7,655.9 | 6,517.1 | 119.5 | 110.0 |
| 130,944 | 5,081.0 | 3,942.3 | 85.4 | 79.3 |

</details>

Prefill and decode medians exceed llama.cpp at **8/8 prefixes**. The measured
improvement is **1.9–28.9% for prefill** and **7.6–10.7% for decode**. Weights
retain one packed device copy. Large Q4 prefill projections use block-32 Q8
activations with FP32 scaling and accumulation; decode uses floating activations.

AKAS uses a maximum 1024-token prefill chunk and llama.cpp uses 512. Native
synchronized AKAS phases and llama-server eval phases have different timing
boundaries; loading is excluded. The pinned llama.cpp run is reused unchanged.
Generated sequences differ at some prefixes. See the [full report](https://github.com/kreasof-ai/akas/blob/2f19a43426682bc9dbeff464b988b2544cec000c/benchmarks/reports/20261027T185932Z-b917d23ac845/README.md)
for raw samples, output comparisons and selected schedules, and the
[validation and reproduction notes](https://github.com/kreasof-ai/akas/blob/c1d260dc031cc412ab59180286c5dda978f6cee3/benchmarks/runs/20261028073053545412-431db636/analysis/VALIDATION.md) for numerical checks and the
retained compilation recipe. [LFM3 support and usage](src/akas/models/lfm3/README.md)
also cover BF16 and block-scaled FP8 safetensors.

Regenerate the plot with `python -m tools.lfm3_plot REPORT_JSON OUTPUT_SVG`
after retrieving the archived report.

**Inkling-2-Mini · Q4_K_M weights · NVIDIA L4 (23,034 MiB) · CUDA**

Results from the [December 4, 2026 comparison](https://github.com/kreasof-ai/akas/blob/24468a13c4e798dc098f40821750a689d7e3d715/benchmarks/reports/20261204T130112Z-956545abf2d4/COMPARISON.md),
with one request generating 128 total output tokens across prefixes 32 through
130,944. Both runtimes use identical official checkpoint bytes and deterministic
synthetic prompt IDs. AKAS uses BF16 KV and llama.cpp uses FP16 KV. AKAS rates
are medians of three retained repetitions after one warmup; llama.cpp rates are
medians of two retained repetitions after one warmup.

![Inkling-2-Mini prefill and decode throughput with observed sample ranges across prefixes 32 through 130,944, comparing AKAS and llama.cpp on NVIDIA L4.](https://raw.githubusercontent.com/kreasof-ai/akas/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/figures/throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

**Prefill tok/s**

| Prefix tokens | AKAS prefill tok/s | llama.cpp prefill tok/s |
| ---: | ---: | ---: |
| 32 | 350.5 | 335.8 |
| 512 | 1,170.9 | 580.1 |
| 2,048 | 1,910.6 | 577.9 |
| 8,192 | 1,817.3 | 557.5 |
| 16,384 | 1,758.1 | 529.2 |
| 32,768 | 1,669.0 | 487.9 |
| 65,536 | 1,555.3 | 433.5 |
| 130,944 | 1,367.0 | 352.3 |

**Decode tok/s**

| Prefix tokens | AKAS decode tok/s | llama.cpp decode tok/s |
| ---: | ---: | ---: |
| 32 | 42.4 | 43.3 |
| 512 | 41.7 | 42.3 |
| 2,048 | 40.3 | 41.1 |
| 8,192 | 38.8 | 39.5 |
| 16,384 | 37.0 | 37.3 |
| 32,768 | 33.8 | 34.0 |
| 65,536 | 29.3 | 29.4 |
| 130,944 | 23.2 | 23.3 |

**Complete-burst output tok/s**

| Prefix tokens | AKAS complete-burst tok/s | llama.cpp complete-burst tok/s |
| ---: | ---: | ---: |
| 32 | 39.8 | 42.2 |
| 512 | 35.4 | 32.9 |
| 2,048 | 29.3 | 19.3 |
| 8,192 | 16.1 | 7.1 |
| 16,384 | 9.8 | 3.7 |
| 32,768 | 5.4 | 1.8 |
| 65,536 | 2.8 | 0.8 |
| 130,944 | 1.3 | 0.3 |

</details>

AKAS phase rates are **native-token-step-v2**; llama.cpp phase rates are
**client-stream-burst-v1**. These timing boundaries differ and are not equivalent
kernel timings. Complete-burst throughput uses each runtime's reported transport.
The qualified AKAS deployment passed operation, workload and HTTP validation at
all eight shapes. See the [qualified run](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/report.json)
for raw samples and retained diagnostics.

Regenerate the plot after retrieving the archived report:

```sh
python -m tools.benchmark_archive fetch reports 20261204T130112Z-956545abf2d4
python -m tools.lfm3_plot REPORT_DIRECTORY/report.json build/inkling-throughput.svg \
  --title 'Inkling-2-Mini on NVIDIA L4' \
  --subtitle 'Q4_K_M weights  ·  CUDA  ·  1 request × 128 output tokens  ·  December 4, 2026' \
  --akas-label 'AKAS · BF16 KV' \
  --baseline-label 'llama.cpp · FP16 KV' \
  --footer 'BF16 KV · Median and observed range of 3 repetitions after 1 warmup
Identical checkpoint and synthetic input IDs. AKAS native-token-step-v2; llama.cpp client-stream-burst-v1.' \
  --hashsalt akas-inkling-showcase
```

Replace `REPORT_DIRECTORY` with the verified directory printed by the fetch command.

**LFM3-1.7B · QAD Q4_0 weights · AMD Radeon RX 6700 XT (12 GB) · Vulkan**

Results from the [October 28, 2026 comparison](https://github.com/kreasof-ai/akas/blob/655e658aa7cb1adca295d54adde56076f59e6e71/benchmarks/reports/20261028T123406Z-5a82c9f7e263/README.md),
with one request generating 128 total output tokens and a 131,072-token context
reservation. Both runtimes use identical official checkpoint bytes, deterministic
synthetic prompt IDs and FP16 KV. Decode rates are medians of five repetitions
after two warmups; 127 decode steps are timed after the first prediction. Prefill
rates are one completed-wall observation per prefix and can include first-use
phase setup.

![LFM3 QAD Q4_0 prefill observations and decode medians with sample ranges across prefixes 32 through 130,944, comparing AKAS and llama.cpp on AMD Radeon RX 6700 XT.](https://raw.githubusercontent.com/kreasof-ai/akas/0eb5d7bd19581ec85803285505cf521819170d38/benchmarks/runs/20261028151859229290-78dfc7e2/figures/throughput.svg)

<details>
<summary>Prefill observations and decode medians (tokens per second)</summary>

| Prefix tokens | AKAS prefill tok/s | llama.cpp prefill tok/s | AKAS decode tok/s | llama.cpp decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 899.0 | 1,182.3 | 247.5 | 208.2 |
| 512 | 344.8 | 3,514.8 | 244.1 | 202.1 |
| 2,048 | 859.0 | 2,176.9 | 225.4 | 187.5 |
| 8,192 | 1,014.5 | 935.6 | 186.6 | 180.1 |
| 16,384 | 767.5 | 529.2 | 179.6 | 164.4 |
| 32,768 | 462.5 | 282.7 | 153.4 | 140.9 |
| 65,536 | 226.5 | 146.3 | 117.3 | 109.6 |
| 130,944 | 64.0 | 74.0 | 79.5 | 74.6 |

</details>

Decode medians exceed llama.cpp at **8/8 prefixes**, by **3.6–20.8%**. The
full-context case reaches **79.55 tok/s versus 74.63 tok/s (+6.59%)**. Shared KV
reads across GQA heads and a hierarchical attention merge improve long decode;
weights remain packed and decode activations, scores and accumulation are FP32.
The recorded programs use mixed prefill arithmetic and explicit FP16 KV rounding.

Both timers cover completed wall decode including greedy sampling and control
dispatch. AKAS uses GPU token feedback; llama.cpp b11946 Vulkan C API uses its
stock greedy sampler. Each sample restores complete state produced by actual
model prefill and its first prediction; load, prefill, state restoration and
validation are excluded. Prefill observations are single samples in the raw
records and do not establish prefill or end-to-end latency parity. Prefixes through
8,192 use the 32-partition program; longer prefixes use the 512-partition program.

Generated sequences differ at some prefixes. Independent GPU model qualification
passes its existing numerical bounds and greedy-token checks; a separate natural
language demonstration matches 88/88 tokens. See the [full report](https://github.com/kreasof-ai/akas/blob/655e658aa7cb1adca295d54adde56076f59e6e71/benchmarks/reports/20261028T123406Z-5a82c9f7e263/README.md)
for samples, output comparisons and selected schedules, and the
[reproduction and validation assets](https://github.com/kreasof-ai/akas/blob/0eb5d7bd19581ec85803285505cf521819170d38/benchmarks/runs/20261028151859229290-78dfc7e2/reproduction/README.md) for pinned runtime
identities, compilation settings and the text demonstration.

Regenerate the plot after retrieving the archived report:

```sh
python -m tools.benchmark_archive fetch reports 20261028T123406Z-5a82c9f7e263
python -m tools.lfm3_vulkan_plot REPORT_DIRECTORY/report.json build/throughput.svg
```

Replace `REPORT_DIRECTORY` with the verified directory printed by the fetch command.

**ZONOS3-Mini† · Q8_0 weights and F32 ZAC projector · Radeon RX 6700 XT (Vulkan) · Ryzen 5 5600 (CPU)**

Results from the [November 17, 2026 fixed-voice benchmark](https://github.com/kreasof-ai/akas/blob/b45b707fb78c9333ed37a49f860a8d6d2103c625/benchmarks/reports/20261117T121145Z-48e3bd2d83ae/COMPARISON.md)
cover 258 FLORES-200 prompts across 43 languages, with matching settings on
AKAS WebGPU/Vulkan, llama.cpp b12424 Vulkan, and llama.cpp CPU. The optimized program uses
256-row prefill with the same decode, sampling, codec, and waveform pipeline.
Each prompt has two measured requests after one warmup.

![ZONOS3-Mini fixed-voice request latency, real-time factor, and wall-time speedup versus llama.cpp CPU by prompt length.](docs/assets/zonos3-mini/throughput.svg)

<details>
<summary>Request latency, real-time factor, and CPU-relative wall speedup (medians)</summary>

| Prompt tier | AKAS wall s | llama.cpp Vulkan wall s | llama.cpp CPU wall s | AKAS RTF | Vulkan RTF | CPU RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.843 | 1.413 | 1.664 | 0.231 | 0.404 | 0.476 |
| Medium | 1.027 | 1.659 | 2.025 | 0.227 | 0.391 | 0.459 |
| Long | 1.489 | 2.702 | 3.013 | 0.211 | 0.356 | 0.426 |
| All | 1.046 | 1.582 | 1.933 | 0.226 | 0.392 | 0.462 |

</details>

Across the **253 prompts completed by all three runtimes**, AKAS delivered **1.534× wall-time speedup**
and **1.712× audio-throughput speedup** over llama.cpp Vulkan by geometric mean. Relative to llama.cpp CPU, AKAS achieved **1.876× wall-time speedup**, while llama.cpp Vulkan achieved **1.223×**.

RTF is wall seconds per second of generated audio. Timings cover a warm
localhost request through receipt of complete PCM16. The plots show tier
medians and interquartile ranges. The third panel shows CPU wall time divided by each GPU runtime's wall time, with CPU at 1×. † All three profiles remain
**unqualified**: deterministic PCM and operation-level checks do not replace the
required independent full-model speech qualification. Intelligibility,
pronunciation, and MOS were not measured.

The earlier [43-language fixed-voice benchmark](https://github.com/kreasof-ai/akas/blob/e15f76bee2435c30b707c80778aed594ed88170f/benchmarks/reports/20261117T071744Z-ad4250ae7c74/README.md)
retains its original results: 253 matched prompts, 1.369× wall-time and 1.477×
audio-throughput speedup over llama.cpp Vulkan. Two Japanese prompts reached
the frame limit and three Punjabi prompts returned silence. Its CPU comparison
reported 1.678× wall-time speedup for AKAS over llama.cpp CPU.
[Original-sample comparison](https://github.com/kreasof-ai/akas/blob/b45b707fb78c9333ed37a49f860a8d6d2103c625/benchmarks/reports/20261117T121145Z-48e3bd2d83ae/README.md)

**Audio samples** · Unedited AKAS output for FLORES-200 devtest row 942.
WAVs are mono PCM16 at 44.1 kHz. RTF is shown for timed benchmark samples.
The source text is from [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

| Language | Voice source | Audio | Duration | RTF |
| --- | --- | --- | ---: | ---: |
| English | Savannah (English) | [WAV](docs/assets/zonos3-mini/english.wav) | 3.40 s | 0.262 |
| Indonesian | FLEURS Indonesian reference | [WAV](docs/assets/zonos3-mini/indonesian-fleurs.wav) | 4.33 s | — |
| Japanese | FLEURS Japanese reference | [WAV](docs/assets/zonos3-mini/japanese-fleurs.wav) | 4.67 s | — |
| Mandarin | Haoran (Mandarin) | [WAV](docs/assets/zonos3-mini/mandarin.wav) | 3.20 s | 0.276 |
| Hindi | Ananya (Hindi) | [WAV](docs/assets/zonos3-mini/hindi.wav) | 4.07 s | 0.244 |

The Indonesian and Japanese clips use speaker rows from the FLEURS
`id_id` and `ja_jp` test splits. All six prompts per language reached end of
speech in this synthesis run, including the two Japanese prompts that
reached the frame limit in the fixed-voice benchmark.
[FLEURS audio dataset](https://huggingface.co/datasets/google/fleurs) ·
[Synthesis record](https://github.com/kreasof-ai/akas/blob/4c7bfaa20d59b1a4e0ff0c81c8de14e73dbcf1d7/benchmarks/runs/20261117082408590505-2855e9c0/report.json)

Regenerate the plot after retrieving the archived report:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch reports 20261117T121145Z-48e3bd2d83ae
uv run --no-sync python -m tools.plot_comparison REPORT_DIRECTORY/report.json docs/assets/zonos3-mini/throughput.svg
```

Replace `REPORT_DIRECTORY` with the verified directory printed by the fetch command.

### Image generation

Native Q4_K_M denoisers with each model's required text encoder and VAE on the
NVIDIA L4. Each showcase uses one request at 512², 1024² and 2048² with seed 42
and the prompt `a lovely cat holding a sign that says 'hello'`. Latency covers
text encoding, denoising and VAE decode; initial model loads, weight uploads
and compilation are excluded. The baseline is stable-diffusion.cpp `f036d77`
with `--offload-to-cpu`. At 2048², both runtimes use 1024² VAE tiles with 0.5
overlap. RGB mean absolute error is shown as a numerical difference metric,
not a perceptual-quality score.

#### Qwen-Image-2.1

**Q4_K_M denoiser · NVIDIA L4 (23,034 MiB) · CUDA · 20 Euler steps · CFG 6.0**

[Model package](src/akas/models/qwen_image_2_1/) with the Qwen3-VL text encoder
and Wan VAE.

![Qwen-Image-2.1 latency across 512, 1024 and 2048 output resolutions on NVIDIA L4, comparing AKAS and stable-diffusion.cpp.](docs/assets/image-generation/qwen-image-2.1/latency.svg)

![Qwen-Image-2.1 output comparison: stable-diffusion.cpp on the left and AKAS on the right at 512, 1024 and 2048 resolution.](docs/assets/image-generation/qwen-image-2.1/outputs.png)

<details>
<summary>Latency and output difference</summary>

| Output resolution | AKAS latency s | stable-diffusion.cpp latency s | RGB MAE |
| ---: | ---: | ---: | ---: |
| 512² | 55.2 | 61.5 | 0.05697 |
| 1024² | 346.8 | 147.6 | 0.03221 |
| 2048² | 1741.8 | 564.8 | 0.04141 |

</details>

#### FLUX.3 Image Klein

**Q4_K_M denoiser · NVIDIA L4 (23,034 MiB) · CUDA · 16 Euler steps**

[Model package](src/akas/models/flux_3_image_klein/) with the Qwen3-VL text
encoder and FLUX.2 autoencoder.

![FLUX.3 Image Klein latency across 512, 1024 and 2048 output resolutions on NVIDIA L4, comparing AKAS and stable-diffusion.cpp.](docs/assets/image-generation/flux-3-image-klein/latency.svg)

![FLUX.3 Image Klein output comparison: stable-diffusion.cpp on the left and AKAS on the right at 512, 1024 and 2048 resolution.](docs/assets/image-generation/flux-3-image-klein/outputs.png)

<details>
<summary>Latency and output difference</summary>

| Output resolution | AKAS latency s | stable-diffusion.cpp latency s | RGB MAE |
| ---: | ---: | ---: | ---: |
| 512² | 15.6 | 31.8 | 0.00981 |
| 1024² | 72.0 | 74.5 | 0.00484 |
| 2048² | 446.0 | 324.1 | 0.00692 |

</details>

#### MOSS-Image-SFT

**Q4_K_M denoiser · NVIDIA L4 (23,034 MiB) · CUDA · 50 Euler steps · CFG 3.0**

[Model package](src/akas/models/moss_image_sft/) with the Qwen3.5 text encoder
and FLUX.2 autoencoder.

![MOSS-Image-SFT latency across 512, 1024 and 2048 output resolutions on NVIDIA L4, comparing AKAS and stable-diffusion.cpp.](docs/assets/image-generation/moss-image-sft/latency.svg)

![MOSS-Image-SFT output comparison: stable-diffusion.cpp on the left and AKAS on the right at 512, 1024 and 2048 resolution.](docs/assets/image-generation/moss-image-sft/outputs.png)

<details>
<summary>Latency and output difference</summary>

| Output resolution | AKAS latency s | stable-diffusion.cpp latency s | RGB MAE |
| ---: | ---: | ---: | ---: |
| 512² | 89.3 | 162.0 | 0.08609 |
| 1024² | 477.9 | 565.8 | 0.07627 |
| 2048² | 3151.3 | 2782.7 | 0.07430 |

</details>

The figures are rendered from the local image benchmark report by
`python -m tools.image_showcase`.

### Qwen3 ASR transcription on AMD Radeon RX 6700 XT

**Qwen3 ASR (Rumble-2-Flash)† · Q8_0 decoder and Q8_0 audio projector · Vulkan**

The [November 20, 2026 benchmark](https://github.com/kreasof-ai/akas/blob/415ff7dc9f59135e1fe0eb7674290b2a3fdeb94b/benchmarks/reports/20261120T084341Z-00a86639c319/COMPARISON.md)
compares AKAS WebGPU/Vulkan with llama.cpp b12521 Vulkan on nine English
LibriSpeech dev-clean clips from reader 1272. Both runtimes use a 512-token
context and greedy decoding. Each clip has three measured requests after one
warmup.

![Qwen3 ASR request latency and real-time factor by duration tier on the RX 6700 XT, comparing AKAS and llama.cpp Vulkan.](docs/assets/qwen3-asr/latency.svg)

<details>
<summary>Warm request latency for all nine clips</summary>

| Input tier | Audio s | AKAS wall ms | llama.cpp Vulkan wall ms |
| --- | ---: | ---: | ---: |
| Short | 1.910 | 45.2 | 56.6 |
| Short | 2.245 | 59.1 | 66.2 |
| Short | 4.225 | 84.6 | 84.5 |
| Medium | 9.010 | 158.6 | 131.6 |
| Medium | 10.885 | 193.5 | 171.1 |
| Medium | 12.485 | 202.9 | 177.3 |
| Long | 15.115 | 250.3 | 201.0 |
| Long | 18.290 | 294.4 | 243.5 |
| Long | 29.400 | 490.5 | 377.5 |

</details>

AKAS finished the two shortest clips sooner. The 4.225-second clip was within
0.15 ms, and llama.cpp Vulkan led on all six medium and long clips. All nine
transcripts matched exactly.

The plots show tier medians and interquartile ranges across the clip medians.
RTF is wall seconds per second of input audio. Timings include WAV loading,
feature extraction, and decoding through receipt of the complete transcript.
Model loading and context reset are outside the measured interval. † Both
profiles remain unqualified for independent full-model accuracy.

Regenerate the plot from the archived report:

```sh
asr_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261120T084341Z-00a86639c319)
uv run --no-sync python -m tools.plot_comparison "$asr_report/report.json" build/qwen3-asr-latency.svg
```

### Inworld Voice Isolator on AMD Radeon RX 6700 XT

AKAS runs the released offline model in FP32 over WebGPU/Vulkan. On the
matched 3-second clip, it was **14.3× faster** than upstream FP32 on a
6-thread Ryzen 5 5600.

| Audio length | Upstream CPU | AKAS WebGPU | AKAS RTF |
| ---: | ---: | ---: | ---: |
| 3.00 s | 10.154 s | **0.710 s** | 0.237 |
| 10.77 s | — | **5.768 s** | 0.536 |
| 24.73 s | — | **11.521 s** | 0.466 |

RTF is wall seconds per second of audio; below 1 means faster than real time.
Times are warm medians of three runs, including WAV decoding and enhancement
but excluding model loading and WAV writing. The upstream CPU ran out of
memory on the 10.77-second clip; no longer CPU result is reported
([upstream issue #5](https://github.com/inworld-ai/voice-isolator/issues/5)).
The 3- and 11-second golden waveforms passed at `1e-4`. On the 11-second
golden, shared scratch reduced peak dedicated VRAM from 2.93 to 1.31 GiB
without changing the output samples.

**Listen (10.77 s):** [Noisy input](https://github.com/inworld-ai/voice-isolator/blob/v1.0.0/demo/examples/sample_14.wav) ·
[Isolated voice](docs/assets/voice-isolator/isolated-voice.wav) ·
[Removed background](docs/assets/voice-isolator/removed-background.wav)

The example is LibriSpeech dev-clean utterance `2277-149896-0032` (*Sister
Carrie*, read by zinniz; LibriSpeech © 2014 Vassil Panayotov) with generated
hiss added by Inworld. The AKAS outputs are unedited 48 kHz FP32 WAVs.
[Source and attribution](https://github.com/inworld-ai/voice-isolator/blob/v1.0.0/tests/fixtures/README.md) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Archived benchmark report](https://github.com/kreasof-ai/akas/blob/3509655cbc7a2d69d909888bcb2e537e35673921/benchmarks/reports/20261120T144956Z-62830d583809/COMPARISON.md) ·
[Benchmark instructions](tools/baselines/README.md#voice-enhancement-demo)

## Getting started

Use Python 3.12. `uv.lock` pins Tensor to a published Git revision.

```sh
uv sync --locked --extra compiler --extra serving
uv run --no-sync python tools/bootstrap_nvrtc.py --out build/nvrtc-12.9
export TENSOR_NVRTC_HOME="$PWD/build/nvrtc-12.9"
```

The compiler is needed to build programs. Precompiled programs run without compiler
packages. Optional extras are `webgpu`, `serving`, `reference`, and `cloud`.

Optimize a serving deployment by giving the checkpoint, workload and time budget.
AKAS detects the model/backend and chooses inference settings:

```sh
akas optimize --model /path/to/model.gguf --workload standard-v1 \
  --budget 30m --out build/deployment
akas serve --deployment build/deployment/deployment.json
```

Install the `serving` extra for this workflow. See the
[optimization guide](docs/optimization.md) for resource constraints, measurements
and resuming a search. To control compilation directly, use the model definition
and shared compiler. Kernel beam search runs by default:

```sh
akas compile --definition akas.models.lfm2.model:LFM2 \
  --checkpoint /path/to/model.gguf --out build/model \
  --config '{"geometries":[[1,1],[1,128]],"max_requests":1,"max_context":4096,"provider":"cuda","target":"sm_89"}'
akas generate --definition akas.models.lfm2.model:LFM2 \
  --model /path/to/model.gguf --bundle build/model --prompt Hello --max-tokens 32
```

Supported checkpoint formats and operation implementations depend on the model
and provider. See the [model declarations](src/akas/models/README.md).

Use `akas bench` for repeated prompt/decode measurements across batch sizes and
context lengths. `akas bench --help` lists compilation, timing, baseline comparison
and scaling regression options. `akas serve --factory module:callable` runs the
shared HTTP server with a caller-supplied service factory.

For an existing compiled token program, use the built-in service factory:

```sh
akas serve --factory akas.serving.http:service --config '{
  "definition":"akas.models.lfm2.model:LFM2MoE", "model_id":"lfm",
  "checkpoint":"build/checkpoints/lfm2.5-24b-a2b-fp8",
  "bundle":"build/lfm25-sealkv-staged",
  "scheduler":{"prefill_chunk":2048,"prefill_priority":false},
  "cache":{"gpu_slots":1,"ram_bytes":8589934592}
}'
```

Point an OpenAI client at `http://127.0.0.1:8103/v1` with model `lfm`.
`GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions`
support model discovery and single greedy text requests (`temperature: 0`).
Use a string or token IDs for completions, or text role/content messages for
chat. Set `stream: true` for SSE deltas and `stream_options.include_usage: true`
for a final usage chunk with `prompt_tokens_details.cached_tokens`. Text
requires a decoder; chat also requires a ChatML tokenizer or service formatter.
Sampling, string stops, tool calling and logprobs are unsupported.

`POST /generate` accepts `input_ids` or `text` and `sampling_params` with
`max_new_tokens`, `ignore_eos` and `stop_token_ids`. It streams cumulative IDs
by default; use `stream: false` for JSON. `/tokenize` and `/detokenize` convert
text and IDs. `/health`, `/server_info` and `/metrics` expose health, capacity
and cache counters. See [SWE-bench cache replay](docs/benchmarking.md#replay-swe-bench-cache-traffic)
to stress this API with frozen multi-turn requests.

The package layout is documented beside the implementation:

- [Models](src/akas/models/README.md): architecture, checkpoint mapping and composition.
- [Quantization](src/akas/quantization/README.md): format-owned storage, codecs and kernels.
- [Operations](src/akas/ops/README.md): shared TileLang kernels, backend decisions and a beginner authoring guide.
- [Compilation](src/akas/compilation/README.md): graph composition, optimization, program building and default tuning.
- [Optimization](src/akas/optimization/README.md): autonomous compilation, serving measurement and deployment selection.
- [Benchmarking](src/akas/benchmarking/README.md): measurements, reproducible run history and schedule reuse.
- [Execution](src/akas/execution/README.md): shared request state and phase execution.

[The complete bigram model](examples/models/bigram/) demonstrates the uniform
model declaration and request lifecycle. [The residual graph](examples/graphs/residual/)
demonstrates standalone numerical composition using existing operations. `tests/support` contains synthetic checkpoints and
independent numerical oracles used by core tests.

```sh
uv run --no-sync python -m pytest
uv build
```

Read the [guides](docs/README.md) to extend the engine.
[Benchmark history](benchmarks/README.md) records measurements by source, hardware,
workload and configuration, with qualified schedules available for later searches.
