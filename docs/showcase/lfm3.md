# LFM3-1.7B language inference

[All showcases](README.md)

## NVIDIA L4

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
retained compilation recipe. [LFM3 support and usage](../../src/akas/models/lfm3/README.md)
also cover BF16 and block-scaled FP8 safetensors.

Regenerate the plot with `python -m tools.lfm3_plot REPORT_JSON OUTPUT_SVG`
after retrieving the archived report.

## AMD Radeon RX 6700 XT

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

| Prefix tokens | AKAS WebGPU prefill | llama.cpp prefill | AKAS WebGPU decode | AKAS HIP decode | HIP / WebGPU decode | llama.cpp decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 899.0 | 1,182.3 | 247.5 | 252.7 | 1.0210× | 208.2 |
| 512 | 344.8 | 3,514.8 | 244.1 | 247.2 | 1.0128× | 202.1 |
| 2,048 | 859.0 | 2,176.9 | 225.4 | 231.1 | 1.0252× | 187.5 |
| 8,192 | 1,014.5 | 935.6 | 186.6 | 211.4 | 1.1328× | 180.1 |
| 16,384 | 767.5 | 529.2 | 179.6 | 194.3 | 1.0820× | 164.4 |
| 32,768 | 462.5 | 282.7 | 153.4 | 168.2 | 1.0966× | 140.9 |
| 65,536 | 226.5 | 146.3 | 117.3 | 138.8 | 1.1832× | 109.6 |
| 130,944 | 64.0 | 74.0 | 79.5 | 105.1 | 1.3224× | 74.6 |

</details>

The HIP decode column is the wall-decode run
`20261221064740889927-b7665b82`; its separate 32-token run
`20261221070627479688-2b897577` gives 252.21 tok/s against 248.54 WebGPU
(1.0148×). The strictest retained WebGPU wall comparator at 130,944 is 46.34
tok/s, making the HIP ratio 2.2691×. Prefill is compared separately below
because the wall-decode protocol does not measure prefill.

The native-protocol comparison adds all three canonical metrics:

| Prefix tokens | WebGPU prefill | HIP prefill | llama.cpp prefill | WebGPU decode | HIP decode | llama.cpp decode | WebGPU output | HIP output |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 911.40 | 1,033.24 | 1,182.3 | 232.16 | 234.30 | 208.2 | 219.88 | 223.38 |
| 512 | 1,403.06 | 2,117.34 | 3,514.8 | 224.90 | 231.08 | 202.1 | 137.69 | 161.74 |
| 2,048 | 1,327.90 | 1,985.50 | 2,167.9 | 221.18 | 227.69 | 187.5 | 60.48 | 80.54 |
| 8,192 | 1,023.53 | 1,556.29 | 935.6 | 203.72 | 211.49 | 180.1 | 14.84 | 21.83 |
| 16,384 | 800.11 | 1,208.85 | 529.2 | 185.36 | 194.47 | 164.4 | 6.05 | 9.01 |
| 32,768 | 414.89 | 766.03 | 282.7 | 156.05 | 161.84 | 140.9 | 1.60 | 2.94 |
| 65,536 | 204.55 | 416.20 | 146.3 | 119.07 | 127.99 | 109.6 | 0.40 | 0.81 |
| 130,944 | 70.99 | 168.26 | 74.0 | 81.40 | 89.30 | 74.6 | 0.07 | 0.16 |

The native HIP run is `20261219192336612749-985c9195`; its WebGPU comparator is
`20261218072514586392-73bfc8d9`. HIP exceeds WebGPU for every native
prefill, decode, and complete-burst output value in this table. The llama.cpp
columns are the retained Vulkan control shown above; their timing boundaries
differ from the AKAS native protocol.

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

## Radeon RX 6700 XT: retained HIP evidence

**LFM3-1.7B · QAD Q4_0 weights · FP16 KV · AMD Radeon RX 6700 XT · HIP**

The retained native run is `20261219192336612749-985c9195`. Its completed
qualification campaign winner is
[20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/report.json),
with separate model qualification record `20261221040708318092-ab827160`.

![LFM3-1.7B prefill and decode throughput on the AMD Radeon RX 6700 XT comparing WebGPU and HIP.](../assets/lfm3/hip-webgpu-throughput.svg)

Evidence: [main run report](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/report.json) ·
[main run record](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) ·
[wall-decode run](https://github.com/kreasof-ai/akas/blob/18dece2beda1e5741649262f5cd72696d2ddc508/benchmarks/runs/20261221064740889927-b7665b82/report.json) ·
[32-token wall run](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221070627479688-2b897577/report.json) ·
[full-prefix feature diagnostics](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221144719610003-1905f2d0/report.json).

Regenerate the plot from the archived run:

```sh
run=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261219192336612749-985c9195)
web=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261218072514586392-73bfc8d9)
uv run --no-sync python -m tools.lfm3_plot "$run/report.json" \
  docs/assets/lfm3/hip-webgpu-throughput.svg \
  --baseline-report "$web/report.json" \
  --title "LFM3-1.7B on AMD Radeon RX 6700 XT" \
  --subtitle "QAD Q4_0 weights  ·  HIP and WebGPU  ·  FP16 KV  ·  1 request × 128 output tokens  ·  December 2026" \
  --akas-label "AKAS · HIP" \
  --baseline-label "AKAS · WebGPU" \
  --footer "Native token-step timing · one retained sample per prefix after one warmup"
```

The archived runs contain the exact source snapshots, benchmark profiles,
program manifests, and kernel evidence.

## LFM3-1.7B Q4 with DFlash2 Q4: adaptive speculative decoding on HIP

**LFM3-1.7B QAD Q4_0 target · DFlash2 Q4_0 drafter · AMD Radeon RX 6700 XT · HIP**

This December 24, 2026 measurement uses a 12,288-context LFM3 target and a
1024-token-window DFlash2 draft. The target verifier uses the drafter's
48K-token compact vocabulary and maps predictions back to full token IDs.
Adaptive verification chooses from 2/4/8/16 tokens; this is not a fixed-16
run. Each dataset uses ten real prompts and up to 512 generated tokens with
EOS stopping.

The archived 1-token HIP reference is prefix-specific: 252.7 tok/s
(3.957 ms) at P32, 247.2 tok/s at P512, and 231.1 tok/s at P2048, as
documented above. Those archived measurements are not re-applied to
individual datasets or used for cross-protocol speedup claims. Adaptive
throughput below is emitted tokens divided by the complete adaptive decode
time, including proposal, verification, repair, and any target corrections.

| Dataset | Adaptive tok/s | Accepted / proposed | Acceptance |
| --- | ---: | ---: | ---: |
| MATH-500 | 363.60 | 4,018 / 11,100 | 36.20% |
| GSM8K | 386.86 | 3,367 / 8,810 | 38.22% |
| HumanEval | 308.63 | 3,955 / 12,265 | 32.25% |
| MBPP | 261.86 | 3,474 / 13,610 | 25.53% |
| MT-Bench | 248.48 | 3,576 / 13,904 | 25.72% |
| **Overall** | **302.14** | **18,390 / 59,689** | **30.81%** |

Adaptive decoding produced 24,133 tokens in 79.874 s. Acceptance is accepted
draft-path tokens divided by all draft tokens proposed to the verifier. The
verifier root/anchor is excluded, so a width-8 tree proposes 7 draft tokens
per round. Tree proposals count every candidate branch in the denominator;
this is not a chain-acceptance metric.

### Acceptance by proposed length

| Verifier width | Draft tokens proposed per round | Rounds | Accepted / proposed | Acceptance | Accepted draft tokens / round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 26 | 9 / 26 | 34.62% | 0.346 |
| 4 | 3 | 117 | 177 / 351 | 50.43% | 1.513 |
| 8 | 7 | 3,086 | 6,782 / 21,602 | 31.40% | 2.197 |
| 16 | 15 | 2,514 | 11,422 / 37,710 | 30.29% | 4.543 |
| **Overall** | — | **5,743** | **18,390 / 59,689** | **30.81%** | **3.202** |

Width 4 had the highest acceptance rate, while widths 8 and 16 accounted for
98% of rounds. The 24,133 emitted tokens equal 18,390 accepted draft-path
tokens plus 5,743 under the harness's accounting (one per round, normally the
target correction); rounds truncated by the output limit can end on an
accepted draft token. This is a throughput and acceptance showcase, not a
sequence-exact claim; the compact verifier's separate teacher-forced top-1
agreement is approximately 99.2%, which is in the **ideal** tier (at least
99%).

Archived evidence: [adaptive benchmark report](https://github.com/kreasof-ai/akas/blob/81fac2a54c246da760bb1dda777c3b27649f338b/benchmarks/runs/20261224093656609412-c0ab148a/report.json) ·
[run record](https://github.com/kreasof-ai/akas/blob/81fac2a54c246da760bb1dda777c3b27649f338b/benchmarks/runs/20261224093656609412-c0ab148a/run.json)
on archive branch `codex/artifacts/2026-12-002`. Retrieve it with:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261224093656609412-c0ab148a
```

## LFM3 DFlash2 with ZE/MZE fixed-randomness certificates on HIP

**LFM3-1.7B QAD Q4_0 target · DFlash2 Q4_0 drafter · AMD Radeon RX 6700 XT · HIP**

ZE and MZE reuse the DFlash2 draft tree, target tree prefill, commit, and
repair kernels. Two new device kernels implement the certificate path:
`dflash_ze_lattice` transforms the draft lattice to normalized
`log Φβ(q; u)` weights, and `dflash_certificate` performs prescribed-draw
selection, admissibility checks, longest-path selection, and bonus-token
emission. The certificate target uses the full-vocabulary Q6 head; the
existing top-k kernel applies top-k=64 before the nucleus filter, and the
single-thread selector consumes the resulting candidate list. No host-side
tree walk is used for ZE/MZE path selection.

The fixed random tape is a counter-based uniform keyed by seed 0, absolute
output position, and token id. ZE uses β=0.25 and the transformed DFlash2
lattice. MZE reuses the ordinary `v39/draft` tree. Exactness and monotonicity
are relative to the configured target sampler, not to the unfiltered
full-vocabulary distribution. MZE uses the reference top-p=0.95 setting.
The ZE top-p sweep selected 0.7 for this drafter/target pair; all settings
remain exact under their own fixed-randomness sampler.

The measurement uses the same ten real prompts per dataset, up to 512
generated tokens, and EOS stopping as the archived greedy run. MZE uses
adaptive 2/4/8/16-token verification; ZE uses fixed width 16. Timing is the
complete decode-many loop, including proposal, full-head verification,
repair, and target correction. Prefill is excluded.

| Dataset | Greedy adaptive tok/s | MZE adaptive tok/s | ZE fixed-16 tok/s |
| --- | ---: | ---: | ---: |
| MATH-500 | 363.60 | 458.88 | 399.48 |
| GSM8K | 386.86 | 429.33 | 387.21 |
| HumanEval | 308.63 | 351.65 | 311.61 |
| MBPP | 261.86 | 338.46 | 272.80 |
| MT-Bench | 248.48 | 288.63 | 245.58 |
| **Overall** | **302.14** | **360.14** | **309.09** |

MZE improves overall throughput by 19.20% and every dataset by 11.0–29.3%.
ZE improves overall throughput by 2.29%; it is ahead on four datasets and
1.17% behind on MT-Bench. These are separate sampler configurations, not a
claim that the two modes produce the same distribution.

| Dataset | MZE accepted / proposed | MZE acceptance | ZE accepted / proposed | ZE acceptance |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 | 4,042 / 7,930 | 50.97% | 4,025 / 11,655 | 34.53% |
| GSM8K | 3,399 / 7,146 | 47.57% | 3,410 / 10,485 | 32.52% |
| HumanEval | 4,128 / 9,662 | 42.72% | 4,080 / 15,450 | 26.41% |
| MBPP | 3,798 / 9,781 | 38.83% | 3,712 / 18,120 | 20.49% |
| MT-Bench | 3,752 / 10,641 | 35.26% | 3,685 / 20,280 | 18.17% |
| **Overall** | **19,119 / 45,160** | **42.34%** | **18,912 / 75,990** | **24.89%** |

The acceptance counts use the same definition as the greedy table: committed
draft-path tokens divided by proposed tree tokens, excluding the verifier
root. Adaptive and fixed-width denominators differ, so acceptance rates should
be read together with the proposed counts.

Independent host-side certificate checks pass for both modes across all four
verifier widths (2/4/8/16). MZE checked 320 rounds and 1,599 emitted tokens
with zero monotonicity failures; ZE checked 320 rounds and 1,539 emitted
tokens with zero exactness failures. The checks reconstruct top-k/top-p,
fixed-randomness draws, accepted paths, and bonus tokens from the target
logits.

Archived evidence:
[MZE report](https://github.com/kreasof-ai/akas/blob/182bc4d6a0e6ddee23ac9711582c7057cd91cdee/benchmarks/runs/20261224120334026875-ea58329b/report.json) ·
[MZE run](https://github.com/kreasof-ai/akas/blob/182bc4d6a0e6ddee23ac9711582c7057cd91cdee/benchmarks/runs/20261224120334026875-ea58329b/run.json) ·
[ZE report](https://github.com/kreasof-ai/akas/blob/182bc4d6a0e6ddee23ac9711582c7057cd91cdee/benchmarks/runs/20261224120055333160-927f49b5/report.json) ·
[ZE run](https://github.com/kreasof-ai/akas/blob/182bc4d6a0e6ddee23ac9711582c7057cd91cdee/benchmarks/runs/20261224120055333160-927f49b5/run.json)
on archive branch `codex/artifacts/2026-12-002`. Retrieve them with:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261224120334026875-ea58329b
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261224120055333160-927f49b5
```

## AIME 2026: 131,072-position HIP evaluation

On the RX 6700 XT, sampled AR answered **123/150** correctly. ZE with
verification scored **117/150**. Accepting every proposal produced only
**1–9 correct answers per 150**, despite accepting every proposed token.
The five language sets cover the same 30 underlying questions. Each language
column gives correct answers out of 30.

| Mode | EN | DE | FR | IT | ES | Total | Accuracy | EOS / box / context | Decode tokens/round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy AR | 24 | 24 | 23 | 20 | 24 | 115 | 76.7% | 0 / 146 / 4 | 1 |
| Sampled AR | 25 | 25 | 25 | 25 | 23 | 123 | 82.0% | 123 / 27 / 0 | 1 |
| Standard verified | 17 | 15 | 16 | 20 | 13 | 81 | 54.0% | 110 / 39 / 1 | 4.02 |
| Standard accept-all | 2 | 4 | 0 | 2 | 1 | 9 | 6.0% | 0 / 147 / 3 | 3.71 |
| ZE verified | 22 | 22 | 25 | 24 | 24 | 117 | 78.0% | 46 / 104 / 0 | 1.38 |
| ZE accept-all | 0 | 0 | 0 | 1 | 0 | 1 | 0.7% | 0 / 149 / 1 | 2.61 |
| MZE verified | 24 | 22 | 21 | 20 | 23 | 110 | 73.3% | 87 / 63 / 0 | 2.26 |
| MZE accept-all | 1 | 1 | 2 | 1 | 1 | 6 | 4.0% | 0 / 148 / 2 | 3.54 |

### AIME decode rate (tok/s)

Each rate is the sum of emitted decode tokens divided by the sum of elapsed
decode seconds for the same prompts. Overall covers 150 prompts; each language
covers 30. Timing includes generation-loop overhead and excludes prefill and
the first token. These are variable-length AIME diagnostics, separate from
the fixed-prefix throughput benchmarks.

| Mode | Overall | EN | DE | FR | IT | ES |
|---|---:|---:|---:|---:|---:|---:|
| Greedy AR | 126.31 | 136.41 | 121.19 | 130.16 | 122.99 | 125.60 |
| Sampled AR | 166.87 | 165.97 | 168.22 | 166.51 | 168.38 | 165.42 |
| Standard verified | 63.38 | 67.10 | 63.76 | 61.67 | 60.28 | 64.44 |
| Standard accept-all | 62.57 | 60.07 | 62.07 | 62.29 | 64.13 | 65.52 |
| ZE verified | 124.46 | 124.03 | 121.62 | 124.04 | 124.85 | 128.03 |
| ZE accept-all | 56.47 | 66.56 | 76.09 | 33.29 | 73.80 | 71.25 |
| MZE verified | 91.85 | 90.85 | 103.28 | 93.14 | 78.28 | 99.53 |
| MZE accept-all | 60.56 | 57.01 | 64.08 | 63.16 | 60.29 | 60.10 |

All modes received identical prompt IDs with thinking enabled. Only text after
`</think>` was scored. Missing answers count as wrong. A round containing both
EOS and a box is classified as EOS. The prompt and output share one context
without resets or repetition-based stops. The initial token is excluded from
decode counts. A target-only step can finish the context when the 16-position
draft block no longer fits.

The LFM3-1.7B QAD Q4_0 target uses 13 short convolutions, five 256-position
sliding attention layers and six full-attention layers. All five DFlash2 Q4_0
layers use full attention. Extending the draft beyond its configured 128,000
positions was experimental. Sampling used temperature 0.1, top-k 50, seed 0
and a 1.1 repetition penalty with 64-token history. Verified ZE and MZE used
certificate top-p 0.7 and 0.95, respectively.

Verified standard, ZE and MZE accepted 2,855,739/10,071,239,
752,269/3,042,134 and 1,705,174/4,938,795 proposed tree nodes. Their
accept-all counterparts emitted all 4,780,413, 2,708,143 and 4,667,237
proposed path tokens. These denominators differ: verified runs used native
16-candidate trees; accept-all sampled a path through an expanded 50-candidate
lattice. The results therefore cannot isolate the effect of verification.
Standard and MZE accept-all share the standard draft and differ in adaptive
cost settings. ZE uses its transformed lattice. All three bypass certificates.

**Evidence:** [AR, standard verified and ZE verified][fa1] ·
[MZE verified and standard accept-all][fa2] · [ZE and MZE accept-all][fa3].
Each archive run's `evidence/` contains a lossless tarball of the original
Recorder directory and `counts.json`. Counts are grouped by dataset, context
length bucket (inclusive upper bound), and commit width; zero means no
proposal. The tarballs include the harness, prompt data, program manifests,
source snapshots, token IDs and round traces. Decode timings are diagnostic;
they exclude prefill and the first token. No canonical throughput promotion
or independent full-model qualification is claimed.

[fa1]: https://github.com/kreasof-ai/akas/tree/2505a9f8c77cdf9cafd61ef48fb98392de81673c/benchmarks/runs
[fa2]: https://github.com/kreasof-ai/akas/tree/32a456184fcea374ac1f7e5a93a383d48703a473/benchmarks/runs
[fa3]: https://github.com/kreasof-ai/akas/tree/ab964d4a4cfd89c7ddfa98c92f26ba02d421b8ef/benchmarks/runs

## Historical AIME 2026 answer accuracy: lossy accept-all versus verification

**LFM3-1.7B QAD Q4_0 target · DFlash2 Q4_0 draft · AMD Radeon RX 6700 XT · HIP**

This experiment measures **answer accuracy**, not teacher-forced top-1 agreement.
Each configuration runs all 30 English AIME 2026 prompts and 30 prompts in each
of German, French, Italian, and Spanish from `ellamind/aime26-multilingual`
(150 prompts). Generation has no fixed output-token limit. It stops at EOS, a
completed boxed/final answer, the model context ceiling, or a detected
repetition stall. Stalled and truncated runs count as incorrect and are
reported separately.

The requested sampler is **temperature 0.1, top-k 50, and repetition penalty
1.1**. AR and lossy accept-all use it directly; the verified targets are
recompiled with the same sampler in their decode and verify_tree graphs. ZE
and MZE retain their certificate acceptance rules with top-k 50 and their
existing top-p values (0.7 and 0.95). The sampler is on device, including a
stateful AR history, rather than a host logits readback per token. The
AR-greedy control uses the original retained program with argmax decoding.

Lossy accept-all selects a root-to-leaf path from the adaptive draft tree and
advances target state through the existing prefill path. It performs **no
verify_tree call**, no certificate, and no target correction. Greedy and MZE
lossy share the `v39/draft` tree; ZE lossy uses `v50ze/draft`.

| Configuration | Correct | Accuracy | Completed | Stalled | Truncated | tok/s | vs sampled AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AR sampled](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261224152146638194-8d48e081/report.json) | 72/150 | 48.00% | 99 | 51 | 0 | 176.13 | 1.000× |
| [AR greedy control](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261224171337730376-4a2cd728/report.json) | 45/150 | 30.00% | 65 | 85 | 0 | 162.10 | 0.920× |
| [Greedy verified](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261224183948878399-2fe9e190/report.json) | 22/150 | 14.67% | 30 | 93 | 27 | 122.93 | 0.698× |
| [Greedy lossy](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261224203052613346-5fb061ff/report.json) | 0/150 | 0.00% | 15 | 127 | 8 | 72.30 | 0.410× |
| [ZE verified](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261224225939446699-a4cf5262/report.json) | 62/150 | 41.33% | 72 | 40 | 38 | 140.21 | 0.796× |
| [ZE lossy](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261225005905071983-1ee146e6/report.json) | 0/150 | 0.00% | 77 | 41 | 32 | 71.75 | 0.407× |
| [MZE verified](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261225051502534486-6d96b2da/report.json) | 51/150 | 34.00% | 66 | 55 | 29 | 134.90 | 0.766× |
| [MZE lossy](https://github.com/kreasof-ai/akas/blob/4c68da9b3e827db4a893b96d34f92b0bf37289b4/benchmarks/runs/20261225070705937734-8ecf3a86/report.json) | 1/150 | 0.67% | 17 | 115 | 18 | 67.53 | 0.383× |

| Configuration | English | German | French | Italian | Spanish |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR sampled | 15/30 (50.0%) | 12/30 (40.0%) | 13/30 (43.3%) | 16/30 (53.3%) | 16/30 (53.3%) |
| AR greedy control | 11/30 (36.7%) | 7/30 (23.3%) | 9/30 (30.0%) | 9/30 (30.0%) | 9/30 (30.0%) |
| Greedy verified | 3/30 (10.0%) | 4/30 (13.3%) | 5/30 (16.7%) | 3/30 (10.0%) | 7/30 (23.3%) |
| Greedy lossy | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) |
| ZE verified | 12/30 (40.0%) | 12/30 (40.0%) | 13/30 (43.3%) | 13/30 (43.3%) | 12/30 (40.0%) |
| ZE lossy | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) |
| MZE verified | 10/30 (33.3%) | 11/30 (36.7%) | 12/30 (40.0%) | 10/30 (33.3%) | 8/30 (26.7%) |
| MZE lossy | 0/30 (0.0%) | 0/30 (0.0%) | 1/30 (3.3%) | 0/30 (0.0%) | 0/30 (0.0%) |

The result is unambiguous: **lossy accept-all is not a speedup here**. It is
slower than sampled AR in every configuration because the accepted path is
replayed through the target prefill graph, and uncorrected draft errors cause
long stalls or context-length truncation. ZE and MZE verification preserve far
more answer accuracy than their lossy counterparts. One ZE-verified answer was
recovered by the bounded integer fallback; every other correct answer was an
explicit boxed or final-answer phrase.

The AR rate difference is not a different transformer kernel. A 128-step
GPU-feedback probe of the retained `d7de74bf…` program measures **252.789
tok/s**, while the same program with the on-device sampler measures **197.511
tok/s**. The end-to-end AIME rates above also include answer detection and
readback, so they are not the native-protocol decode figures. The sampled-AR
run uses a recompiled program with the sampler; the greedy control uses the
original archived program.

All eight run records and their `answer_accuracy.json`, `report.json`, and
`run.json` artifacts are on archive branch `codex/artifacts/2026-12-002` at
commit `4c68da9b3e827db4a893b96d34f92b0bf37289b4`. For example:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261224152146638194-8d48e081
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261225005905071983-1ee146e6
```
