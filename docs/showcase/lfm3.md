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
