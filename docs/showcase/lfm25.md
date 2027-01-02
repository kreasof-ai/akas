# LFM2.5 language models

[All showcases](README.md)

## L40S: FP16 and SealKV K4V4

**LFM2.5-24B-A2B-FP8 · Block-scaled FP8 weights · NVIDIA L40S (46,068 MiB) · CUDA**

Results from the [November 1, 2026 comparison](https://github.com/kreasof-ai/akas/blob/f19575adf59fa682eb15ac3756de0f62a8320728/benchmarks/reports/20261101T074055Z-ad51ac551826/COMPARISON.md),
with the [qualified SealKV K4V4 run](https://github.com/kreasof-ai/akas/blob/8686bb7f179a95a8bf95ddcd7fdd61cc6b397266/benchmarks/runs/20261211222707860152-c1001d42/run.json)
added as a fourth configuration, across concurrent batch sizes 1 through 256 with
2,048 prompt tokens and 128 total output tokens per request. All four
configurations use identical official checkpoint bytes, deterministic synthetic
prompt IDs and pure autoregressive decoding. AKAS FP16, vLLM 0.31.0 and SGLang
0.5.21 use 16-bit KV; SealKV K4V4 uses a BF16 sink/window and CPTC-4 sealed blocks.
Rates are medians of three retained repetitions after one warmup.

![LFM2.5-24B-A2B-FP8 prefill and decode throughput with observed sample ranges across concurrent requests 1 through 256, comparing AKAS FP16, AKAS SealKV K4V4, vLLM and SGLang on NVIDIA L40S.](../assets/lfm2.5-24b-a2b-fp8-l40s/throughput.svg)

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

## H200: FP16 against vLLM and SGLang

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

## Radeon RX 6700 XT: Q4_0 on WebGPU and HIP

**LFM2.5-2.6B · Q4_0 weights · AMD Radeon RX 6700 XT (12 GB) · Vulkan**

Results from the [October 25, 2026 comparison](https://github.com/kreasof-ai/akas/blob/1313601fac2716250811b46f727493a64df4b82d/benchmarks/reports/20261024T191042Z-60f28059ed28/COMPARISON.md),
with one request generating 128 tokens. All rates are tokens per second;
both runtimes use FP16 KV.

![Prefill and decode throughput across prefixes 32 through 130,944, comparing AKAS WebGPU, AKAS HIP and llama.cpp with FP16 KV on AMD Radeon RX 6700 XT.](../assets/lfm25/rx6700xt-q4-throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

| Mode | Phase | Prefix tokens | AKAS WebGPU FP16 KV | AKAS HIP FP16 KV | HIP / WebGPU | llama.cpp FP16 KV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Autoregressive | Prefill | 32 | 458.0 | 665.7 | 1.4537× | 921.0 |
| Autoregressive | Prefill | 512 | 974.8 | 1,409.2 | 1.4456× | 2,596.5 |
| Autoregressive | Prefill | 2,048 | 953.1 | 1,298.4 | 1.3623× | 2,470.2 |
| Autoregressive | Prefill | 8,192 | 835.6 | 982.2 | 1.1754× | 1,997.9 |
| Autoregressive | Prefill | 16,384 | 712.8 | 737.7 | 1.0350× | 1,556.3 |
| Autoregressive | Prefill | 32,768 | 556.0 | 684.2 | 1.2305× | 1,068.5 |
| Autoregressive | Prefill | 65,536 | 386.2 | 532.1 | 1.3778× | 655.5 |
| Autoregressive | Prefill | 130,944 | 239.5 | 369.0 | 1.5411× | 367.6 |
| Autoregressive | Decode | 32 | 169.8 | 176.2 | 1.0374× | 165.4 |
| Autoregressive | Decode | 512 | 168.5 | 175.3 | 1.0407× | 161.5 |
| Autoregressive | Decode | 2,048 | 163.3 | 172.2 | 1.0544× | 160.8 |
| Autoregressive | Decode | 8,192 | 152.9 | 160.6 | 1.0502× | 151.5 |
| Autoregressive | Decode | 16,384 | 139.8 | 147.5 | 1.0549× | 144.0 |
| Autoregressive | Decode | 32,768 | 122.2 | 126.9 | 1.0386× | 127.9 |
| Autoregressive | Decode | 65,536 | 97.1 | 106.7 | 1.0980× | 105.2 |
| Autoregressive | Decode | 130,944 | 68.2 | 78.2 | 1.1473× | 78.2 |

</details>

The WebGPU column uses the fastest retained AKAS WebGPU value for each
phase/prefix across the three archived AKAS runs; HIP values are from
`20270102002812537748-d95ea24c`. HIP exceeds the fastest WebGPU value at every
retained prefix and phase. Compared with the previous retained HIP run
`20261219185403770189-dc034df6` on the same native token-step protocol, HIP
decode improves at all eight prefixes (68.5 to 78.2 tok/s at 130,944 tokens,
+14.2%) and prefill improves by 11.5% at 32 tokens (596.8 to 665.7 tok/s).

Complete-burst output throughput is also retained for every prefix:

| Prefix tokens | AKAS WebGPU output tok/s | AKAS HIP output tok/s | HIP / WebGPU | llama.cpp FP16 KV output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 156.53 | 166.46 | 1.0634× | — |
| 512 | 100.07 | 117.67 | 1.1760× | — |
| 2,048 | 43.74 | 55.29 | 1.2642× | — |
| 8,192 | 12.04 | 14.02 | 1.1646× | — |
| 16,384 | 5.36 | 5.55 | 1.0357× | — |
| 32,768 | 2.13 | 2.62 | 1.2265× | — |
| 65,536 | 0.75 | 1.03 | 1.3752× | — |
| 130,944 | 0.23 | 0.36 | 1.5393× | — |

The archived llama.cpp run does not record complete-burst output throughput, so
that column is marked rather than estimated.

These are reported phase rates with one retained sample per prefix. AKAS preloads
its phases; llama.cpp has one warmup per prefix. Timing boundaries differ.
Complete-burst output for AKAS is shown separately above; it is not used to infer
end-to-end parity with llama.cpp. See the
[tuning report](https://github.com/kreasof-ai/akas/blob/1313601fac2716250811b46f727493a64df4b82d/benchmarks/reports/20261024T191042Z-60f28059ed28/TUNING.md)
for mixed-precision prefill, FP32 decode arithmetic, qualification and output
agreement, and the [replay instructions](https://github.com/kreasof-ai/akas/blob/2a5fff2394e5822373e18fdb9f072c9d204169e8/benchmarks/runs/20261025123404575934-98dca4dc/REPRODUCE.md)
for retained programs and plotting commands.

The chart above plots the exact WebGPU (best per prefix), HIP and llama.cpp
values in the table; see the regeneration command at the bottom of this section.
The original October WebGPU/llama.cpp plot is also available from the archived
report (`python -m tools.benchmark_archive fetch reports 20261024T191042Z-60f28059ed28`,
then `uv run python -m tools.vulkan_plot REPORT_DIRECTORY/report.json build/throughput.png`).

## Radeon RX 6700 XT: retained HIP evidence

**LFM2.5-2.6B · Q4_0 weights · FP16 KV · AMD Radeon RX 6700 XT · HIP**

The best complete retained HIP run is `20270102002812537748-d95ea24c`. It uses
the native token-step protocol (`native-token-step-v2`) with one request, 128
generated tokens, one warmup and one retained sample per prefix, linked to model
qualification `20270101235648488249-d9699bb6`. The table above adds this run as
the HIP column beside the fastest retained WebGPU values. It improves decode
over the previous HIP run `20261219185403770189-dc034df6` at every prefix
(176.2 vs 175.5 tok/s at 32 tokens; 78.2 vs 68.5 tok/s at 130,944) with identical
greedy token IDs on every sequence.

![LFM2.5-2.6B prefill and decode throughput on the AMD Radeon RX 6700 XT comparing WebGPU and HIP.](../assets/lfm25/hip-webgpu-throughput.svg)

Evidence: [run report](https://github.com/kreasof-ai/akas/blob/5b555ee85b0cc3e40d93d0eada1e4dd8d0e9013f/benchmarks/runs/20270102002812537748-d95ea24c/report.json) · [run record and artifacts](https://github.com/kreasof-ai/akas/blob/5b555ee85b0cc3e40d93d0eada1e4dd8d0e9013f/benchmarks/runs/20270102002812537748-d95ea24c/run.json) · [linked model qualification](https://github.com/kreasof-ai/akas/blob/5b555ee85b0cc3e40d93d0eada1e4dd8d0e9013f/benchmarks/runs/20270101235648488249-d9699bb6/report.json) · previous HIP run `20261219185403770189-dc034df6` ([archived report](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/report.json)).

Regenerate both charts above from the retained runs:

```sh
run=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20270102002812537748-d95ea24c)
w1=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261025121928791585-816cf540)
w2=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261024182401411794-847a6f68)
w3=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261024215325218226-fd38f777)
llama=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261024191042883833-974e6fff)

RUN_DIR="$run" W_DIRS="$w1 $w2 $w3" LLAMA_DIR="$llama" uv run --no-sync python - <<'PY'
import json, os
from pathlib import Path
from tools.lfm3_plot import plot

prefixes = [32, 512, 2048, 8192, 16384, 32768, 65536, 130944]
best = {n: {"prefill_tok_s": 0.0, "decode_tok_s": 0.0} for n in prefixes}
for folder in os.environ["W_DIRS"].split():
    for row in json.loads(Path(folder, "report.json").read_text())["results"]:
        entry = best[row["case"]["prompt"]]
        entry["prefill_tok_s"] = max(entry["prefill_tok_s"], row["summary"]["prefill_tokens_per_second"]["median"])
        entry["decode_tok_s"] = max(entry["decode_tok_s"], row["summary"]["decode_tokens_per_second"]["median"])
for entry in best.values():
    entry["samples"] = [{"prefill_tokens_per_second": entry["prefill_tok_s"], "decode_tokens_per_second": entry["decode_tok_s"]}]
web_prof = [{"kind": "baseline", "measurements": [{**best[n], "prefix": n} for n in prefixes]}]

hip_rows = json.loads(Path(os.environ["RUN_DIR"], "report.json").read_text())["results"]
hip_prof = [{"kind": "akas", "measurements": [
    {"prefix": r["case"]["prompt"],
     "prefill_tok_s": r["summary"]["prefill_tokens_per_second"]["median"],
     "decode_tok_s": r["summary"]["decode_tokens_per_second"]["median"],
     "samples": [{"prefill_tokens_per_second": r["summary"]["prefill_tokens_per_second"]["median"],
                  "decode_tokens_per_second": r["summary"]["decode_tokens_per_second"]["median"]}]}
    for r in sorted(hip_rows, key=lambda x: x["case"]["prompt"])]}]

llama_rows = json.loads(Path(os.environ["LLAMA_DIR"], "report.json").read_text())["results"]
llama_prof = [{"kind": "llama", "measurements": [
    {"prefix": r["case"]["prompt"], "prefill_tok_s": r["samples"][0]["prefill_tokens_per_second"],
     "decode_tok_s": r["samples"][0]["decode_tokens_per_second"], "samples": [r["samples"][0]]}
    for r in sorted(llama_rows, key=lambda x: x["case"]["prompt"])]}]

Path("build").mkdir(exist_ok=True)
Path("build/lfm25-plot-web.json").write_text(json.dumps({"profiles": web_prof}))
Path("build/lfm25-plot-all.json").write_text(json.dumps({"profiles": hip_prof + web_prof + llama_prof}))

plot("build/lfm25-plot-all.json", "docs/assets/lfm25/rx6700xt-q4-throughput.svg",
     title="LFM2.5-2.6B Q4_0 on AMD Radeon RX 6700 XT",
     subtitle="Q4_0 weights  ·  AKAS HIP, AKAS WebGPU and llama.cpp  ·  FP16 KV  ·  1 request × 128 output tokens",
     akas_label="AKAS · HIP", baseline_label="AKAS · WebGPU (best per prefix)", llama_label="llama.cpp · Vulkan",
     footer="Native token-step timing for AKAS (one retained sample per prefix after one warmup) · llama.cpp server eval phases · Phase boundaries differ across runtimes.",
     hashsalt="akas-lfm25-rx6700xt-q4-v1")

plot("build/lfm25-plot-all.json", "docs/assets/lfm25/hip-webgpu-throughput.svg",
     title="LFM2.5-2.6B on AMD Radeon RX 6700 XT",
     subtitle="Q4_0 weights  ·  HIP, WebGPU and llama.cpp  ·  FP16 KV  ·  1 request × 128 output tokens  ·  January 2027",
     akas_label="AKAS · HIP", baseline_label="AKAS · WebGPU (best per prefix)", llama_label="llama.cpp · Vulkan",
     footer="Native token-step timing · one retained sample per prefix after one warmup",
     hashsalt="akas-lfm25-hip-webgpu-v2")
PY
```

The retained run directories and archive catalog contain the exact source
snapshots, benchmark profiles, program manifests, and kernel evidence.
