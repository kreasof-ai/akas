# Inkling-2-Mini on NVIDIA L4

[All showcases](README.md)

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
