# Nanbeige 4.3 language inference

[All showcases](README.md)

## Radeon RX 6700 XT: HIP and WebGPU

**Nanbeige4.3-3B · Q4_K_M weights · FP8 KV cache · AMD Radeon RX 6700 XT**

The main HIP run is
[20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/report.json)
and the WebGPU comparator is
[20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/report.json).
Both use `client-stream-burst-v1` on `nanbeige-long-context-v1`, with 128
generated tokens per request. Rates are tokens per second; higher is better.

![Nanbeige4.3-3B prefill and decode throughput on the AMD Radeon RX 6700 XT comparing WebGPU and HIP.](../assets/nanbeige/hip-webgpu-throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

| Prefix tokens | WebGPU prefill | HIP prefill | WebGPU decode | HIP decode | WebGPU output | HIP output |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 94.53 | 128.78 | 62.16 | 63.39 | 53.72 | 56.81 |
| 512 | 270.86 | 412.71 | 55.79 | 60.32 | 30.71 | 38.24 |
| 2,048 | 253.55 | 364.01 | 53.55 | 53.90 | 12.25 | 16.03 |
| 8,192 | 179.57 | 234.47 | 38.98 | 41.07 | 2.62 | 3.37 |
| 16,384 | 130.09 | 158.23 | 26.77 | 28.32 | 0.98 | 1.18 |
| 32,768 | 84.25 | 93.94 | 18.01 | 18.72 | 0.32 | 0.36 |
| 65,408 | 48.75 | 51.94 | 4.27 | 11.52 | 0.09 | 0.10 |

</details>

HIP is faster for every main-workload metric. The closest case is 2048 decode
at 1.0066×; 65,408 decode is 2.7006×. The native qualification campaign winner
is
[20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/report.json).

The FP8 cross-provider feature diagnostic did not meet the fixed 1% relative
error gate: retained errors range from 0.0078 to 0.0255 across the seven
prefixes. That run,
[20261221154052192380-ed85a548](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221154052192380-ed85a548/report.json),
is preserved as a failed qualification. The native campaign and speed results
stand, but full feature qualification is not claimed for the FP8 bundle.

Fetch the main run to inspect its source snapshot, benchmark profile, program
manifests, kernel evidence, and raw samples:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220075346133576-2397524e
```

Regenerate the plot from the archived run:

```sh
run=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220075346133576-2397524e)
web=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261210105356539208-e0e27680)
uv run --no-sync python -m tools.lfm3_plot "$run/report.json" \
  docs/assets/nanbeige/hip-webgpu-throughput.svg \
  --baseline-report "$web/report.json" \
  --title "Nanbeige4.3-3B on AMD Radeon RX 6700 XT" \
  --subtitle "Q4_K_M weights  ·  HIP and WebGPU  ·  FP8 KV  ·  1 request × 128 output tokens  ·  December 2026" \
  --akas-label "AKAS · HIP" \
  --baseline-label "AKAS · WebGPU" \
  --footer "Client stream burst timing · one retained sample per prefix"
```
