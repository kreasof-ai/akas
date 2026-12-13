# Elephant-1 decision inference

[All showcases](README.md)

**Elephant-1 · BF16 and block-scaled FP8 weights · NVIDIA L40S (46,068 MiB) · CUDA**

Elephant-1 is a decision model, not a next-token generator. Each request runs
one non-autoregressive `slot_lm` forward and reads the answer-slot logits for
`noul`, `choice` and `score` questions. Measurements use the
`decision-forward-v1` protocol at concurrency 1, 4, 16 and 64, with three
retained repetitions after one warmup. Text prompts contain 2,048 tokens;
multimodal requests use a 1024×1024 image plus 128 text tokens. OneJev is the
frozen BF16 baseline, measured once and reused unchanged.

![Elephant-1 decision throughput for text and multimodal requests, comparing AKAS BF16, AKAS FP8 and OneJev BF16 on NVIDIA L40S.](../assets/elephant-1/throughput.svg)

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
[Model package and decision interface](../../src/akas/models/elephant1/) ·
[Benchmark declaration](../../benchmarks/models/elephant-1.json) ·
[Text report](https://github.com/kreasof-ai/akas/blob/0a336aaae67fdfd6f688cda7dee78989ee36fd5a/benchmarks/reports/20261207T010534Z-bb2f492907c7/README.md) ·
[Vision report](https://github.com/kreasof-ai/akas/blob/0a336aaae67fdfd6f688cda7dee78989ee36fd5a/benchmarks/reports/20261207T011128Z-f871093b36eb/README.md) ·
[Retained run index](../../benchmarks/RESULTS.md)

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
