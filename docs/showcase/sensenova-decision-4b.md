# SenseNova-Decision-4B decision inference

[All showcases](README.md)

**SenseNova-Decision-4B · Block-scaled FP8 and BF16 weights · NVIDIA L40S (46,068 MiB) · CUDA**

SenseNova-Decision-4B answers a classification question in one forward pass.
Its 255-class head reads the final live token, and the caller selects the
answer codes for the question. At 64 concurrent requests, AKAS processed
**28,731 text tokens/s** or **16,838 multimodal tokens/s**.

The `decision-forward-v1` measurements cover concurrency 1, 4, 16 and 64.
Each point shows the median of three repetitions after one warmup. Text
prompts contain 2,048 tokens. Each vision prompt contains 1,024 merged image
tokens from a 1024×1024 image and 128 text tokens.

**Timing boundaries differ.** AKAS times the executor in groups of up to four
requests, using synthetic token IDs and image patches already on the GPU.
The frozen BF16 SenseNova Predictor processes requests serially and includes
input preparation. Its vision run uses a shorter system instruction to fit
the text budget. The two series do not establish an end-to-end speedup.

![SenseNova-Decision-4B text and vision throughput on NVIDIA L40S. AKAS FP8 times batched forwards; SenseNova Predictor BF16 includes input preparation.](../assets/sensenova-decision-4b/throughput.svg)

<details>
<summary>Decision-forward throughput (tokens per second)</summary>

**Text · 2048 tokens per request**

| Concurrent requests | AKAS FP8 † | Predictor BF16 † | Estimated AKAS MFU |
| ---: | ---: | ---: | ---: |
| 1 | 30,090.6 | 17,825.3 | 74.7% |
| 4 | 29,722.7 | 17,840.6 | 73.8% |
| 16 | 29,249.6 | 17,766.8 | 72.6% |
| 64 | 28,730.9 | 17,678.1 | 71.3% |

**Vision · 1024×1024 image + 128 tokens per request**

| Concurrent requests | AKAS FP8 † | Predictor BF16 † | Estimated AKAS MFU |
| ---: | ---: | ---: | ---: |
| 1 | 17,682.2 | 8,804.1 | 43.9% |
| 4 | 16,972.5 | 8,870.7 | 42.1% |
| 16 | 16,951.7 | 8,919.7 | 42.1% |
| 64 | 16,838.1 | 8,874.7 | 41.8% |

</details>

† Both profiles retain timing evidence only. The AKAS operations passed
their individual numerical checks. Independent full-model classification
agreement remains unverified.

AKAS uses E4M3 weights with 128×128 block scales and dynamic activation
scales for the large language projections. Fusing the recurrent convolution
with input preparation and the MLP projections with SwiGLU reduces memory
traffic. The vision tower and classification head retain BF16 weights.

Estimated model FLOP utilization (MFU) ranges from **71.3–74.7% on text**
and **41.8–43.9% on vision**. Following the [Elephant-1](elephant-1.md)
convention, the estimate is `2 × 4,547,151,364 × tokens/s ÷ 366.5 TFLOP/s`.
It counts the full checkpoint even when layers are inactive and uses the
L40S dense BF16 peak for mixed-precision execution. Actual GPU utilization
can differ.

[Model package and decision interface](../../src/akas/models/sensenova_decision/) ·
[Benchmark declaration](../../benchmarks/models/sensenova-decision-4b.json) ·
[Text report](https://github.com/kreasof-ai/akas/blob/8c82e08afbfb82d497fa406e32c0e38613bb90ec/benchmarks/reports/20261229T205715Z-4dcf3e614b67/README.md) ·
[Vision report](https://github.com/kreasof-ai/akas/blob/8c82e08afbfb82d497fa406e32c0e38613bb90ec/benchmarks/reports/20261229T203616Z-4e64b83528b9/README.md) ·
[Retained run index](../../benchmarks/RESULTS.md)

## Serving with `POST /v1/systemone`

Follow the [L40S download and boot instructions](../../src/akas/models/sensenova_decision/README.md#fresh-l40s-provider)
to fetch the [exact runtime binaries](https://github.com/kreasof-ai/akas/releases/tag/sensenova-l40s-4b31b094)
without compilation or schedule search. The example below uses `sense-mm-compact`
(1,152 tokens, independent images). The camera provider uses `sense-shared`
(1,280 tokens, one image per group of up to four questions). Both use
`sense-text-residual` and the included `sense-patches` bundle.
It lets CUDA convert RGB bytes directly into BF16 patches. The chart above
excludes HTTP handling, image decoding and upload.

With the three local bundles in place, start the server and send a request
from a second terminal:

```sh
uv run --no-sync akas serve --systemone --factory akas.models.sensenova_decision.interface:service \
  --config '{"checkpoint":"build/checkpoints/sensenova-decision-4b/bf16","bundle":"build/sense-text-residual","vision_bundle":"build/sense-mm-compact","patch_bundle":"build/sense-patches"}'
```

```sh
curl http://127.0.0.1:8103/v1/systemone -H 'Content-Type: application/json' \
  -d '{"state":"Paris is the capital of France.","questions":{"capital":{"type":"choice","instructions":"What is the capital of France?","criteria":{"Rome":"Rome","Paris":"Paris"}}}}'
```

Read the result at `answers.capital.choice`. For vision, put one image asset
ID at the start of `state` and supply its base64 PNG or JPEG in `assets`.
For text-only serving, omit `vision_bundle` and `patch_bundle`.

<details>
<summary>Regenerate the plot from the benchmark archive</summary>

```sh
text_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261229T205715Z-4dcf3e614b67)
vision_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261229T203616Z-4e64b83528b9)
uv run --no-sync python -m tools.plot_comparison \
  "$text_report/report.json" \
  --decision-vision "$vision_report/report.json" \
  --out docs/assets/sensenova-decision-4b/throughput.svg \
  --title 'SenseNova-Decision-4B on NVIDIA L40S' \
  --subtitle 'CUDA  ·  2,048-token text / 1024² image + 128 tokens  ·  December 29, 2026' \
  --footer 'Median and range of 3 runs after 1 warmup · decision-forward-v1 · Classification agreement unverified.
AKAS times batched forwards with inputs prepared in advance. Predictor includes preparation and handles requests serially.' \
  --hashsalt akas-sensenova-decision-showcase
```

</details>
