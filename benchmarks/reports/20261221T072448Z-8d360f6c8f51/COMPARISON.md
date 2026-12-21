# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## lfm2.5-2.6b / q4_0 / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | [llama cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-llama-cuda-q4_0-ar) | [llama vulkan default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-llama-vulkan-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 595.3 | — | — |
| 1 | 512 | 589.0 | — | — |
| 1 | 2048 | 557.4 | — | — |
| 1 | 8192 | 463.3 | — | — |
| 1 | 16384 | 379.0 | — | — |
| 1 | 32768 | 277.4 | — | — |
| 1 | 65536 | 178.4 | — | — |
| 1 | 130944 | 106.4 | — | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | [llama cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-llama-cuda-q4_0-ar) | [llama vulkan default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-llama-vulkan-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 160.8 | — | — |
| 1 | 512 | 158.7 | — | — |
| 1 | 2048 | 156.1 | — | — |
| 1 | 8192 | 145.4 | — | — |
| 1 | 16384 | 133.2 | — | — |
| 1 | 32768 | 114.2 | — | — |
| 1 | 65536 | 90.5 | — | — |
| 1 | 130944 | 65.9 | — | — |

### Complete-burst output tok/s

| B | Prefix | [akas hip float16 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | [llama cuda default / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-llama-cuda-q4_0-ar) | [llama vulkan default / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-llama-vulkan-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 150.2 | — | — |
| 1 | 512 | 76.7 | — | — |
| 1 | 2048 | 28.5 | — | — |
| 1 | 8192 | 6.9 | — | — |
| 1 | 16384 | 2.9 | — | — |
| 1 | 32768 | 1.1 | — | — |
| 1 | 65536 | 0.3 | — | — |
| 1 | 130944 | 0.1 | — | — |
