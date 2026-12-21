# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## lfm3-1.7b / q4_0 / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm3-1.7b-q4_0-hip-float16-ar) | [llama cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-llama-cuda-q4_0-ar) | [llama vulkan default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-llama-vulkan-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 1,013.0 | — | — |
| 1 | 512 | 2,114.4 | — | — |
| 1 | 2048 | 1,979.9 | — | — |
| 1 | 8192 | 1,550.1 | — | — |
| 1 | 16384 | 1,205.2 | — | — |
| 1 | 32768 | 755.3 | — | — |
| 1 | 65536 | 418.7 | — | — |
| 1 | 130944 | 165.0 | — | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm3-1.7b-q4_0-hip-float16-ar) | [llama cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-llama-cuda-q4_0-ar) | [llama vulkan default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-llama-vulkan-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 205.2 | — | — |
| 1 | 512 | 202.5 | — | — |
| 1 | 2048 | 199.5 | — | — |
| 1 | 8192 | 186.7 | — | — |
| 1 | 16384 | 171.4 | — | — |
| 1 | 32768 | 146.3 | — | — |
| 1 | 65536 | 117.2 | — | — |
| 1 | 130944 | 84.4 | — | — |

### Complete-burst output tok/s

| B | Prefix | [akas hip float16 / reported transport](AKAS.md#lfm3-1.7b-q4_0-hip-float16-ar) | [llama cuda default / reported transport](BASELINES.md#baseline-lfm3-1.7b-llama-cuda-q4_0-ar) | [llama vulkan default / reported transport](BASELINES.md#baseline-lfm3-1.7b-llama-vulkan-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 193.8 | — | — |
| 1 | 512 | 147.2 | — | — |
| 1 | 2048 | 76.6 | — | — |
| 1 | 8192 | 21.5 | — | — |
| 1 | 16384 | 8.9 | — | — |
| 1 | 32768 | 2.9 | — | — |
| 1 | 65536 | 0.8 | — | — |
| 1 | 130944 | 0.2 | — | — |
