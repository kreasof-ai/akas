# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## nanbeige-4.3-3b / q4_k_m / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas hip fp8 / native-token-step-v2 / reported transport](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | [llama cuda default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-llama-cuda-q4_k_m-ar) | [llama vulkan default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-llama-vulkan-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 139.0 | — | — |
| 1 | 512 | 148.1 | — | — |
| 1 | 2048 | 140.3 | — | — |
| 1 | 8192 | 114.2 | — | — |
| 1 | 16384 | 91.4 | — | — |
| 1 | 32768 | 65.2 | — | — |
| 1 | 65408 | 41.5 | — | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas hip fp8 / native-token-step-v2 / reported transport](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | [llama cuda default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-llama-cuda-q4_k_m-ar) | [llama vulkan default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-llama-vulkan-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 62.6 | — | — |
| 1 | 512 | 59.4 | — | — |
| 1 | 2048 | 54.4 | — | — |
| 1 | 8192 | 41.0 | — | — |
| 1 | 16384 | 28.3 | — | — |
| 1 | 32768 | 18.7 | — | — |
| 1 | 65408 | 11.5 | — | — |

### Complete-burst output tok/s

| B | Prefix | [akas hip fp8 / reported transport](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | [llama cuda default / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-llama-cuda-q4_k_m-ar) | [llama vulkan default / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-llama-vulkan-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 56.6 | — | — |
| 1 | 512 | 22.9 | — | — |
| 1 | 2048 | 7.6 | — | — |
| 1 | 8192 | 1.7 | — | — |
| 1 | 16384 | 0.7 | — | — |
| 1 | 32768 | 0.3 | — | — |
| 1 | 65408 | 0.1 | — | — |
