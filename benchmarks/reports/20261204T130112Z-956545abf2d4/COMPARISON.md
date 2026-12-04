# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## inkling-2-mini / q4_k_m / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / native-token-step-v2 / reported transport](AKAS.md#inkling-2-mini-q4_k_m-cuda-bfloat16-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-inkling-2-mini-vllm-cuda-q4_k_m-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-inkling-2-mini-sglang-cuda-q4_k_m-ar) | [llama cuda default / client-stream-burst-v1 / reported transport](BASELINES.md#baseline-inkling-2-mini-llama-cuda-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 350.5 | — | — | 335.8 |
| 1 | 512 | 1,170.9 | — | — | 580.1 |
| 1 | 2048 | 1,910.6 | — | — | 577.9 |
| 1 | 8192 | 1,817.3 | — | — | 557.5 |
| 1 | 16384 | 1,758.1 | — | — | 529.2 |
| 1 | 32768 | 1,669.0 | — | — | 487.9 |
| 1 | 65536 | 1,555.3 | — | — | 433.5 |
| 1 | 130944 | 1,367.0 | — | — | 352.3 |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / native-token-step-v2 / reported transport](AKAS.md#inkling-2-mini-q4_k_m-cuda-bfloat16-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-inkling-2-mini-vllm-cuda-q4_k_m-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-inkling-2-mini-sglang-cuda-q4_k_m-ar) | [llama cuda default / client-stream-burst-v1 / reported transport](BASELINES.md#baseline-inkling-2-mini-llama-cuda-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 42.4 | — | — | 43.3 |
| 1 | 512 | 41.7 | — | — | 42.3 |
| 1 | 2048 | 40.3 | — | — | 41.1 |
| 1 | 8192 | 38.8 | — | — | 39.5 |
| 1 | 16384 | 37.0 | — | — | 37.3 |
| 1 | 32768 | 33.8 | — | — | 34.0 |
| 1 | 65536 | 29.3 | — | — | 29.4 |
| 1 | 130944 | 23.2 | — | — | 23.3 |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#inkling-2-mini-q4_k_m-cuda-bfloat16-ar) | [vllm cuda default / reported transport](BASELINES.md#baseline-inkling-2-mini-vllm-cuda-q4_k_m-ar) | [sglang cuda default / reported transport](BASELINES.md#baseline-inkling-2-mini-sglang-cuda-q4_k_m-ar) | [llama cuda default / reported transport](BASELINES.md#baseline-inkling-2-mini-llama-cuda-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 39.8 | — | — | 42.2 |
| 1 | 512 | 35.4 | — | — | 32.9 |
| 1 | 2048 | 29.3 | — | — | 19.3 |
| 1 | 8192 | 16.1 | — | — | 7.1 |
| 1 | 16384 | 9.8 | — | — | 3.7 |
| 1 | 32768 | 5.4 | — | — | 1.8 |
| 1 | 65536 | 2.8 | — | — | 0.8 |
| 1 | 130944 | 1.3 | — | — | 0.3 |
