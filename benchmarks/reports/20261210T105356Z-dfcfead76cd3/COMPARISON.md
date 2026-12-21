# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## nanbeige-4.3-3b / q4_k_m / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas hip fp8 / client-stream-burst-v1 / native engine token stream](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | [akas webgpu fp8 / client-stream-burst-v1 / native engine token stream](AKAS.md#nanbeige-4.3-3b-q4_k_m-webgpu-fp8-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-vllm-cuda-q4_k_m-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-sglang-cuda-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 128.8 † | 94.5 † | — | — |
| 1 | 512 | 412.7 † | 270.9 † | — | — |
| 1 | 2048 | 364.0 † | 253.5 † | — | — |
| 1 | 8192 | 234.5 † | 179.6 † | — | — |
| 1 | 16384 | 158.2 † | 130.1 † | — | — |
| 1 | 32768 | 93.9 † | 84.3 † | — | — |
| 1 | 65408 | 51.9 † | 48.8 † | — | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas hip fp8 / client-stream-burst-v1 / native engine token stream](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | [akas webgpu fp8 / client-stream-burst-v1 / native engine token stream](AKAS.md#nanbeige-4.3-3b-q4_k_m-webgpu-fp8-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-vllm-cuda-q4_k_m-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-sglang-cuda-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 63.4 † | 62.2 † | — | — |
| 1 | 512 | 60.3 † | 55.8 † | — | — |
| 1 | 2048 | 53.9 † | 53.5 † | — | — |
| 1 | 8192 | 41.1 † | 39.0 † | — | — |
| 1 | 16384 | 28.3 † | 26.8 † | — | — |
| 1 | 32768 | 18.7 † | 18.0 † | — | — |
| 1 | 65408 | 11.5 † | 4.3 † | — | — |

### Complete-burst output tok/s

| B | Prefix | [akas hip fp8 / native engine token stream](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | [akas webgpu fp8 / native engine token stream](AKAS.md#nanbeige-4.3-3b-q4_k_m-webgpu-fp8-ar) | [vllm cuda default / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-vllm-cuda-q4_k_m-ar) | [sglang cuda default / reported transport](BASELINES.md#baseline-nanbeige-4.3-3b-sglang-cuda-q4_k_m-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 56.8 † | 53.7 † | — | — |
| 1 | 512 | 38.2 † | 30.7 † | — | — |
| 1 | 2048 | 16.0 † | 12.2 † | — | — |
| 1 | 8192 | 3.4 † | 2.6 † | — | — |
| 1 | 16384 | 1.2 † | 1.0 † | — | — |
| 1 | 32768 | 0.4 † | 0.3 † | — | — |
| 1 | 65408 | 0.1 † | 0.1 † | — | — |
