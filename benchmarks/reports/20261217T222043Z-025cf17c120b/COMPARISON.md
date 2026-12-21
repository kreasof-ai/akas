# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## lfm2.5-2.6b / q4_0 / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | [akas webgpu float16 / native-token-step-v2 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-webgpu-float16-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-vllm-cuda-q4_0-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-sglang-cuda-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 596.8 | 445.5 | — | — |
| 1 | 512 | 1,384.7 | 941.2 | — | — |
| 1 | 2048 | 1,284.2 | 917.2 | — | — |
| 1 | 8192 | 989.9 | 799.2 | — | — |
| 1 | 16384 | 760.8 | 690.1 | — | — |
| 1 | 32768 | 669.6 | 539.1 | — | — |
| 1 | 65536 | 516.8 | 370.1 | — | — |
| 1 | 130944 | 354.6 | 228.2 | — | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | [akas webgpu float16 / native-token-step-v2 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-webgpu-float16-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-vllm-cuda-q4_0-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-sglang-cuda-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 175.5 | 168.0 | — | — |
| 1 | 512 | 173.7 | 167.1 | — | — |
| 1 | 2048 | 168.9 | 162.2 | — | — |
| 1 | 8192 | 157.2 | 150.9 | — | — |
| 1 | 16384 | 143.4 | 138.0 | — | — |
| 1 | 32768 | 121.7 | 119.9 | — | — |
| 1 | 65536 | 96.1 | 95.4 | — | — |
| 1 | 130944 | 68.5 | 67.9 | — | — |

### Complete-burst output tok/s

| B | Prefix | [akas hip float16 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | [akas webgpu float16 / reported transport](AKAS.md#lfm2.5-2.6b-q4_0-webgpu-float16-ar) | [vllm cuda default / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-vllm-cuda-q4_0-ar) | [sglang cuda default / reported transport](BASELINES.md#baseline-lfm2.5-2.6b-sglang-cuda-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | — | — | — | — |
| 1 | 512 | — | — | — | — |
| 1 | 2048 | — | — | — | — |
| 1 | 8192 | — | — | — | — |
| 1 | 16384 | — | — | — | — |
| 1 | 32768 | — | — | — | — |
| 1 | 65536 | — | — | — | — |
| 1 | 130944 | — | — | — | — |
