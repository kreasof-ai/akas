# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## lfm3-1.7b / q4_0 / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm3-1.7b-q4_0-hip-float16-ar) | [akas webgpu float16 / native-token-step-v2 / reported transport](AKAS.md#lfm3-1.7b-q4_0-webgpu-float16-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-vllm-cuda-q4_0-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-sglang-cuda-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 1,033.2 | 911.4 | — | — |
| 1 | 512 | 2,117.3 | 1,403.1 | — | — |
| 1 | 2048 | 1,985.5 | 1,327.9 | — | — |
| 1 | 8192 | 1,556.3 | 1,023.5 | — | — |
| 1 | 16384 | 1,208.9 | 800.1 | — | — |
| 1 | 32768 | 766.0 | 414.9 | — | — |
| 1 | 65536 | 416.2 | 204.5 | — | — |
| 1 | 130944 | 168.3 | 71.0 | — | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas hip float16 / native-token-step-v2 / reported transport](AKAS.md#lfm3-1.7b-q4_0-hip-float16-ar) | [akas webgpu float16 / native-token-step-v2 / reported transport](AKAS.md#lfm3-1.7b-q4_0-webgpu-float16-ar) | [vllm cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-vllm-cuda-q4_0-ar) | [sglang cuda default / unmeasured / reported transport](BASELINES.md#baseline-lfm3-1.7b-sglang-cuda-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 234.3 | 232.2 | — | — |
| 1 | 512 | 231.1 | 224.9 | — | — |
| 1 | 2048 | 227.7 | 221.2 | — | — |
| 1 | 8192 | 211.5 | 203.7 | — | — |
| 1 | 16384 | 194.5 | 185.4 | — | — |
| 1 | 32768 | 161.8 | 156.1 | — | — |
| 1 | 65536 | 128.0 | 119.1 | — | — |
| 1 | 130944 | 89.3 | 81.4 | — | — |

### Complete-burst output tok/s

| B | Prefix | [akas hip float16 / reported transport](AKAS.md#lfm3-1.7b-q4_0-hip-float16-ar) | [akas webgpu float16 / reported transport](AKAS.md#lfm3-1.7b-q4_0-webgpu-float16-ar) | [vllm cuda default / reported transport](BASELINES.md#baseline-lfm3-1.7b-vllm-cuda-q4_0-ar) | [sglang cuda default / reported transport](BASELINES.md#baseline-lfm3-1.7b-sglang-cuda-q4_0-ar) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | — | — | — | — |
| 1 | 512 | — | — | — | — |
| 1 | 2048 | — | — | — | — |
| 1 | 8192 | — | — | — | — |
| 1 | 16384 | — | — | — | — |
| 1 | 32768 | — | — | — | — |
| 1 | 65536 | — | — | — | — |
| 1 | 130944 | — | — | — | — |
