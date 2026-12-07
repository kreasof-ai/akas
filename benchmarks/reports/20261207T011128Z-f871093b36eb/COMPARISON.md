# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## elephant-1 / bf16 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | [onejev cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-bf16-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 1152 | 6,852.4 | 6,462.5 |
| 4 | 1152 | 6,918.0 | 6,480.8 |
| 16 | 1152 | 6,913.0 | 6,450.6 |
| 64 | 1152 | 6,889.4 | 6,444.0 |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | [onejev cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-bf16-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 1152 | 0.0 | 0.0 |
| 4 | 1152 | 0.0 | 0.0 |
| 16 | 1152 | 0.0 | 0.0 |
| 64 | 1152 | 0.0 | 0.0 |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | [onejev cuda default / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-bf16-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 1152 | — | 5.6 |
| 4 | 1152 | — | 5.6 |
| 16 | 1152 | — | 5.6 |
| 64 | 1152 | — | 5.6 |

## elephant-1 / fp8 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | [onejev cuda default / unmeasured / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-fp8-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 1152 | 8,492.0 | — |
| 4 | 1152 | 7,981.4 | — |
| 16 | 1152 | 7,978.8 | — |
| 64 | 1152 | 8,019.6 | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | [onejev cuda default / unmeasured / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-fp8-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 1152 | 0.0 | — |
| 4 | 1152 | 0.0 | — |
| 16 | 1152 | 0.0 | — |
| 64 | 1152 | 0.0 | — |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | [onejev cuda default / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-fp8-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 1152 | — | — |
| 4 | 1152 | — | — |
| 16 | 1152 | — | — |
| 64 | 1152 | — | — |
