# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

## elephant-1 / bf16 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | [onejev cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-bf16-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 2048 | 11,208.6 | 7,492.7 |
| 4 | 2048 | 10,779.1 | 7,498.2 |
| 16 | 2048 | 10,677.2 | 7,488.9 |
| 64 | 2048 | 10,383.4 | 7,456.3 |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | [onejev cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-bf16-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 2048 | 0.0 | 0.0 |
| 4 | 2048 | 0.0 | 0.0 |
| 16 | 2048 | 0.0 | 0.0 |
| 64 | 2048 | 0.0 | 0.0 |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | [onejev cuda default / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-bf16-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 2048 | — | 3.7 |
| 4 | 2048 | — | 3.7 |
| 16 | 2048 | — | 3.7 |
| 64 | 2048 | — | 3.6 |

## elephant-1 / fp8 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | [onejev cuda default / unmeasured / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-fp8-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 2048 | 14,283.3 | — |
| 4 | 2048 | 13,510.0 | — |
| 16 | 2048 | 13,500.5 | — |
| 64 | 2048 | 13,461.1 | — |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | [onejev cuda default / unmeasured / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-fp8-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 2048 | 0.0 | — |
| 4 | 2048 | 0.0 | — |
| 16 | 2048 | 0.0 | — |
| 64 | 2048 | 0.0 | — |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | [onejev cuda default / reported transport](BASELINES.md#baseline-elephant-1-onejev-cuda-fp8-decision) |
| ---: | ---: | ---: | ---: |
| 1 | 2048 | — | — |
| 4 | 2048 | — | — |
| 16 | 2048 | — | — |
| 64 | 2048 | — | — |
