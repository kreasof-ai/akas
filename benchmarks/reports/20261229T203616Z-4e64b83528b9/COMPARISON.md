# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

decision-forward-v1 measures a single classification forward per request. Prefill tok/s is the median prompt token rate. There is no decode phase. Unqualified measurements retain †.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

Qualification notes:

- AKAS times the executor on synthetic tokens and pre-uploaded patches in groups of up to four. The BF16 Predictor includes request and image preparation, processes requests serially and uses a shorter system instruction to fit 128 text tokens.
- The rates describe different timing boundaries. Independent classification agreement has not been established.

## sensenova-decision-4b / fp8 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) |
| ---: | ---: | ---: |
| 1 | 1152 | 17,682.2 † |
| 4 | 1152 | 16,972.5 † |
| 16 | 1152 | 16,951.7 † |
| 64 | 1152 | 16,838.1 † |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) |
| ---: | ---: | ---: |
| 1 | 1152 | 0.0 † |
| 4 | 1152 | 0.0 † |
| 16 | 1152 | 0.0 † |
| 64 | 1152 | 0.0 † |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) |
| ---: | ---: | ---: |
| 1 | 1152 | 7.6 † |
| 4 | 1152 | 7.1 † |
| 16 | 1152 | 7.2 † |
| 64 | 1152 | 7.2 † |

## sensenova-decision-4b / bf16 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [sensenova cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision) |
| ---: | ---: | ---: |
| 1 | 1152 | 8,804.1 † |
| 4 | 1152 | 8,870.7 † |
| 16 | 1152 | 8,919.7 † |
| 64 | 1152 | 8,874.7 † |

### Decode tok/s — reported phase timing

| B | Prefix | [sensenova cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision) |
| ---: | ---: | ---: |
| 1 | 1152 | 0.0 † |
| 4 | 1152 | 0.0 † |
| 16 | 1152 | 0.0 † |
| 64 | 1152 | 0.0 † |

### Complete-burst output tok/s

| B | Prefix | [sensenova cuda default / reported transport](BASELINES.md#baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision) |
| ---: | ---: | ---: |
| 1 | 1152 | 7.6 † |
| 4 | 1152 | 7.7 † |
| 16 | 1152 | 7.7 † |
| 64 | 1152 | 7.7 † |
