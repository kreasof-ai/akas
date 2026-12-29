# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

decision-forward-v1 measures a single classification forward per request. Prefill tok/s is the median prompt token rate. There is no decode phase. Unqualified measurements retain †.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

Qualification notes:

- AKAS times the executor on synthetic token IDs in groups of up to four. The BF16 Predictor processes rendered requests one at a time and includes request preparation.
- The rates describe different timing boundaries. Independent classification agreement has not been established.

## sensenova-decision-4b / fp8 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) |
| ---: | ---: | ---: |
| 1 | 2048 | 30,090.6 † |
| 4 | 2048 | 29,722.7 † |
| 16 | 2048 | 29,249.6 † |
| 64 | 2048 | 28,730.9 † |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / decision-forward-v1 / reported transport](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) |
| ---: | ---: | ---: |
| 1 | 2048 | 0.0 † |
| 4 | 2048 | 0.0 † |
| 16 | 2048 | 0.0 † |
| 64 | 2048 | 0.0 † |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / reported transport](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) |
| ---: | ---: | ---: |
| 1 | 2048 | 14.6 † |
| 4 | 2048 | 14.4 † |
| 16 | 2048 | 14.2 † |
| 64 | 2048 | 14.0 † |

## sensenova-decision-4b / bf16 / decision

### Prefill tok/s — reported phase timing

| B | Prefix | [sensenova cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision) |
| ---: | ---: | ---: |
| 1 | 2048 | 17,825.3 † |
| 4 | 2048 | 17,840.6 † |
| 16 | 2048 | 17,766.8 † |
| 64 | 2048 | 17,678.1 † |

### Decode tok/s — reported phase timing

| B | Prefix | [sensenova cuda default / decision-forward-v1 / reported transport](BASELINES.md#baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision) |
| ---: | ---: | ---: |
| 1 | 2048 | 0.0 † |
| 4 | 2048 | 0.0 † |
| 16 | 2048 | 0.0 † |
| 64 | 2048 | 0.0 † |

### Complete-burst output tok/s

| B | Prefix | [sensenova cuda default / reported transport](BASELINES.md#baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision) |
| ---: | ---: | ---: |
| 1 | 2048 | 8.7 † |
| 4 | 2048 | 8.7 † |
| 16 | 2048 | 8.7 † |
| 64 | 2048 | 8.6 † |
