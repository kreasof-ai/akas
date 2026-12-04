# Qwen4-35B-A3B-FP8 day-0 comparison

Canonical workload: `concurrent-prefill-v1`, P2048/TG128, greedy, no prefix cache, one measured repetition per published baseline.
Protocol: `client-stream-burst-v1`; only the three canonical rate tables are compared.

| Batch | AKAS prefill | vLLM prefill | SGLang prefill | AKAS decode | vLLM decode | SGLang decode | AKAS complete | vLLM complete | SGLang complete |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6,652 | 27,441 | 24,230 | 89 | 152 | 150 | 74 | 141 | 137 |
| 4 | 8,496 | 32,079 | 29,372 | 250 | 367 | 477 | 171 | 333 | 382 |
| 16 | 8,619 | 34,644 | 29,826 | 367 | 908 | 928 | 313 | 782 | 805 |
| 64 | 8,616 | 34,461 | 30,874 | 453 | 1,281 | 1,231 | 425 | 1,177 | 1,176 |
| 256 | 8,390 | 32,834 | 31,003 | 491 | 1,707 | 1,393 | 465 | 1,519 | 1,380 |

Rates are tokens/s. AKAS run `20261204194810164728-2e8c29a3`; vLLM run `20261204160411286804-005c5762`; SGLang run `20261204160923461675-fb889f0e`.

## Day-0 caveats

- vLLM greedy IDs are not repeat-deterministic on this day-0 image: run `20261204154526394254-b4de9473` (3 repeats) changed IDs for B4/B16/B64/B256; B1 matched. The published timing baseline is the separate one-repetition run above.
- SGLang timings are one measured repetition; repeat determinism was not established on this day-0 image.
- The AKAS run is marked `model_throughput_qualified=false`; it is a day-0 performance data point, not a qualified replacement for the external runtimes.
- Cross-runtime greedy streams differ on these synthetic prompts. Treat the tables as performance evidence, not as a three-way numerical-equivalence claim.
