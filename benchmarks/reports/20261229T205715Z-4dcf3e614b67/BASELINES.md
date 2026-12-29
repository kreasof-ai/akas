# Baseline profiles

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

decision-forward-v1 measures a single classification forward per request. Prefill tok/s is the median prompt token rate. There is no decode phase. Unqualified measurements retain †.

<a id="baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision"></a>
## sensenova-decision-4b / sensenova / bf16 / cuda / default / decision

Profile status: **passed**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: [20261229160112903604-d302d8a6](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160112903604-d302d8a6/run.json).

Peak device GiB: 10.2; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Frozen timing-only baseline; correctness qualification is incomplete

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 1 | decision-forward-v1 | 17,825.3 | 0.0 | — | — | 8.7 | 114.9 | — | 3 | unqualified | [20261229160112903604-d302d8a6](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160112903604-d302d8a6/run.json) |
| 4 | 2048 | 1 | decision-forward-v1 | 17,840.6 | 0.0 | — | — | 8.7 | 459.2 | — | 3 | unqualified | [20261229160112903604-d302d8a6](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160112903604-d302d8a6/run.json) |
| 16 | 2048 | 1 | decision-forward-v1 | 17,766.8 | 0.0 | — | — | 8.7 | 1,844.3 | — | 3 | unqualified | [20261229160112903604-d302d8a6](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160112903604-d302d8a6/run.json) |
| 64 | 2048 | 1 | decision-forward-v1 | 17,678.1 | 0.0 | — | — | 8.6 | 7,414.4 | — | 3 | unqualified | [20261229160112903604-d302d8a6](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160112903604-d302d8a6/run.json) |
