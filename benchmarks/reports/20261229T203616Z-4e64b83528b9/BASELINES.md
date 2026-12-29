# Baseline profiles

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

decision-forward-v1 measures a single classification forward per request. Prefill tok/s is the median prompt token rate. There is no decode phase. Unqualified measurements retain †.

<a id="baseline-sensenova-decision-4b-sensenova-cuda-bf16-decision"></a>
## sensenova-decision-4b / sensenova / bf16 / cuda / default / decision

Profile status: **passed**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: [20261229160250718863-46c1aa3d](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160250718863-46c1aa3d/run.json).

Peak device GiB: 9.6; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Frozen timing-only baseline; correctness qualification is incomplete

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 1152 | 1 | decision-forward-v1 | 8,804.1 | 0.0 | — | — | 7.6 | 130.8 | — | 3 | unqualified | [20261229160250718863-46c1aa3d](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160250718863-46c1aa3d/run.json) |
| 4 | 1152 | 1 | decision-forward-v1 | 8,870.7 | 0.0 | — | — | 7.7 | 519.5 | — | 3 | unqualified | [20261229160250718863-46c1aa3d](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160250718863-46c1aa3d/run.json) |
| 16 | 1152 | 1 | decision-forward-v1 | 8,919.7 | 0.0 | — | — | 7.7 | 2,066.4 | — | 3 | unqualified | [20261229160250718863-46c1aa3d](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160250718863-46c1aa3d/run.json) |
| 64 | 1152 | 1 | decision-forward-v1 | 8,874.7 | 0.0 | — | — | 7.7 | 8,307.7 | — | 3 | unqualified | [20261229160250718863-46c1aa3d](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160250718863-46c1aa3d/run.json) |
