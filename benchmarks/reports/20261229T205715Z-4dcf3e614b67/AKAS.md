# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

decision-forward-v1 measures a single classification forward per request. Prefill tok/s is the median prompt token rate. There is no decode phase. Unqualified measurements retain †.

<a id="sensenova-decision-4b-fp8-cuda-bfloat16-decision"></a>
## sensenova-decision-4b / akas / fp8 / cuda / bfloat16 / decision

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 1 | decision-forward-v1 | 30,090.6 | 0.0 | 14.6 | — | 14.6 | 68.1 | — | 3 | unqualified | [20261229205715508093-a9bf086e](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229205715508093-a9bf086e/run.json) |
| 4 | 2048 | 1 | decision-forward-v1 | 29,722.7 | 0.0 | 14.4 | — | 14.4 | 275.6 | — | 3 | unqualified | [20261229205715508093-a9bf086e](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229205715508093-a9bf086e/run.json) |
| 16 | 2048 | 1 | decision-forward-v1 | 29,249.6 | 0.0 | 14.2 | — | 14.2 | 1,120.3 | — | 3 | unqualified | [20261229205715508093-a9bf086e](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229205715508093-a9bf086e/run.json) |
| 64 | 2048 | 1 | decision-forward-v1 | 28,730.9 | 0.0 | 14.0 | — | 14.0 | 4,562.1 | — | 3 | unqualified | [20261229205715508093-a9bf086e](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229205715508093-a9bf086e/run.json) |
