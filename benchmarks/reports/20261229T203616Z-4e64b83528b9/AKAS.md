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
| 1 | 1152 | 1 | decision-forward-v1 | 17,682.2 | 0.0 | 7.6 | — | 7.6 | 65.2 | — | 3 | unqualified | [20261229203616466711-6481aa97](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229203616466711-6481aa97/run.json) |
| 4 | 1152 | 1 | decision-forward-v1 | 16,972.5 | 0.0 | 7.1 | — | 7.1 | 271.5 | — | 3 | unqualified | [20261229203616466711-6481aa97](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229203616466711-6481aa97/run.json) |
| 16 | 1152 | 1 | decision-forward-v1 | 16,951.7 | 0.0 | 7.2 | — | 7.2 | 1,087.3 | — | 3 | unqualified | [20261229203616466711-6481aa97](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229203616466711-6481aa97/run.json) |
| 64 | 1152 | 1 | decision-forward-v1 | 16,838.1 | 0.0 | 7.2 | — | 7.2 | 4,378.6 | — | 3 | unqualified | [20261229203616466711-6481aa97](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229203616466711-6481aa97/run.json) |
