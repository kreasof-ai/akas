# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="elephant-1-bf16-cuda-bfloat16-decision"></a>
## elephant-1 / akas / bf16 / cuda / bfloat16 / decision

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 1152 | 1 | decision-forward-v1 | 6,852.4 | 0.0 | 4.2 | — | — | — | — | 3 | passed | [20261207011128698273-83b88bd9](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011128698273-83b88bd9/run.json) |
| 4 | 1152 | 1 | decision-forward-v1 | 6,918.0 | 0.0 | 4.2 | — | — | — | — | 3 | passed | [20261207011203056122-c15c2293](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011203056122-c15c2293/run.json) |
| 16 | 1152 | 1 | decision-forward-v1 | 6,913.0 | 0.0 | 4.2 | — | — | — | — | 3 | passed | [20261207011230302207-fc051d35](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011230302207-fc051d35/run.json) |
| 64 | 1152 | 1 | decision-forward-v1 | 6,889.4 | 0.0 | 4.2 | — | — | — | — | 3 | passed | [20261207011308757770-7bea88ae](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011308757770-7bea88ae/run.json) |

<a id="elephant-1-fp8-cuda-bfloat16-decision"></a>
## elephant-1 / akas / fp8 / cuda / bfloat16 / decision

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 1152 | 1 | decision-forward-v1 | 8,492.0 | 0.0 | 4.8 | — | — | — | — | 3 | passed | [20261207011433351234-35ea008c](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011433351234-35ea008c/run.json) |
| 4 | 1152 | 1 | decision-forward-v1 | 7,981.4 | 0.0 | 4.6 | — | — | — | — | 3 | passed | [20261207011444251378-ca39dbb3](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011444251378-ca39dbb3/run.json) |
| 16 | 1152 | 1 | decision-forward-v1 | 7,978.8 | 0.0 | 4.6 | — | — | — | — | 3 | passed | [20261207011456182916-c30046b7](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011456182916-c30046b7/run.json) |
| 64 | 1152 | 1 | decision-forward-v1 | 8,019.6 | 0.0 | 4.6 | — | — | — | — | 3 | passed | [20261207011518305979-1d6c2dc7](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011518305979-1d6c2dc7/run.json) |
