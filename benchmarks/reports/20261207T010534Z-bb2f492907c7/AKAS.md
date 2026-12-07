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
| 1 | 2048 | 1 | decision-forward-v1 | 11,208.6 | 0.0 | 5.5 | — | — | — | — | 3 | passed | [20261207010534029355-716053fa](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207010534029355-716053fa/run.json) |
| 4 | 2048 | 1 | decision-forward-v1 | 10,779.1 | 0.0 | 5.3 | — | — | — | — | 3 | passed | [20261207010723838565-615c5861](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207010723838565-615c5861/run.json) |
| 16 | 2048 | 1 | decision-forward-v1 | 10,677.2 | 0.0 | 5.2 | — | — | — | — | 3 | passed | [20261207010748903117-f56d516d](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207010748903117-f56d516d/run.json) |
| 64 | 2048 | 1 | decision-forward-v1 | 10,383.4 | 0.0 | 5.1 | — | — | — | — | 3 | passed | [20261207010822110391-516f91cc](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207010822110391-516f91cc/run.json) |

<a id="elephant-1-fp8-cuda-bfloat16-decision"></a>
## elephant-1 / akas / fp8 / cuda / bfloat16 / decision

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 1 | decision-forward-v1 | 14,283.3 | 0.0 | 7.0 | — | — | — | — | 3 | passed | [20261207010934142031-713dd26e](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207010934142031-713dd26e/run.json) |
| 4 | 2048 | 1 | decision-forward-v1 | 13,510.0 | 0.0 | 6.6 | — | — | — | — | 3 | passed | [20261207011008449755-c77937fa](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011008449755-c77937fa/run.json) |
| 16 | 2048 | 1 | decision-forward-v1 | 13,500.5 | 0.0 | 6.6 | — | — | — | — | 3 | passed | [20261207011019395832-2d6bcb93](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011019395832-2d6bcb93/run.json) |
| 64 | 2048 | 1 | decision-forward-v1 | 13,461.1 | 0.0 | 6.6 | — | — | — | — | 3 | passed | [20261207011037358965-452bb28e](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261207011037358965-452bb28e/run.json) |
