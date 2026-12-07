# Baseline profiles

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="baseline-elephant-1-onejev-cuda-bf16-decision"></a>
## elephant-1 / onejev / bf16 / cuda / default / decision

Profile status: **passed**; qualification: **passed**; effective KV dtype: `bfloat16`. Evidence: [20261206151543520347-a5f34483](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261206151543520347-a5f34483/run.json).

Peak device GiB: 22.9; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 1 | decision-forward-v1 | 7,492.7 | 0.0 | — | — | 3.7 | 273.3 | — | 3 | passed | [20261206151543520347-a5f34483](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261206151543520347-a5f34483/run.json) |
| 4 | 2048 | 1 | decision-forward-v1 | 7,498.2 | 0.0 | — | — | 3.7 | 1,092.5 | — | 3 | passed | [20261206151543520347-a5f34483](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261206151543520347-a5f34483/run.json) |
| 16 | 2048 | 1 | decision-forward-v1 | 7,488.9 | 0.0 | — | — | 3.7 | 4,375.6 | — | 3 | passed | [20261206151543520347-a5f34483](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261206151543520347-a5f34483/run.json) |
| 64 | 2048 | 1 | decision-forward-v1 | 7,456.3 | 0.0 | — | — | 3.6 | 17,578.6 | — | 3 | passed | [20261206151543520347-a5f34483](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261206151543520347-a5f34483/run.json) |

<a id="baseline-elephant-1-onejev-cuda-fp8-decision"></a>
## elephant-1 / onejev / fp8 / cuda / default / decision

Profile status: **not_measured**; qualification: **not_measured**; effective KV dtype: `unrecorded`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

No matching full-workload baseline before campaign start

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 1 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 4 | 2048 | 1 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 16 | 2048 | 1 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 64 | 2048 | 1 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
