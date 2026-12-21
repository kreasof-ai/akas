# Baseline profiles

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="baseline-lfm2.5-2.6b-vllm-cuda-q4_0-ar"></a>
## lfm2.5-2.6b / vllm / q4_0 / cuda / default / ar

Profile status: **not_measured**; qualification: **not_measured**; effective KV dtype: `unrecorded`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

No matching full-workload baseline before campaign start

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 512 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 2048 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 8192 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 16384 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 32768 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 65536 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 130944 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |

<a id="baseline-lfm2.5-2.6b-sglang-cuda-q4_0-ar"></a>
## lfm2.5-2.6b / sglang / q4_0 / cuda / default / ar

Profile status: **not_measured**; qualification: **not_measured**; effective KV dtype: `unrecorded`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

No matching full-workload baseline before campaign start

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 512 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 2048 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 8192 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 16384 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 32768 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 65536 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
| 1 | 130944 | 128 | — | — | — | — | — | — | — | — | 0 | not_measured | — |
