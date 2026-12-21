# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="nanbeige-4.3-3b-q4_k_m-hip-fp8-ar"></a>
## nanbeige-4.3-3b / akas / q4_k_m / hip / fp8 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `fp8`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | client-stream-burst-v1 | 128.8 | 65.2 | 58.2 | — | 58.2 | 248.5 | 15.3 | 1 | unqualified | [20261221013310576020-1fa7a458](https://github.com/kreasof-ai/akas/blob/18dece2beda1e5741649262f5cd72696d2ddc508/benchmarks/runs/20261221013310576020-1fa7a458/run.json) |
| 1 | 512 | 128 | client-stream-burst-v1 | 413.1 | 62.8 | 39.2 | — | 39.2 | 1,239.5 | 15.9 | 1 | unqualified | [20261221013310576020-1fa7a458](https://github.com/kreasof-ai/akas/blob/18dece2beda1e5741649262f5cd72696d2ddc508/benchmarks/runs/20261221013310576020-1fa7a458/run.json) |

<a id="nanbeige-4.3-3b-q4_k_m-webgpu-fp8-ar"></a>
## nanbeige-4.3-3b / akas / q4_k_m / webgpu / fp8 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `fp8`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | client-stream-burst-v1 | 108.0 | 65.0 | 56.8 | — | 56.8 | 296.2 | 15.4 | 1 | unqualified | [20261210095455030111-76d6da91](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210095455030111-76d6da91/run.json) |
| 1 | 512 | 128 | client-stream-burst-v1 | 187.6 | 61.3 | 26.7 | — | 26.7 | 2,729.9 | 16.3 | 1 | unqualified | [20261210095455030111-76d6da91](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210095455030111-76d6da91/run.json) |
