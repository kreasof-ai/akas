# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar"></a>
## qwen4-35b-a3b-fp8 / akas / fp8 / cuda / bfloat16 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 128 | client-stream-burst-v1 | 21,932.4 | 139.4 | 127.3 | — | 127.3 | 93.4 | 7.2 | 2 | unqualified | [20261205011055502122-02c99e6b](https://github.com/kreasof-ai/akas/blob/3514bdb3d3c2df348252aaafede03d0976023f84/benchmarks/runs/20261205011055502122-02c99e6b/run.json) |
| 4 | 2048 | 128 | client-stream-burst-v1 | 25,077.3 | 432.9 | 340.8 | — | 340.8 | 326.7 | 9.2 | 2 | unqualified | [20261205011055502122-02c99e6b](https://github.com/kreasof-ai/akas/blob/3514bdb3d3c2df348252aaafede03d0976023f84/benchmarks/runs/20261205011055502122-02c99e6b/run.json) |
| 16 | 2048 | 128 | client-stream-burst-v1 | 24,533.2 | 745.6 | 662.2 | — | 662.2 | 1,335.7 | 21.5 | 2 | unqualified | [20261205011055502122-02c99e6b](https://github.com/kreasof-ai/akas/blob/3514bdb3d3c2df348252aaafede03d0976023f84/benchmarks/runs/20261205011055502122-02c99e6b/run.json) |
| 64 | 2048 | 128 | client-stream-burst-v1 | 24,006.8 | 1,070.4 | 997.8 | — | 997.8 | 5,459.8 | 59.8 | 2 | unqualified | [20261205011055502122-02c99e6b](https://github.com/kreasof-ai/akas/blob/3514bdb3d3c2df348252aaafede03d0976023f84/benchmarks/runs/20261205011055502122-02c99e6b/run.json) |
| 256 | 2048 | 128 | client-stream-burst-v1 | 22,755.7 | 1,265.4 | 1,157.4 | — | 1,157.4 | 23,040.1 | 202.3 | 2 | unqualified | [20261205011055502122-02c99e6b](https://github.com/kreasof-ai/akas/blob/3514bdb3d3c2df348252aaafede03d0976023f84/benchmarks/runs/20261205011055502122-02c99e6b/run.json) |
