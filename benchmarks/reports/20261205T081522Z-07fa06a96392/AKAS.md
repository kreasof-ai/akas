# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar"></a>
## qwen4-35b-a3b-fp8 / akas / fp8 / cuda / bfloat16 / ar

Profile status: **passed**; qualification: **passed**; effective KV dtype: `bfloat16`. Evidence: [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json).

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Selected recipe: `{"id": "retained-20261205084326322695-8bc14dae", "trials": 0}`.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 128 | client-stream-burst-v1 | 21,643.2 | 136.4 | 124.7 | — | 124.7 | 94.6 | 7.3 | 2 | passed | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |
| 4 | 2048 | 128 | client-stream-burst-v1 | 24,830.5 | 429.7 | 338.2 | — | 338.2 | 329.9 | 9.3 | 2 | passed | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |
| 16 | 2048 | 128 | client-stream-burst-v1 | 24,985.9 | 1,170.8 | 671.3 | — | 671.3 | 1,311.5 | 13.7 | 2 | passed | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |
| 64 | 2048 | 128 | client-stream-burst-v1 | 25,009.0 | 3,072.3 | 1,038.2 | — | 1,038.2 | 5,241.0 | 20.8 | 2 | passed | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |
| 256 | 2048 | 128 | client-stream-burst-v1 | 24,968.1 | 6,003.3 | 1,239.8 | — | 1,239.8 | 20,998.3 | 42.6 | 2 | passed | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |
