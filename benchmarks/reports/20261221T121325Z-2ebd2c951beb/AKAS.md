# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

<a id="nanbeige-4.3-3b-q4_k_m-hip-fp8-ar"></a>
## nanbeige-4.3-3b / akas / q4_k_m / hip / fp8 / ar

Profile status: **complete**; qualification: **passed**; effective KV dtype: `fp8`. Evidence: [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json).

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

previous supervisor exited

Selected recipe: `{"chunk": 32, "deferred": false, "graphs": true, "head": null, "id": "855476cf5a55b574", "model_options": {"decode_splits": 64, "fuse_qkv": true, "kv_dtype": "fp8", "prefill_chunk": 512}, "policy": {}, "prefill_requests": 1, "provider": "hip", "target": "gfx1031", "trials": 1, "window": null}`.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 139.0 | 62.6 | 56.6 | — | 56.6 | 230.2 | 15.8 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 148.1 | 59.4 | 22.9 | — | 22.9 | 3,456.5 | 16.7 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 140.3 | 54.4 | 7.6 | — | 7.6 | 14,599.1 | 18.2 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 114.2 | 41.0 | 1.7 | — | 1.7 | 71,740.3 | 24.2 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 91.4 | 28.3 | 0.7 | — | 0.7 | 179,339.3 | 35.2 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 65.2 | 18.7 | 0.3 | — | 0.3 | 502,394.2 | 53.3 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| 1 | 65408 | 128 | native-token-step-v2 | 41.5 | 11.5 | 0.1 | — | 0.1 | 1,575,792.1 | 86.6 | 2 | passed | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
