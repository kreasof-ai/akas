# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

<a id="lfm2.5-2.6b-q4_0-hip-float16-ar"></a>
## lfm2.5-2.6b / akas / q4_0 / hip / float16 / ar

Profile status: **complete**; qualification: **passed**; effective KV dtype: `float16`. Evidence: [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json).

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Selected recipe: `{"chunk": 32, "deferred": false, "graphs": true, "head": null, "id": "e5f3bdfe8f912abb", "model_options": {"kv_dtype": "float16", "optimized": true}, "policy": {}, "prefill_requests": 1, "provider": "hip", "target": "gfx1031", "trials": 1, "window": null}`.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 595.3 | 160.8 | 151.7 | 151.7 | 150.2 | 54.6 | 6.3 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 589.0 | 158.7 | 76.7 | 76.7 | 76.7 | 869.2 | 6.3 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 557.4 | 156.1 | 28.5 | 28.5 | 28.5 | 3,673.9 | 6.4 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 463.3 | 145.4 | 6.9 | 6.9 | 6.9 | 17,680.1 | 6.9 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 379.0 | 133.2 | 2.9 | 2.9 | 2.9 | 43,235.1 | 7.5 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 277.4 | 114.2 | 1.1 | 1.1 | 1.1 | 118,121.9 | 8.8 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 178.4 | 90.5 | 0.3 | 0.3 | 0.3 | 367,491.7 | 11.0 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 106.4 | 65.9 | 0.1 | 0.1 | 0.1 | 1,230,408.1 | 15.2 | 2 | passed | [20261221072456476590-632ae5a7](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221072456476590-632ae5a7/run.json) |
