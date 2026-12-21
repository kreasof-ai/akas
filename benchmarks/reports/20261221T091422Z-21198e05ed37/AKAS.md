# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

<a id="lfm3-1.7b-q4_0-hip-float16-ar"></a>
## lfm3-1.7b / akas / q4_0 / hip / float16 / ar

Profile status: **complete**; qualification: **passed**; effective KV dtype: `float16`. Evidence: [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json).

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

invalid LFM3 request geometry or phase

Selected recipe: `{"chunk": 512, "deferred": false, "graphs": true, "head": null, "id": "53ecebedbfdb5fd1", "model_options": {"kv_dtype": "float16", "prefill_chunk": 512}, "policy": {}, "prefill_requests": 1, "provider": "hip", "target": "gfx1031", "trials": 1, "window": null}`.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 1,013.0 | 205.2 | 196.8 | 196.8 | 193.8 | 32.4 | 4.9 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 2,114.4 | 202.5 | 147.2 | 147.2 | 147.2 | 242.2 | 4.9 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 1,979.9 | 199.5 | 76.6 | 76.6 | 76.6 | 1,034.4 | 5.0 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 1,550.1 | 186.7 | 21.5 | 21.5 | 21.5 | 5,284.7 | 5.4 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 1,205.2 | 171.4 | 8.9 | 8.9 | 8.9 | 13,593.9 | 5.8 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 755.3 | 146.3 | 2.9 | 2.9 | 2.9 | 43,381.6 | 6.8 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 418.7 | 117.2 | 0.8 | 0.8 | 0.8 | 156,529.8 | 8.5 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 165.0 | 84.4 | 0.2 | 0.2 | 0.2 | 793,809.0 | 11.9 | 2 | passed | [20261221091429720085-0f41baff](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221091429720085-0f41baff/run.json) |
