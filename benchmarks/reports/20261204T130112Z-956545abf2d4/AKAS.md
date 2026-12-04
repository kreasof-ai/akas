# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

<a id="inkling-2-mini-q4_k_m-cuda-bfloat16-ar"></a>
## inkling-2-mini / akas / q4_k_m / cuda / bfloat16 / ar

Profile status: **complete**; qualification: **passed**; effective KV dtype: `bfloat16`. Evidence: [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json).

Peak device GiB: —; peak host process RSS GiB: 2.6. Loading and in-process compilation are included in host RSS.

Selected recipe: `{"chunk": 4096, "deferred": false, "graphs": true, "head": null, "id": "3aabf4b434ab4fcb", "model_options": {"expanded_prefill_q8": true, "kv_dtype": "bfloat16", "q8_weight_layout": "planar", "weight_layout": "tile-major"}, "policy": {}, "prefill_requests": 1, "provider": "cuda", "target": "sm_89", "trials": 1, "window": null}`.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 350.5 | 42.4 | 41.5 | 39.1 | 39.8 | 92.9 | 24.6 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 1,170.9 | 41.7 | 36.7 | 34.6 | 35.4 | 437.6 | 25.0 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 1,910.6 | 40.3 | 30.3 | 28.5 | 29.3 | 1,079.7 | 25.8 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 1,817.3 | 38.8 | 16.5 | 15.9 | 16.1 | 4,556.0 | 26.9 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 1,758.1 | 37.0 | 10.0 | 9.8 | 9.8 | 9,508.1 | 28.4 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 1,669.0 | 33.8 | 5.5 | 5.4 | 5.4 | 19,797.6 | 30.5 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 1,555.3 | 29.3 | 2.8 | 2.7 | 2.8 | 41,857.3 | 34.7 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 1,367.0 | 23.2 | 1.3 | 1.3 | 1.3 | 96,649.0 | 44.3 | 3 | passed | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
