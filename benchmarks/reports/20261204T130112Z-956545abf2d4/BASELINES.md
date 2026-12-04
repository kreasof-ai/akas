# Baseline profiles

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

<a id="baseline-inkling-2-mini-vllm-cuda-q4_k_m-ar"></a>
## inkling-2-mini / vllm / q4_k_m / cuda / default / ar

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

<a id="baseline-inkling-2-mini-sglang-cuda-q4_k_m-ar"></a>
## inkling-2-mini / sglang / q4_k_m / cuda / default / ar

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

<a id="baseline-inkling-2-mini-llama-cuda-q4_k_m-ar"></a>
## inkling-2-mini / llama / q4_k_m / cuda / default / ar

Profile status: **passed**; qualification: **passed**; effective KV dtype: `float16`. Evidence: [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json).

Peak device GiB: 20.0; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | client-stream-burst-v1 | 335.8 | 43.3 | — | — | 42.2 | 95.3 | 23.1 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 512 | 128 | client-stream-burst-v1 | 580.1 | 42.3 | — | — | 32.9 | 882.6 | 23.6 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 2048 | 128 | client-stream-burst-v1 | 577.9 | 41.1 | — | — | 19.3 | 3,543.7 | 24.3 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 8192 | 128 | client-stream-burst-v1 | 557.5 | 39.5 | — | — | 7.1 | 14,694.7 | 25.3 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 16384 | 128 | client-stream-burst-v1 | 529.2 | 37.3 | — | — | 3.7 | 30,961.5 | 26.8 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 32768 | 128 | client-stream-burst-v1 | 487.9 | 34.0 | — | — | 1.8 | 67,156.6 | 29.4 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 65536 | 128 | client-stream-burst-v1 | 433.5 | 29.4 | — | — | 0.8 | 151,165.4 | 34.0 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
| 1 | 130944 | 128 | client-stream-burst-v1 | 352.3 | 23.3 | — | — | 0.3 | 371,649.2 | 43.0 | 2 | passed | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |
