# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

All three runtimes were measured on one RTX PRO 6000 Blackwell with `client-stream-burst-v1`: C1/4/16/64/256, 2,048 prompt tokens and 128 output tokens per request, the same synthetic prompt IDs, greedy sampling, and no prefix cache. Prefill rate counts prompt tokens through the maximum TTFT, including queueing; decode counts the 127 remaining tokens per request. Complete-burst rate counts all output tokens. The prior AKAS [latency reference](https://github.com/kreasof-ai/akas/blob/64cbf1401903d77a6a836f758c6e6c64672abf7c/benchmarks/runs/20261204202810091371-fd6f2602/run.json) is included in Candidate attempts. All displayed rates are medians of the retained repetitions.

<a id="qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar"></a>
## qwen4-35b-a3b-fp8 / akas / fp8 / cuda / bfloat16 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 128 | client-stream-burst-v1 | 19,714.0 | 131.1 | 119.2 | — | 119.2 | 103.9 | 7.6 | 2 | unqualified | [20261204222752396350-fb10c86a](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222752396350-fb10c86a/run.json) |
| 4 | 2048 | 128 | client-stream-burst-v1 | 22,239.2 | 376.7 | 297.9 | — | 297.9 | 368.4 | 10.6 | 2 | unqualified | [20261204222752396350-fb10c86a](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222752396350-fb10c86a/run.json) |
| 16 | 2048 | 128 | client-stream-burst-v1 | 22,152.3 | 685.6 | 607.3 | — | 607.3 | 1,479.2 | 23.3 | 2 | unqualified | [20261204222752396350-fb10c86a](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222752396350-fb10c86a/run.json) |
| 64 | 2048 | 128 | client-stream-burst-v1 | 21,706.5 | 952.6 | 888.1 | — | 888.1 | 6,038.4 | 67.2 | 2 | unqualified | [20261204222752396350-fb10c86a](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222752396350-fb10c86a/run.json) |
| 256 | 2048 | 128 | client-stream-burst-v1 | 20,443.5 | 1,113.2 | 1,012.8 | — | 1,012.8 | 25,645.8 | 230.0 | 2 | unqualified | [20261204222752396350-fb10c86a](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222752396350-fb10c86a/run.json) |
