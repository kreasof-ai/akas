# Baseline profiles

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar"></a>
## qwen4-35b-a3b-fp8 / vllm / fp8 / cuda / default / ar

Profile status: **passed**; qualification: **unqualified**; effective KV dtype: `nvfp4`. Evidence: [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json).

Peak device GiB: 81.6; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Frozen timing-only baseline; correctness qualification is incomplete

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 128 | client-stream-burst-v1 | 27,441.4 | 152.5 | — | — | 141.0 | 74.6 | 6.6 | 1 | unqualified | [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json) |
| 4 | 2048 | 128 | client-stream-burst-v1 | 32,079.4 | 367.4 | — | — | 332.7 | 255.4 | 10.9 | 1 | unqualified | [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json) |
| 16 | 2048 | 128 | client-stream-burst-v1 | 34,643.8 | 908.0 | — | — | 782.0 | 945.9 | 17.6 | 1 | unqualified | [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json) |
| 64 | 2048 | 128 | client-stream-burst-v1 | 34,461.4 | 1,281.2 | — | — | 1,176.8 | 3,803.4 | 50.0 | 1 | unqualified | [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json) |
| 256 | 2048 | 128 | client-stream-burst-v1 | 32,834.4 | 1,706.6 | — | — | 1,519.0 | 15,967.7 | 150.0 | 1 | unqualified | [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json) |

<a id="baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar"></a>
## qwen4-35b-a3b-fp8 / sglang / fp8 / cuda / default / ar

Profile status: **passed**; qualification: **unqualified**; effective KV dtype: `bfloat16`. Evidence: [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json).

Peak device GiB: 88.5; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Frozen timing-only baseline; correctness qualification is incomplete

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2048 | 128 | client-stream-burst-v1 | 24,230.0 | 149.6 | — | — | 137.1 | 84.5 | 6.7 | 1 | unqualified | [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json) |
| 4 | 2048 | 128 | client-stream-burst-v1 | 29,372.2 | 476.9 | — | — | 381.8 | 278.9 | 8.4 | 1 | unqualified | [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json) |
| 16 | 2048 | 128 | client-stream-burst-v1 | 29,826.3 | 928.4 | — | — | 805.1 | 1,098.6 | 17.2 | 1 | unqualified | [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json) |
| 64 | 2048 | 128 | client-stream-burst-v1 | 30,874.0 | 1,231.1 | — | — | 1,176.4 | 4,245.4 | 52.0 | 1 | unqualified | [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json) |
| 256 | 2048 | 128 | client-stream-burst-v1 | 31,003.4 | 1,392.8 | — | — | 1,380.1 | 16,910.7 | 183.8 | 1 | unqualified | [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json) |
