# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="lfm3-1.7b-q4_0-hip-float16-ar"></a>
## lfm3-1.7b / akas / q4_0 / hip / float16 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `float16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 1,033.2 | 234.3 | 223.4 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 2,117.3 | 231.1 | 161.7 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 1,985.5 | 227.7 | 80.5 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 1,556.3 | 211.5 | 21.8 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 1,208.9 | 194.5 | 9.0 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 766.0 | 161.8 | 2.9 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 416.2 | 128.0 | 0.8 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 168.3 | 89.3 | 0.2 | — | — | — | — | 1 | passed | [20261219192336612749-985c9195](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219192336612749-985c9195/run.json) |

<a id="lfm3-1.7b-q4_0-webgpu-float16-ar"></a>
## lfm3-1.7b / akas / q4_0 / webgpu / float16 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `float16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 911.4 | 232.2 | 219.9 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 1,403.1 | 224.9 | 137.7 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 1,327.9 | 221.2 | 60.5 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 1,023.5 | 203.7 | 14.8 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 800.1 | 185.4 | 6.0 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 414.9 | 156.1 | 1.6 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 204.5 | 119.1 | 0.4 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 71.0 | 81.4 | 0.1 | — | — | — | — | 1 | passed | [20261218072514586392-73bfc8d9](https://github.com/kreasof-ai/akas/blob/4cebd675f3e920b950c9470178b58aae7a50947a/benchmarks/runs/20261218072514586392-73bfc8d9/run.json) |
