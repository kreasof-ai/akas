# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="lfm2.5-2.6b-q4_0-hip-float16-ar"></a>
## lfm2.5-2.6b / akas / q4_0 / hip / float16 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `float16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 596.8 | 175.5 | 164.6 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 1,384.7 | 173.7 | 116.3 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 1,284.2 | 168.9 | 54.5 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 989.9 | 157.2 | 14.1 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 760.8 | 143.4 | 5.7 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 669.6 | 121.7 | 2.6 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 516.8 | 96.1 | 1.0 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 354.6 | 68.5 | 0.3 | — | — | — | — | 1 | passed | [20261219185403770189-dc034df6](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261219185403770189-dc034df6/run.json) |

<a id="lfm2.5-2.6b-q4_0-webgpu-float16-ar"></a>
## lfm2.5-2.6b / akas / q4_0 / webgpu / float16 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `float16`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | native-token-step-v2 | 445.5 | 168.0 | 154.6 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 512 | 128 | native-token-step-v2 | 941.2 | 167.1 | 98.2 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 2048 | 128 | native-token-step-v2 | 917.2 | 162.2 | 42.4 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 8192 | 128 | native-token-step-v2 | 799.2 | 150.9 | 11.5 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 16384 | 128 | native-token-step-v2 | 690.1 | 138.0 | 5.2 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 32768 | 128 | native-token-step-v2 | 539.1 | 119.9 | 2.1 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 65536 | 128 | native-token-step-v2 | 370.1 | 95.4 | 0.7 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
| 1 | 130944 | 128 | native-token-step-v2 | 228.2 | 67.9 | 0.2 | — | — | — | — | 1 | passed | [20261217222043520692-08c98a79](https://github.com/kreasof-ai/akas/blob/1cedbe1052bf3f5b5c422d4372f47e884d2d6e9c/benchmarks/runs/20261217222043520692-08c98a79/run.json) |
