# AKAS configurations

[Campaign overview](README.md) · [Side-by-side tables](COMPARISON.md) · [CSV](measurements.csv)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

<a id="nanbeige-4.3-3b-q4_k_m-hip-fp8-ar"></a>
## nanbeige-4.3-3b / akas / q4_k_m / hip / fp8 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `fp8`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | client-stream-burst-v1 | 128.8 | 63.4 | 56.8 | — | 56.8 | 248.5 | 15.8 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |
| 1 | 512 | 128 | client-stream-burst-v1 | 412.7 | 60.3 | 38.2 | — | 38.2 | 1,240.6 | 16.6 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |
| 1 | 2048 | 128 | client-stream-burst-v1 | 364.0 | 53.9 | 16.0 | — | 16.0 | 5,626.2 | 18.6 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |
| 1 | 8192 | 128 | client-stream-burst-v1 | 234.5 | 41.1 | 3.4 | — | 3.4 | 34,938.5 | 24.3 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |
| 1 | 16384 | 128 | client-stream-burst-v1 | 158.2 | 28.3 | 1.2 | — | 1.2 | 103,543.2 | 35.3 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |
| 1 | 32768 | 128 | client-stream-burst-v1 | 93.9 | 18.7 | 0.4 | — | 0.4 | 348,831.2 | 53.4 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |
| 1 | 65408 | 128 | client-stream-burst-v1 | 51.9 | 11.5 | 0.1 | — | 0.1 | 1,259,257.6 | 86.8 | 1 | unqualified | [20261220075346133576-2397524e](https://github.com/kreasof-ai/akas/blob/b586c26f29a578caeadc8a21126dc5061bb2a558/benchmarks/runs/20261220075346133576-2397524e/run.json) |

<a id="nanbeige-4.3-3b-q4_k_m-webgpu-fp8-ar"></a>
## nanbeige-4.3-3b / akas / q4_k_m / webgpu / fp8 / ar

Profile status: **unqualified**; qualification: **unqualified**; effective KV dtype: `fp8`. Evidence: —.

Peak device GiB: —; peak host process RSS GiB: —. Loading and in-process compilation are included in host RSS.

Retained measurements; no qualified deployment imported

| B | Prefix | Output | Phase protocol | Prefill tok/s | Decode tok/s | Native output tok/s | Engine output tok/s | Burst output tok/s | TTFT ms | TPOT ms | Repeats | Qualification | Evidence |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 32 | 128 | client-stream-burst-v1 | 94.5 | 62.2 | 53.7 | — | 53.7 | 338.5 | 16.1 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
| 1 | 512 | 128 | client-stream-burst-v1 | 270.9 | 55.8 | 30.7 | — | 30.7 | 1,890.3 | 17.9 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
| 1 | 2048 | 128 | client-stream-burst-v1 | 253.5 | 53.5 | 12.2 | — | 12.2 | 8,077.4 | 18.7 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
| 1 | 8192 | 128 | client-stream-burst-v1 | 179.6 | 39.0 | 2.6 | — | 2.6 | 45,620.2 | 25.7 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
| 1 | 16384 | 128 | client-stream-burst-v1 | 130.1 | 26.8 | 1.0 | — | 1.0 | 125,940.1 | 37.4 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
| 1 | 32768 | 128 | client-stream-burst-v1 | 84.3 | 18.0 | 0.3 | — | 0.3 | 388,929.4 | 55.5 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
| 1 | 65408 | 128 | client-stream-burst-v1 | 48.8 | 4.3 | 0.1 | — | 0.1 | 1,341,654.2 | 234.4 | 1 | unqualified | [20261210105356539208-e0e27680](https://github.com/kreasof-ai/akas/blob/d5a66f6410c8de47e27192e766152491eb65cd99/benchmarks/runs/20261210105356539208-e0e27680/run.json) |
