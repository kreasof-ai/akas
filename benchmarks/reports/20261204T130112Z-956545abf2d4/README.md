# Campaign benchmark report

UTC: 2026-12-04T13:01:12.627651Z → 2026-12-04T13:01:12.627666Z. Status: `complete`. Active time: 0.00 hours; per-configuration ceiling: not set.

Source: `946a4e8f676297b56275cfa743d0db3d044179d4`; measured source tree: `a455cc2cb44e29ec2013878ecacb4380407d183d76fb61f9f735355cc15c86d3`.

Qualified AKAS deployments: **1/1**. Qualified baseline profiles: **1/3**.

- [Side-by-side tables for every requested shape](COMPARISON.md)
- [All AKAS configurations and per-shape measurements](AKAS.md)
- [All baseline profiles and per-shape measurements](BASELINES.md)
- [Every candidate attempt](CANDIDATES.md)
- [Full measurement CSV](measurements.csv) · [Candidate measurement CSV](candidate-measurements.csv) · [Candidate outcomes CSV](candidates.csv)
- [Selected kernel implementations and schedules](SCHEDULES.json) · [Portable report data](report.json) · [Campaign snapshot](campaign.json)

All throughput and displayed latency values are medians over the retained repetitions. AKAS native decode counts the outputs after the first token; burst throughput counts all outputs. AKAS burst timing includes loopback HTTP/SSE, vLLM and SGLang burst timing uses native engine calls, and llama.cpp burst timing uses concurrent HTTP requests. Phase rates have distinct protocols and cannot be compared as equivalent kernel timings. Weight labels describe source storage; execution precision is recorded per configuration and can differ between operations. Unqualified timing values remain visible with † and are excluded from qualified claims. — means no retained measurement, never zero throughput.

## Hardware and measurement provenance

| Hardware | Driver | Baseline/runtime | Version or revision | Source | Evidence |
| --- | --- | --- | --- | --- | --- |
| NVIDIA L4 |  | akas / inkling-2-mini / q4_k_m / ar | 0.1.0 | `946a4e8f676297b56275cfa743d0db3d044179d4` | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |
| {} |  | vllm / inkling-2-mini / q4_k_m / ar |  | `unknown` | — |
| {} |  | sglang / inkling-2-mini / q4_k_m / ar |  | `unknown` | — |
| NVIDIA L4 | 595.112.07 | llama / inkling-2-mini / q4_k_m / ar | c7a9208f7b8da2056694138db5d9778395a559e0 | `946a4e8f676297b56275cfa743d0db3d044179d4` | [20261202124259379202-61c062ff](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261202124259379202-61c062ff/run.json) |

Captured host: 4 logical CPUs; Linux-6.12.115-140.210.amzn2023.x86_64-x86_64-with-glibc2.39.

```text
index, uuid, name, driver_version, memory.total [MiB], power.limit [W], clocks.max.sm [MHz], clocks.max.memory [MHz]
0, GPU-f5656da2-f815-d137-5640-bbdb7fa303b1, NVIDIA L4, 595.112.07, 23034 MiB, 72.00 W, 2040 MHz, 6251 MHz
```

Full dependency versions, runtime hyperparameters, checkpoint hashes, UTC timestamps, sample values and artifact checksums are retained in the linked run records and report.json. Selected schedules include each operation’s parameters, implementation, geometry and qualification evidence.

## Selected configurations

HTTP speedup below is against the first qualified AKAS candidate in the same configuration. External baselines are shown separately in the side-by-side tables. Peak VRAM is sampled whole-device usage.

| Configuration | KV dtype | Chunk | Prefill group | Replay | Trials allowance | HTTP speedup over own reference | Peak VRAM GiB | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| inkling-2-mini-q4_k_m-cuda-bfloat16-ar | bfloat16 | 4096 | 1 | True | 1 | 1.000x | — | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |

## Complete requested AKAS coverage

| Model | Weights | Backend | KV request | Mode | Outcome | Time min | Selected run | Reason |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| inkling-2-mini | q4_k_m | cuda | bfloat16 | ar | [qualified; complete](AKAS.md#inkling-2-mini-q4_k_m-cuda-bfloat16-ar) | 0.0 | [20261204120813230611-7c29f462](https://github.com/kreasof-ai/akas/blob/58ba1538f3d3f5e2e7382d9c329d400fb2108b30/benchmarks/runs/20261204120813230611-7c29f462/run.json) |  |

## Candidate outcomes

1 attempts: 1 passed.

| Rejection or deadline | Attempts |
| --- | ---: |
