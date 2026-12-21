# Campaign benchmark report

UTC: 2026-12-21T12:13:25.301171Z → 2026-12-21T14:23:14.640147Z. Status: `complete`. Active time: 5.99 hours; per-configuration ceiling: 4.00 hours.

Source: `6f4ee7d1408b93afb0f3b974db60fa6238088cda`; measured source tree: `9e709843db0c76209df21341eb9071bbb46ead3d790b736f41594fbc6616553d`.

Qualified AKAS deployments: **1/1**. Qualified baseline profiles: **0/2**.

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
| AMD Radeon RX 6700 XT |  | akas / nanbeige-4.3-3b / q4_k_m / ar | 0.1.0 | `6f4ee7d1408b93afb0f3b974db60fa6238088cda` | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |
| {} |  | llama / nanbeige-4.3-3b / q4_k_m / ar |  | `unknown` | — |
| {} |  | llama / nanbeige-4.3-3b / q4_k_m / ar |  | `unknown` | — |

Full dependency versions, runtime hyperparameters, checkpoint hashes, UTC timestamps, sample values and artifact checksums are retained in the linked run records and report.json. Selected schedules include each operation’s parameters, implementation, geometry and qualification evidence.

## Selected configurations

HTTP speedup below is against the first qualified AKAS candidate in the same configuration. External baselines are shown separately in the side-by-side tables. Peak VRAM is sampled whole-device usage.

| Configuration | KV dtype | Chunk | Prefill group | Replay | Trials allowance | HTTP speedup over own reference | Peak VRAM GiB | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| nanbeige-4.3-3b-q4_k_m-hip-fp8-ar | fp8 | 32 | 1 | True | 1 | 1.000x | — | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |

## Complete requested AKAS coverage

| Model | Weights | Backend | KV request | Mode | Outcome | Time min | Selected run | Reason |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| nanbeige-4.3-3b | q4_k_m | hip | fp8 | ar | [qualified; complete](AKAS.md#nanbeige-4.3-3b-q4_k_m-hip-fp8-ar) | 359.5 | [20261221122348161912-f284aa96](https://github.com/kreasof-ai/akas/blob/ee9a0f745517195a52221f9c0f52d16f775d15f2/benchmarks/runs/20261221122348161912-f284aa96/run.json) |  |

## Candidate outcomes

2 attempts: 1 interrupted, 1 passed.

| Rejection or deadline | Attempts |
| --- | ---: |
| previous supervisor exited | 1 |
