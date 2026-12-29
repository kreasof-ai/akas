# Campaign benchmark report

UTC: 2026-12-29T20:57:15.508093Z → 2026-12-29T20:57:44.835970Z. Status: `retained measurements`. Active time: 0.00 hours; per-configuration ceiling: not set.

Source: `0a27be09507611a40ff4c1effbfbbfbd8f31d789`; measured source tree: `acf42d70f5590b3ba46bc6cab3d5f31c6222f985f388e66857d5d8d536509ba8`.

Qualified AKAS deployments: **0/1**. Qualified baseline profiles: **0/1**.

- [Side-by-side tables for every requested shape](COMPARISON.md)
- [All AKAS configurations and per-shape measurements](AKAS.md)
- [All baseline profiles and per-shape measurements](BASELINES.md)
- [Every candidate attempt](CANDIDATES.md)
- [Full measurement CSV](measurements.csv) · [Candidate measurement CSV](candidate-measurements.csv) · [Candidate outcomes CSV](candidates.csv)
- [Selected kernel implementations and schedules](SCHEDULES.json) · [Portable report data](report.json) · [Campaign snapshot](campaign.json)

decision-forward-v1 measures a single classification forward per request. Prefill tok/s is the median prompt token rate. There is no decode phase. Unqualified measurements retain †.

## Hardware and measurement provenance

| Hardware | Driver | Baseline/runtime | Version or revision | Source | Evidence |
| --- | --- | --- | --- | --- | --- |
| NVIDIA L40S | 620.70.10 | sensenova / sensenova-decision-4b / bf16 / decision | 5.13.1 | `0a27be09507611a40ff4c1effbfbbfbd8f31d789` | [20261229160112903604-d302d8a6](https://github.com/kreasof-ai/akas/blob/363997c5ed56334282dc069ca69fcb96f2c34ee4/benchmarks/runs/20261229160112903604-d302d8a6/run.json) |

Captured host: 4 logical CPUs; Linux-6.12.120-145.220.amzn2023.x86_64-x86_64-with-glibc2.39.

```text
index, uuid, name, driver_version, memory.total [MiB], power.limit [W], clocks.max.sm [MHz], clocks.max.memory [MHz]
0, GPU-4b4ccd5d-1859-59fd-02c8-169a1a275ecd, NVIDIA L40S, 620.70.10, 46068 MiB, 350.00 W, 2520 MHz, 9001 MHz
```

Full dependency versions, runtime hyperparameters, checkpoint hashes, UTC timestamps, sample values and artifact checksums are retained in the linked run records and report.json. Selected schedules include each operation’s parameters, implementation, geometry and qualification evidence.

## Selected configurations

HTTP speedup below is against the first qualified AKAS candidate in the same configuration. External baselines are shown separately in the side-by-side tables. Peak VRAM is sampled whole-device usage.

| Configuration | KV dtype | Chunk | Prefill group | Replay | Trials allowance | HTTP speedup over own reference | Peak VRAM GiB | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |

## Complete requested AKAS coverage

| Model | Weights | Backend | KV request | Mode | Outcome | Time min | Selected run | Reason |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| sensenova-decision-4b | fp8 | cuda | bfloat16 | decision | [unqualified](AKAS.md#sensenova-decision-4b-fp8-cuda-bfloat16-decision) | 0.0 | — | Retained measurements; no qualified deployment imported |

## Candidate outcomes

1 attempts: 1 passed.

| Rejection or deadline | Attempts |
| --- | ---: |
