# Campaign benchmark report

UTC: 2026-12-07T01:11:28.698273Z → 2026-12-07T01:16:21.901979Z. Status: `retained measurements`. Active time: 0.00 hours; per-configuration ceiling: not set.

Source: `e9a4cc1fa1cfcfe0199b878e24290327df2a50e9`; measured source tree: `b1dcf20e42cc05dabf2da6da7725adb9db52e1201ea20c1c8e5a66e210a312df`.

Qualified AKAS deployments: **0/2**. Qualified baseline profiles: **1/2**.

- [Side-by-side tables for every requested shape](COMPARISON.md)
- [All AKAS configurations and per-shape measurements](AKAS.md)
- [All baseline profiles and per-shape measurements](BASELINES.md)
- [Every candidate attempt](CANDIDATES.md)
- [Full measurement CSV](measurements.csv) · [Candidate measurement CSV](candidate-measurements.csv) · [Candidate outcomes CSV](candidates.csv)
- [Selected kernel implementations and schedules](SCHEDULES.json) · [Portable report data](report.json) · [Campaign snapshot](campaign.json)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

## Hardware and measurement provenance

| Hardware | Driver | Baseline/runtime | Version or revision | Source | Evidence |
| --- | --- | --- | --- | --- | --- |
| NVIDIA L40S | 595.112.07 | onejev / elephant-1 / bf16 / decision | 2.14.1+cu130 | `e9a4cc1fa1cfcfe0199b878e24290327df2a50e9` | [20261206173419502537-5158b740](https://github.com/kreasof-ai/akas/blob/6c7e0a429a68ef8d6b5b50c994fed7677bd6a171/benchmarks/runs/20261206173419502537-5158b740/run.json) |
| {} |  | onejev / elephant-1 / fp8 / decision |  | `unknown` | — |

Captured host: 4 logical CPUs; Linux-6.12.115-140.210.amzn2023.x86_64-x86_64-with-glibc2.39.

```text
index, uuid, name, driver_version, memory.total [MiB], power.limit [W], clocks.max.sm [MHz], clocks.max.memory [MHz]
0, GPU-734b8e84-11a6-c9ed-666c-9eca03a992c7, NVIDIA L40S, 595.112.07, 46068 MiB, 350.00 W, 2520 MHz, 9001 MHz
```

Full dependency versions, runtime hyperparameters, checkpoint hashes, UTC timestamps, sample values and artifact checksums are retained in the linked run records and report.json. Selected schedules include each operation’s parameters, implementation, geometry and qualification evidence.

## Selected configurations

HTTP speedup below is against the first qualified AKAS candidate in the same configuration. External baselines are shown separately in the side-by-side tables. Peak VRAM is sampled whole-device usage.

| Configuration | KV dtype | Chunk | Prefill group | Replay | Trials allowance | HTTP speedup over own reference | Peak VRAM GiB | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |

## Complete requested AKAS coverage

| Model | Weights | Backend | KV request | Mode | Outcome | Time min | Selected run | Reason |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| elephant-1 | bf16 | cuda | bfloat16 | decision | [unqualified](AKAS.md#elephant-1-bf16-cuda-bfloat16-decision) | 0.0 | — | Retained measurements; no qualified deployment imported |
| elephant-1 | fp8 | cuda | bfloat16 | decision | [unqualified](AKAS.md#elephant-1-fp8-cuda-bfloat16-decision) | 0.0 | — | Retained measurements; no qualified deployment imported |

## Candidate outcomes

8 attempts: 8 passed.

| Rejection or deadline | Attempts |
| --- | ---: |
