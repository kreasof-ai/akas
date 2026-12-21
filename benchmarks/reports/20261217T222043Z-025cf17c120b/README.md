# Campaign benchmark report

UTC: 2026-12-17T22:20:43.520692Z → 2026-12-19T19:23:32.822670Z. Status: `retained measurements`. Active time: 0.00 hours; per-configuration ceiling: not set.

Source: `6f4ee7d1408b93afb0f3b974db60fa6238088cda`; measured source tree: `2827771f438c1733387a160d4debc84bd4d745eb049eb822c290bf8bd8618324`.

Qualified AKAS deployments: **0/2**. Qualified baseline profiles: **0/2**.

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
| {} |  | vllm / lfm2.5-2.6b / q4_0 / ar |  | `unknown` | — |
| {} |  | sglang / lfm2.5-2.6b / q4_0 / ar |  | `unknown` | — |

Full dependency versions, runtime hyperparameters, checkpoint hashes, UTC timestamps, sample values and artifact checksums are retained in the linked run records and report.json. Selected schedules include each operation’s parameters, implementation, geometry and qualification evidence.

## Selected configurations

HTTP speedup below is against the first qualified AKAS candidate in the same configuration. External baselines are shown separately in the side-by-side tables. Peak VRAM is sampled whole-device usage.

| Configuration | KV dtype | Chunk | Prefill group | Replay | Trials allowance | HTTP speedup over own reference | Peak VRAM GiB | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |

## Complete requested AKAS coverage

| Model | Weights | Backend | KV request | Mode | Outcome | Time min | Selected run | Reason |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| lfm2.5-2.6b | q4_0 | hip | float16 | ar | [unqualified](AKAS.md#lfm2.5-2.6b-q4_0-hip-float16-ar) | 0.0 | — | Retained measurements; no qualified deployment imported |
| lfm2.5-2.6b | q4_0 | webgpu | float16 | ar | [unqualified](AKAS.md#lfm2.5-2.6b-q4_0-webgpu-float16-ar) | 0.0 | — | Retained measurements; no qualified deployment imported |

## Candidate outcomes

2 attempts: 2 passed.

| Rejection or deadline | Attempts |
| --- | ---: |
