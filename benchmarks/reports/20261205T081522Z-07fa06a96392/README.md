# Campaign benchmark report

UTC: 2026-12-05T08:15:22.110632Z → 2026-12-05T08:46:00.331636Z. Status: `retained measurements`. Active time: 0.00 hours; per-configuration ceiling: not set.

Source: `None`; measured source tree: `fdef42f1b4c1c9fd1935a55840423e007b458ffa48b83c35bcee99014c2987d9`.

Qualified AKAS deployments: **1/1**. Qualified baseline profiles: **0/2**.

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
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.06 | akas / qwen4-35b-a3b-fp8 / fp8 / ar | 0.1.0 | `None` | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.06 | vllm / qwen4-35b-a3b-fp8 / fp8 / ar | 0.1.dev26393+gf247de72b | `None` | [20261204160411286804-005c5762](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160411286804-005c5762/run.json) |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 620.70.06 | sglang / qwen4-35b-a3b-fp8 / fp8 / ar | 0.5.24.dev1+gcd1dc28 | `None` | [20261204160923461675-fb889f0e](https://github.com/kreasof-ai/akas/blob/73dac2471f18c47fbdefb0b2bed1e4a67f0ef572/benchmarks/runs/20261204160923461675-fb889f0e/run.json) |

Captured host: 24 logical CPUs; Linux-4.19.0-gvisor-x86_64-with-glibc2.39.

```text
index, uuid, name, driver_version, memory.total [MiB], power.limit [W], clocks.max.sm [MHz], clocks.max.memory [MHz]
0, GPU-0bd3f2a9-34cd-6904-3e6e-b4754758ff7b, NVIDIA RTX PRO 6000 Blackwell Server Edition, 620.70.06, 97887 MiB, 600.00 W, 2430 MHz, 12481 MHz
```

Full dependency versions, runtime hyperparameters, checkpoint hashes, UTC timestamps, sample values and artifact checksums are retained in the linked run records and report.json. Selected schedules include each operation’s parameters, implementation, geometry and qualification evidence.

## Selected configurations

HTTP speedup below is against the first qualified AKAS candidate in the same configuration. External baselines are shown separately in the side-by-side tables. Peak VRAM is sampled whole-device usage.

| Configuration | KV dtype | Chunk | Prefill group | Replay | Trials allowance | HTTP speedup over own reference | Peak VRAM GiB | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar | bfloat16 | None | None | None | 0 | 1.004x | — | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |

## Complete requested AKAS coverage

| Model | Weights | Backend | KV request | Mode | Outcome | Time min | Selected run | Reason |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| qwen4-35b-a3b-fp8 | fp8 | cuda | bfloat16 | ar | [qualified; passed](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | 0.0 | [20261205084326322695-8bc14dae](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/run.json) |  |

## Candidate outcomes

2 attempts: 2 passed.

| Rejection or deadline | Attempts |
| --- | ---: |
