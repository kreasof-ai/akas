# Qwen4-35B-A3B-FP8 on RTX PRO 6000 Blackwell

[All showcases](README.md)

**Qwen4-35B-A3B-FP8 · FP8 weights · NVIDIA RTX PRO 6000 Blackwell (97,887 MiB) · CUDA**

Qualified AKAS deployment with BF16 KV and INT8 GDN recurrent state, measured
December 5, 2026 under `client-stream-burst-v1` at concurrency 1 through 256.
Each request uses 2,048 synthetic prompt tokens and 128 output tokens with greedy
decode and no prefix cache. AKAS values are medians of two retained repetitions;
each frozen baseline contributes one retained measurement. The candidate passed
operation, workload and full-model reference checks.

![Qwen4-35B-A3B-FP8 prefill and decode throughput across concurrent requests 1 through 256, comparing AKAS, vLLM and SGLang on NVIDIA RTX PRO 6000 Blackwell.](../assets/qwen4-35b-a3b-fp8/throughput.svg)

<details>
<summary>Measurements (tokens per second)</summary>

**Prefill tok/s**

| Concurrent requests | AKAS prefill tok/s | vLLM prefill tok/s | SGLang prefill tok/s |
|---:|---:|---:|---:|
| 1 | 21,643.2 | 27,441.4 | 24,230.0 |
| 4 | 24,830.5 | 32,079.4 | 29,372.2 |
| 16 | 24,985.9 | 34,643.8 | 29,826.3 |
| 64 | 25,009.0 | 34,461.4 | 30,874.0 |
| 256 | 24,968.1 | 32,834.4 | 31,003.4 |

**Decode tok/s**

| Concurrent requests | AKAS decode tok/s | vLLM decode tok/s | SGLang decode tok/s |
|---:|---:|---:|---:|
| 1 | 136.4 | 152.5 | 149.6 |
| 4 | 429.7 | 367.4 | 476.9 |
| 16 | 1,170.8 | 908.0 | 928.4 |
| 64 | 3,072.3 | 1,281.2 | 1,231.1 |
| 256 | 6,003.3 | 1,706.6 | 1,392.8 |

**Complete-burst output tok/s**

| Concurrent requests | AKAS complete-burst tok/s | vLLM complete-burst tok/s | SGLang complete-burst tok/s |
|---:|---:|---:|---:|
| 1 | 124.7 | 141.0 | 137.1 |
| 4 | 338.2 | 332.7 | 381.8 |
| 16 | 671.3 | 782.0 | 805.1 |
| 64 | 1,038.2 | 1,176.8 | 1,176.4 |
| 256 | 1,239.8 | 1,519.0 | 1,380.1 |

</details>

AKAS decode throughput exceeds the faster frozen baseline at **B=16 (1.26×),
B=64 (2.40×) and B=256 (3.52×)**. Prefill remains below the frozen baselines at
these shapes, so this showcase does not claim a prefill or latency win.

The qualified BOS, chat and canonical-prefill probes match the FP64-expert oracle
and SGLang. The frozen vLLM runtime selects token `2` for the single-token BOS
probe while SGLang and the oracle select `3710`; that cross-runtime disagreement
is retained in the [baseline lock](../../benchmarks/campaigns/qwen4-35b-a3b-fp8-blackwell.baseline-lock.json)
rather than hidden. See the
[qualified campaign report](https://github.com/kreasof-ai/akas/blob/3e3a48b658a4a781719a425c1d80579c5d4a0dab/benchmarks/reports/20261205T081522Z-07fa06a96392/README.md),
[qualified run](https://github.com/kreasof-ai/akas/blob/e1a9415715cb89f6bbc88cfec679087ddd82a9ba/benchmarks/runs/20261205084326322695-8bc14dae/report.json)
and [full-model qualification](https://github.com/kreasof-ai/akas/blob/88e3dccf0b8209b4ceeb0f78755b57ea6247f212/benchmarks/runs/20261205081054910180-1c638b60/report.json)
for raw samples, selected schedules and logit comparisons.

<details>
<summary>Regenerate the plot from the benchmark archive</summary>

```sh
report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261205T081522Z-07fa06a96392)
uv run --no-sync python -m tools.plot_comparison "$report/report.json" \
  docs/assets/qwen4-35b-a3b-fp8/throughput.svg \
  --title 'Qwen4-35B-A3B-FP8 on NVIDIA RTX PRO 6000 Blackwell' \
  --subtitle 'FP8 weights · GDN INT8 state · CUDA · 2,048 prompt × 128 output tokens · December 5, 2026' \
  --footer 'Median and observed range · AKAS 2 repetitions, baselines 1 · client-stream-burst-v1
Identical checkpoint and synthetic input IDs. Decode counts the remaining 127 tokens after the first.' \
  --hashsalt akas-qwen4-blackwell-showcase \
  --akas-label 'AKAS · BF16 KV + INT8 GDN' \
  --vllm-label 'vLLM · NVFP4 KV' \
  --sglang-label 'SGLang · FP4 KV'
```

Replace the shell variable with the verified directory printed by the fetch
command if your shell does not support command substitution.

</details>
