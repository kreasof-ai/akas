# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

All three runtimes were measured on one RTX PRO 6000 Blackwell with `client-stream-burst-v1`: C1/4/16/64/256, 2,048 prompt tokens and 128 output tokens per request, the same synthetic prompt IDs, greedy sampling, and no prefix cache. Prefill rate counts prompt tokens through the maximum TTFT, including queueing; decode counts the 127 remaining tokens per request. Complete-burst rate counts all output tokens. The prior AKAS [latency reference](https://github.com/kreasof-ai/akas/blob/64cbf1401903d77a6a836f758c6e6c64672abf7c/benchmarks/runs/20261204202810091371-fd6f2602/run.json) is included in Candidate attempts. All displayed rates are medians of the retained repetitions.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

Qualification notes:

- Both frozen baselines retain one measured repetition per shape. Their rates are timing evidence.
- vLLM changed greedy IDs at concurrency 4, 16, 64 and 256 in the separate repeat run 20261204154526394254-b4de9473. SGLang repeat determinism is unverified.
- vLLM used NVFP4 KV and an FP8 QSA index. SGLang used an FP8 QSA index and BF16 recurrent state. Their greedy streams differ.
- Both AKAS repetitions returned 128 tokens for every request and matched greedy token IDs within each of the five shapes.
- The [independent FP64-expert comparison](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222235108326-f11b2225/run.json) found a BOS argmax mismatch (AKAS 2, oracle 3710). The chat first token and both teacher-forced continuation argmaxes matched; the short BOS and chat slot-reuse checks were bitwise identical. Full-model qualification is incomplete.
- The [measured bundle and integrity record](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204223619424855-c502d621/run.json) verify the same phase and reset binaries as the oracle comparison and [CUDA profile](https://github.com/kreasof-ai/akas/blob/bcdb5f87748e1e925c7fd691b8665bbf7ccad5b0/benchmarks/runs/20261204222356635243-fcc29048/run.json). Restoring the BF16 KV declaration for the timed run changed only the top-level manifest metadata.

## qwen4-35b-a3b-fp8 / fp8 / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / client-stream-burst-v1 / native engine token stream](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | [vllm cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar) | [sglang cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 19,714.0 † | 27,441.4 † | 24,230.0 † |
| 4 | 2048 | 22,239.2 † | 32,079.4 † | 29,372.2 † |
| 16 | 2048 | 22,152.3 † | 34,643.8 † | 29,826.3 † |
| 64 | 2048 | 21,706.5 † | 34,461.4 † | 30,874.0 † |
| 256 | 2048 | 20,443.5 † | 32,834.4 † | 31,003.4 † |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / client-stream-burst-v1 / native engine token stream](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | [vllm cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar) | [sglang cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 131.1 † | 152.5 † | 149.6 † |
| 4 | 2048 | 376.7 † | 367.4 † | 476.9 † |
| 16 | 2048 | 685.6 † | 908.0 † | 928.4 † |
| 64 | 2048 | 952.6 † | 1,281.2 † | 1,231.1 † |
| 256 | 2048 | 1,113.2 † | 1,706.6 † | 1,392.8 † |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / native engine token stream](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | [vllm cuda default / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar) | [sglang cuda default / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 119.2 † | 141.0 † | 137.1 † |
| 4 | 2048 | 297.9 † | 332.7 † | 381.8 † |
| 16 | 2048 | 607.3 † | 782.0 † | 805.1 † |
| 64 | 2048 | 888.1 † | 1,176.8 † | 1,176.4 † |
| 256 | 2048 | 1,012.8 † | 1,519.0 † | 1,380.1 † |
