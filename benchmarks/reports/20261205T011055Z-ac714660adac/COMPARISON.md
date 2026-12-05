# Side-by-side throughput

[Campaign overview](README.md) · [Native prefill/decode and latency: AKAS](AKAS.md) · [Baseline phase rates and latency](BASELINES.md)

Retained measurements; importing evidence does not qualify an AKAS deployment. All values are medians. Phase protocol labels describe the measured boundaries. client-stream-burst-v1 uses concurrent token-arrival timestamps: TTFT includes queueing and prefill rate is total prompt tokens divided by maximum TTFT. native-gpu-prefill-ar127-v1 uses CUDA events around native prefill and autoregressive decode. Column labels distinguish native engine delivery, CUDA events and HTTP/SSE transports. Decode counts the remaining output tokens after the first. Unqualified values retain †. Original run records and source snapshots are unchanged.

Every shape is shown for prefill, decode and complete-burst output throughput. Phase columns display each runtime's reported timing boundary, labeled by its protocol. They do not calculate cross-protocol speedups. Each column links to its full profile and retained settings. † marks an incomplete correctness qualification or a failed correctness check; the reason is stated below. Timing samples are retained. Missing values are not replaced by zero.

Qualification notes:

- Both frozen baselines retain one measured repetition per shape. Their rates are timing evidence.
- vLLM changed greedy IDs at concurrency 4, 16, 64 and 256 in the separate repeat run 20261204154526394254-b4de9473. SGLang repeat determinism is unverified.
- vLLM used NVFP4 KV. SGLang selected `fp4_e4m3_block16` KV and used BF16 recurrent state. Both used FP8 QSA indices, and their greedy streams differ.
- Untimed probes at the frozen runtime revisions disagreed on the BOS prediction: vLLM selected 2 and SGLang selected 3710. The FP64-expert oracle selected 3710 (cross-runtime run 20261205003550106642-96a3bd32).

## qwen4-35b-a3b-fp8 / fp8 / ar

### Prefill tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / client-stream-burst-v1 / native engine token stream](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | [vllm cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar) | [sglang cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 21,932.4 † | 27,441.4 † | 24,230.0 † |
| 4 | 2048 | 25,077.3 † | 32,079.4 † | 29,372.2 † |
| 16 | 2048 | 24,533.2 † | 34,643.8 † | 29,826.3 † |
| 64 | 2048 | 24,006.8 † | 34,461.4 † | 30,874.0 † |
| 256 | 2048 | 22,755.7 † | 32,834.4 † | 31,003.4 † |

### Decode tok/s — reported phase timing

| B | Prefix | [akas cuda bfloat16 / client-stream-burst-v1 / native engine token stream](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | [vllm cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar) | [sglang cuda default / client-stream-burst-v1 / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 139.4 † | 152.5 † | 149.6 † |
| 4 | 2048 | 432.9 † | 367.4 † | 476.9 † |
| 16 | 2048 | 745.6 † | 908.0 † | 928.4 † |
| 64 | 2048 | 1,070.4 † | 1,281.2 † | 1,231.1 † |
| 256 | 2048 | 1,265.4 † | 1,706.6 † | 1,392.8 † |

### Complete-burst output tok/s

| B | Prefix | [akas cuda bfloat16 / native engine token stream](AKAS.md#qwen4-35b-a3b-fp8-fp8-cuda-bfloat16-ar) | [vllm cuda default / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-vllm-cuda-fp8-ar) | [sglang cuda default / native engine token stream](BASELINES.md#baseline-qwen4-35b-a3b-fp8-sglang-cuda-fp8-ar) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 127.3 † | 141.0 † | 137.1 † |
| 4 | 2048 | 340.8 † | 332.7 † | 381.8 † |
| 16 | 2048 | 662.2 † | 782.0 † | 805.1 † |
| 64 | 2048 | 997.8 † | 1,176.8 † | 1,176.4 † |
| 256 | 2048 | 1,157.4 † | 1,519.0 † | 1,380.1 † |
