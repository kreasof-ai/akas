# Inkling-2-Mini native phases on one NVIDIA L40S

Measured November 30, 2026 with the original NVFP4/MXFP8 checkpoint and BF16 KV. The harnesses used identical 2,048-token prompts and greedy 128-token generation with EOS ignored and prefix reuse disabled. Prefill produced the first token. Each decode measurement covers the following 127 steps with every request resident.

Each cell shows prefill / decode in tokens per second. For each phase the table selects the fastest median of three warmed repetitions among the configurations tested.

| Resident batch | AKAS | vLLM | SGLang | AKAS / fastest measured baseline |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6,437 / 64.5 | 11,388 / 88.7 | 9,135 / 73.9 | 0.57× / 0.73× |
| 4 | 6,222 / 194.5 | 11,765 / 229.5 | 9,638 / 218.7 | 0.53× / 0.85× |
| 16 | 6,233 / 515.9 | 11,869 / 684.8 | 9,653 / 619.0 | 0.53× / 0.75× |
| 64 | 6,235 / 1,053.5 | 11,739 / 1,404.0 | 9,609 / 1,297.3 | 0.53× / 0.75× |
| 256 | — | — | — | — |

Timing uses synchronized native engine wall time and excludes HTTP and model loading. AKAS uses executor feedback for decode. The vendor harnesses include model dispatch and scheduler work. The vLLM C16 and C64 harness and the SGLang Ada compatibility C64 harness retire expired sliding-window cache after completed prefill.

The measured AKAS checkout was `5ecf1c467cd51766e96eee5dcec252722c352e55`. The tile-major bundle requires the local NVFP4 changes from that checkout. The comparison uses vLLM `0.34.1rc1.dev248+g8c102bebd` and SGLang `0.5.6.post3.dev15594+gffc106df9` with an Ada compatibility overlay. There is no verified fully resident C256 result. The compiled AKAS C256 bundle requires 57 GiB for its BF16 KV buffers, including sliding-window allocation.

[Raw timings and configuration details](measurements.json) · [Run record](run.json)
