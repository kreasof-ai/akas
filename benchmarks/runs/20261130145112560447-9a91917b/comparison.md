# Inkling-2-Mini contiguous KV tile loads on L40S

Decode throughput in tokens per second at PP2048/TG128, using the median of three warmed runs. The first token comes from prefill. All requests stayed resident for the following 127 greedy steps.

| Resident batch | Previous AKAS | AKAS with contiguous loads | Change | vLLM | SGLang |
| ---: | ---: | ---: | ---: | ---: | ---: |
| C16 | 515.9 | 523.0 | +1.4% | 684.8 | 619.0 |
| C64 | 1,053.5 | 1,150.7 | +9.2% | 1,404.0 | 1,297.3 |

Both AKAS runs use tile-major NVFP4 weights and the same BF16 KV layout. The C16 and C64 bundles differ only in the relative-attention kernel artifacts for the selected decode shapes. Attention kernel output checks matched bitwise. The complete runs matched the first and last generated tokens.

AKAS commit `90ddab0c19b7f710e40195c3f94187a25ae642e7` includes the tile-major layout option and selects contiguous KV loads for the measured Ada shapes. Builds using AKAS’s Tensor pin `d854b5399e5124673fde931445c630d3e598ca76` selected byte-identical attention kernel binaries to those timed. Set the Inkling model option `weight_layout=tile-major` when compiling the program to reproduce the measured weight layout.

The vendor figures come from the earlier resident-batch comparison. [Previous AKAS and vendor measurements](https://github.com/kreasof-ai/akas/blob/a55ebfd0686dc86567d4cd6ea71d277b5d1ae66e/benchmarks/runs/20261130141310433332-e6d422e1/comparison.md).

[Raw timings](measurements.json) · [Run record](run.json)
