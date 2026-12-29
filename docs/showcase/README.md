# Benchmark showcases

Each page pairs measurements with the hardware, workload and evidence behind
them. Run the reproduction commands from the AKAS repository root. Run and report
evidence links target immutable benchmark-archive commits; their payloads are not
checked out on `main`.

## Serving and cache

[**Tiered prefix caching on SWE-bench**](cache-backend.md) · NVIDIA L40S

With 128 users sharing 64 slots and a 16 GiB RAM tier, AKAS reused 95.78% of
prompt tokens; RAM supplied 3,954 requests and local NVMe supplied 70. Faster
B64 decode and fewer SSD restores reduced wall time from 76.12 to 47.30 minutes,
while the median queue fell from 77.31 to 24.96 seconds.

## Language and decision models

| Model | Hardware | What the benchmark measures |
| --- | --- | --- |
| [LFM2.5](lfm25.md) | L40S, H200, RX 6700 XT | Concurrent generation, memory use and the SealKV K4V4 trade-off |
| [Qwen4-35B-A3B-FP8](qwen4.md) | RTX PRO 6000 Blackwell | Prefill, decode and complete bursts against vLLM and SGLang |
| [LFM3-1.7B](lfm3.md) | L4, RX 6700 XT | Single-request inference across long prefixes |
| [Nanbeige4.3-3B](nanbeige.md) | RX 6700 XT | Long-context streaming generation with retained HIP runs |
| [Spark X2.6-4B](spark.md) | L4 | Q4_K_M prefill, decode and memory use |
| [Inkling-2-Mini](inkling.md) | L4 | Concurrent Q4_K_M generation |
| [Elephant-1](elephant-1.md) | L40S | Text and multimodal decisions with BF16 and FP8 weights |
| [SenseNova-Decision-4B](sensenova-decision-4b.md) | L40S | FP8 decision throughput and estimated utilization for text and image prompts |

## Audio and images

| Model | Hardware | What to explore |
| --- | --- | --- |
| [ZONOS3-Mini](zonos3-mini.md) | L40S, RX 6700 XT, CPU | Time to first audio, streaming throughput and multilingual samples |
| [Qwen3 ASR](qwen3-asr.md) | RX 6700 XT | Transcription latency, real-time factor and transcript agreement |
| [Inworld Voice Isolator](voice-isolator.md) | RX 6700 XT | Enhancement latency, isolated speech and removed background audio |
| [Qwen-Image, FLUX.3 and MOSS](image-generation.md) | L4 | Side-by-side images and latency from 512² to 2048² |
| [LoopDVR vision](loopdvr.md) | RX 6700 XT | All 12 LoopDet, LoopSeg and LoopPose variants with exact-reference checks |

[Benchmarking guide](../benchmarking.md) · [Run index](../../benchmarks/RESULTS.md) ·
[AKAS setup](../../README.md#getting-started)
