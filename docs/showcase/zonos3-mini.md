# ZONOS3-Mini speech synthesis

[All showcases](README.md)

## Streaming speech on NVIDIA L40S

Native BF16 language-model weights and the compact FP32 `keep2_plain` codec.
Both servers streamed 44.1 kHz float32 PCM over HTTP for the same fixed
30-word English prompt (50 prompt frames, `max_tokens=384`, prefix decoding).
Each row is one request burst; throughput is total generated audio duration
divided by client wall time.

[Full benchmark report](https://github.com/kreasof-ai/akas/blob/71eaf6e680f9d5ec85a5043cc5e35433ac144232/benchmarks/reports/20261117T224439Z-2426baf919b1/README.md)

![ZONOS3-Mini on L40S: burst completion time on a linear scale, audio throughput, and throughput speedup relative to Zyphra's native CUDA runtime at matched concurrency.](https://raw.githubusercontent.com/kreasof-ai/akas/45bc9c006efd1a00dfb76df133ab3b1dfb348e5a/benchmarks/runs/20261117231016345646-b1f74c89/figures/throughput.svg)

<details>
<summary>Audio throughput, relative speedup, and median time to first audio</summary>

| Concurrent requests | AKAS audio seconds/s | Zyphra native audio seconds/s | Speedup | AKAS median time to first audio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.80 | 15.53 | 1.85× | 43 ms |
| 4 | 52.10 | 42.46 | 1.23× | 20 ms |
| 16 | 68.73 | 47.81 | 1.44× | 51 ms |
| 64 | 115.60 | 68.12 | 1.70× | 287 ms |
| 256 | **142.11** | 17.35 | **8.19×** | 911 ms |

</details>

AKAS returned finite, non-silent audio for all 341 requests. At C256 it
completed the burst in 20.15 seconds and delivered **2.09×** Zyphra's best
measured throughput (C64). The matched C256 speedup also reflects Zyphra's
prefill budget, which serialized admission into waves in that run.

On the same CUDA bundle, greedy and seeded sampled requests reproduced their
token rows and PCM bitwise on slot reuse at every tested concurrency. Codec
probes matched Zyphra's `ISTFTStream` within tolerance (worst RMS error
`1.53e-4`). These checks do not establish end-to-end equivalence with Zyphra.
Evidence:
[Zyphra baseline](https://github.com/kreasof-ai/akas/blob/1042dbbe1dee7c0e6ad519374ecfd8ef85183f65/benchmarks/reports/20261117T160518Z-59b3379b9d08/README.md) ·
[AKAS measurements](https://github.com/kreasof-ai/akas/blob/092e255f32f6bd5cb3f8e03fd1e8bc95802e033c/benchmarks/runs/20261117224439048177-b767426d/report.json) ·
[correctness checks](https://github.com/kreasof-ai/akas/blob/72bb2dc8a1fee29e3cfe2f1a40e967e6228c58f5/benchmarks/runs/20261117224224262017-91925158/report.json).

<details>
<summary>Regenerate the plot from the benchmark archive</summary>

```sh
akas_run=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261117224439048177-b767426d)
native_report=$(uv run --no-sync python -m tools.benchmark_archive fetch reports 20261117T160518Z-59b3379b9d08)
uv run --no-sync python -m tools.plot_comparison "$akas_run" build/zonos3-streaming.svg \
  --native-baseline "$native_report"
```

</details>

## Fixed-voice synthesis on Radeon RX 6700 XT and CPU

**ZONOS3-Mini† · Q8_0 weights and F32 ZAC projector · Radeon RX 6700 XT (Vulkan) · Ryzen 5 5600 (CPU)**

Results from the [November 17, 2026 fixed-voice benchmark](https://github.com/kreasof-ai/akas/blob/b45b707fb78c9333ed37a49f860a8d6d2103c625/benchmarks/reports/20261117T121145Z-48e3bd2d83ae/COMPARISON.md)
cover 258 FLORES-200 prompts across 43 languages, with matching settings on
AKAS WebGPU/Vulkan, llama.cpp b12424 Vulkan, and llama.cpp CPU. The optimized program uses
256-row prefill with the same decode, sampling, codec, and waveform pipeline.
Each prompt has two measured requests after one warmup.

![ZONOS3-Mini fixed-voice request latency, real-time factor, and wall-time speedup versus llama.cpp CPU by prompt length.](../assets/zonos3-mini/throughput.svg)

<details>
<summary>Request latency, real-time factor, and CPU-relative wall speedup (medians)</summary>

| Prompt tier | AKAS wall s | llama.cpp Vulkan wall s | llama.cpp CPU wall s | AKAS RTF | Vulkan RTF | CPU RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.843 | 1.413 | 1.664 | 0.231 | 0.404 | 0.476 |
| Medium | 1.027 | 1.659 | 2.025 | 0.227 | 0.391 | 0.459 |
| Long | 1.489 | 2.702 | 3.013 | 0.211 | 0.356 | 0.426 |
| All | 1.046 | 1.582 | 1.933 | 0.226 | 0.392 | 0.462 |

</details>

### HIP and WebGPU on the canonical 60-case suite

The retained `speech-language-voices-v1` runs cover 60 prompts across 10
languages. The table uses tier medians from
[WebGPU](https://github.com/kreasof-ai/akas/blob/de95b36413a35e8f59d96945325fb008c11d18bf/benchmarks/runs/20261117114524389596-212345e0/report.json) and
[HIP](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/report.json);
speed is the ratio of tier-median RTFs.

| Prompt tier | WebGPU wall s | HIP wall s | WebGPU RTF | HIP RTF | HIP speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 0.852 | 0.673 | 0.240 | 0.189 | 1.2694× |
| Medium | 1.052 | 0.777 | 0.222 | 0.178 | 1.2513× |
| Long | 1.710 | 1.336 | 0.209 | 0.169 | 1.2376× |
| All | 1.098 | 0.838 | 0.221 | 0.177 | 1.2494× |

Across the individual prompts, the slowest HIP-over-WebGPU ratio is 1.0238× and
the geometric mean is 1.2470×. The separate English and demo workloads also
retain HIP runs
[20261220095612661610-c76d724c](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/report.json)
and
[20261220095732696163-4e6034f6](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095732696163-4e6034f6/report.json),
with worst ratios 1.1564× and 1.0753× respectively.

![ZONOS3-Mini request latency and real-time factor on the RX 6700 XT comparing WebGPU and HIP.](../assets/zonos3-mini/hip-webgpu.svg)

Regenerate the comparison plot from the archived runs:

```sh
web=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261117114524389596-212345e0)
hip=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220095256485319-a33412f5)
uv run --no-sync python -m tools.plot_comparison \
  --webgpu-run "$web" --hip-run "$hip" \
  --out docs/assets/zonos3-mini/hip-webgpu.svg
```

Across the **253 prompts completed by all three runtimes**, AKAS delivered **1.534× wall-time speedup**
and **1.712× audio-throughput speedup** over llama.cpp Vulkan by geometric mean. Relative to llama.cpp CPU, AKAS achieved **1.876× wall-time speedup**, while llama.cpp Vulkan achieved **1.223×**.

RTF is wall seconds per second of generated audio. Timings cover a warm
localhost request through receipt of complete PCM16. The plots show tier
medians and interquartile ranges. The third panel shows CPU wall time divided by each GPU runtime's wall time, with CPU at 1×. † All three profiles remain
**unqualified**: deterministic PCM and operation-level checks do not replace the
required independent full-model speech qualification. Intelligibility,
pronunciation, and MOS were not measured.

The earlier [43-language fixed-voice benchmark](https://github.com/kreasof-ai/akas/blob/e15f76bee2435c30b707c80778aed594ed88170f/benchmarks/reports/20261117T071744Z-ad4250ae7c74/README.md)
retains its original results: 253 matched prompts, 1.369× wall-time and 1.477×
audio-throughput speedup over llama.cpp Vulkan. Two Japanese prompts reached
the frame limit and three Punjabi prompts returned silence. Its CPU comparison
reported 1.678× wall-time speedup for AKAS over llama.cpp CPU.
[Original-sample comparison](https://github.com/kreasof-ai/akas/blob/b45b707fb78c9333ed37a49f860a8d6d2103c625/benchmarks/reports/20261117T121145Z-48e3bd2d83ae/README.md)

**Audio samples** · Unedited AKAS output for FLORES-200 devtest row 942.
WAVs are mono PCM16 at 44.1 kHz. RTF is shown for timed benchmark samples.
The source text is from [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

| Language | Voice source | Audio | Duration | RTF |
| --- | --- | --- | ---: | ---: |
| English | Savannah (English) | [WAV](../assets/zonos3-mini/english.wav) | 3.40 s | 0.262 |
| Indonesian | FLEURS Indonesian reference | [WAV](../assets/zonos3-mini/indonesian-fleurs.wav) | 4.33 s | — |
| Japanese | FLEURS Japanese reference | [WAV](../assets/zonos3-mini/japanese-fleurs.wav) | 4.67 s | — |
| Mandarin | Haoran (Mandarin) | [WAV](../assets/zonos3-mini/mandarin.wav) | 3.20 s | 0.276 |
| Hindi | Ananya (Hindi) | [WAV](../assets/zonos3-mini/hindi.wav) | 4.07 s | 0.244 |

The Indonesian and Japanese clips use speaker rows from the FLEURS
`id_id` and `ja_jp` test splits. All six prompts per language reached end of
speech in this synthesis run, including the two Japanese prompts that
reached the frame limit in the fixed-voice benchmark.
[FLEURS audio dataset](https://huggingface.co/datasets/google/fleurs) ·
[Synthesis record](https://github.com/kreasof-ai/akas/blob/4c7bfaa20d59b1a4e0ff0c81c8de14e73dbcf1d7/benchmarks/runs/20261117082408590505-2855e9c0/report.json)

Regenerate the plot after retrieving the archived report:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch reports 20261117T121145Z-48e3bd2d83ae
uv run --no-sync python -m tools.plot_comparison REPORT_DIRECTORY/report.json docs/assets/zonos3-mini/throughput.svg
```

Replace `REPORT_DIRECTORY` with the verified directory printed by the fetch command.

## Radeon RX 6700 XT: HIP evidence

The HIP runs above retain their frozen references, deterministic PCM checks,
and output checks. The exact codec80 backbone qualification passed 160 checks
as
[20261221170430386861-218026ac](https://github.com/kreasof-ai/akas/blob/0783c781060bc3e02885e9b5f93b26c42f8afbc8/benchmarks/runs/20261221170430386861-218026ac/report.json).
Fetch the main run to inspect its source snapshot, benchmark profile, speech
program, phase manifests, and kernel evidence:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220095256485319-a33412f5
```