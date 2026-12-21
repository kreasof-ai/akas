# Inworld Voice Isolator on AMD Radeon RX 6700 XT

[All showcases](README.md)

AKAS runs the released offline model in FP32 over WebGPU/Vulkan. On the
matched 3-second clip, it was **14.3× faster** than upstream FP32 on a
6-thread Ryzen 5 5600.

| Audio length | Upstream CPU | AKAS WebGPU | WebGPU RTF | AKAS HIP | HIP RTF | HIP speed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.00 s | 10.154 s | 0.710 s | 0.237 | 0.410 s | 0.137 | 1.7304× |
| 10.77 s | — | 5.768 s | 0.536 | 2.759 s | 0.256 | 2.0909× |
| 24.73 s | — | 11.521 s | 0.466 | 5.519 s | 0.223 | 2.0877× |

The HIP column is the retained HIP run
[20261220093945450693-ea1278e6](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/report.json).
HIP is faster than WebGPU on all three clips; the separate golden-3s
qualification run
[20261220095829161452-2f58e31c](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220095829161452-2f58e31c/report.json)
is 3.1501× the frozen WebGPU reference.

![Voice Isolator request latency and real-time factor on the RX 6700 XT comparing WebGPU and HIP.](../assets/voice-isolator/hip-webgpu.svg)

Regenerate the comparison plot from the archived runs:

```sh
web=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261120144956732293-6995a945)
hip=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220093945450693-ea1278e6)
uv run --no-sync python -m tools.plot_comparison \
  --webgpu-run "$web" --hip-run "$hip" \
  --out docs/assets/voice-isolator/hip-webgpu.svg
```

RTF is wall seconds per second of audio; below 1 means faster than real time.
Times are warm medians of three runs, including WAV decoding and enhancement
but excluding model loading and WAV writing. The upstream CPU ran out of
memory on the 10.77-second clip; no longer CPU result is reported
([upstream issue #5](https://github.com/inworld-ai/voice-isolator/issues/5)).
The 3- and 11-second golden waveforms passed at `1e-4`. On the 11-second
golden, shared scratch reduced peak dedicated VRAM from 2.93 to 1.31 GiB
without changing the output samples.

**Listen (10.77 s):** [Noisy input](https://github.com/inworld-ai/voice-isolator/blob/v1.0.0/demo/examples/sample_14.wav) ·
[Isolated voice](../assets/voice-isolator/isolated-voice.wav) ·
[Removed background](../assets/voice-isolator/removed-background.wav)

The example is LibriSpeech dev-clean utterance `2277-149896-0032` (*Sister
Carrie*, read by zinniz; LibriSpeech © 2014 Vassil Panayotov) with generated
hiss added by Inworld. The AKAS outputs are unedited 48 kHz FP32 WAVs.
[Source and attribution](https://github.com/inworld-ai/voice-isolator/blob/v1.0.0/tests/fixtures/README.md) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Archived benchmark report](https://github.com/kreasof-ai/akas/blob/3509655cbc7a2d69d909888bcb2e537e35673921/benchmarks/reports/20261120T144956Z-62830d583809/COMPARISON.md) ·
[Benchmark instructions](../../tools/baselines/README.md#voice-enhancement-demo)

## Radeon RX 6700 XT: HIP evidence

The retained HIP runs are
[voice-enhancement-demo-v1](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/report.json)
and
[voice-enhancement-golden-3s-v1](https://github.com/kreasof-ai/akas/blob/414e86843149c1c5abb4c14834d47113755899a2/benchmarks/runs/20261220095829161452-2f58e31c/report.json).
They reuse the archived golden waveform and reconstruction checks; no new timing
or cross-backend claim is made here. Fetch a run to inspect its source snapshot,
benchmark profile, program manifests, kernel evidence, and output checks:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220095829161452-2f58e31c
```
