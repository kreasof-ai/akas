# Qwen3 ASR transcription on AMD Radeon RX 6700 XT

[All showcases](README.md)

**Qwen3 ASR (Rumble-2-Flash)† · Q8_0 decoder and Q8_0 audio projector · Vulkan**

The [November 20, 2026 benchmark](https://github.com/kreasof-ai/akas/blob/415ff7dc9f59135e1fe0eb7674290b2a3fdeb94b/benchmarks/reports/20261120T084341Z-00a86639c319/COMPARISON.md)
compares AKAS WebGPU/Vulkan with llama.cpp b12521 Vulkan on nine English
LibriSpeech dev-clean clips from reader 1272. Both runtimes use a 512-token
context and greedy decoding. Each clip has three measured requests after one
warmup.

![Qwen3 ASR request latency and real-time factor by duration tier on the RX 6700 XT, comparing AKAS WebGPU, AKAS HIP, and llama.cpp Vulkan.](../assets/qwen3-asr/latency.svg)

<details>
<summary>Warm request latency for all nine clips</summary>

| Input tier | Audio s | AKAS WebGPU wall ms | AKAS HIP wall ms | HIP speed | llama.cpp Vulkan wall ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1.910 | 47.0 | 42.5 | 1.1071× | 56.6 |
| Short | 2.245 | 60.9 | 52.3 | 1.1646× | 66.2 |
| Short | 4.225 | 85.1 | 66.3 | 1.2850× | 84.5 |
| Medium | 9.010 | 157.6 | 117.1 | 1.3459× | 131.6 |
| Medium | 10.885 | 189.8 | 139.7 | 1.3581× | 171.1 |
| Medium | 12.485 | 202.7 | 147.6 | 1.3728× | 177.3 |
| Long | 15.115 | 264.6 | 181.4 | 1.4582× | 201.0 |
| Long | 18.290 | 296.8 | 218.1 | 1.3612× | 243.5 |
| Long | 29.400 | 502.3 | 367.2 | 1.3679× | 377.5 |

</details>

The WebGPU and HIP values are from retained runs
[20261120084403565085-66583b4d](https://github.com/kreasof-ai/akas/blob/29bc2bcf9e670cdd9ddb3f988bdf7626ebbd6cc8/benchmarks/runs/20261120084403565085-66583b4d/report.json)
and
[20261220094032543957-4508f978](https://github.com/kreasof-ai/akas/blob/9fde97ef82bded371773781efdef583c65021057/benchmarks/runs/20261220094032543957-4508f978/report.json),
respectively. HIP completes every clip faster; the smallest margin is 1.1071×
and the geometric mean is 1.3091×. The separate `asr-demo-v1` HIP run
[20261220095819378608-2b5a2f3c](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095819378608-2b5a2f3c/report.json)
also exceeds WebGPU on all three clips (minimum 1.1698×).

AKAS WebGPU finished the two shortest clips sooner. The 4.225-second clip was
within 0.6 ms, and llama.cpp Vulkan led on all six medium and long clips. All
nine transcripts matched exactly. HIP is faster than WebGPU on every clip.

The plots show tier medians and interquartile ranges across the clip medians.
RTF is wall seconds per second of input audio. Timings include WAV loading,
feature extraction, and decoding through receipt of the complete transcript.
Model loading and context reset are outside the measured interval. † Both
profiles remain unqualified for independent full-model accuracy.

Regenerate the plot from the archived report:

```sh
web=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261120084403565085-66583b4d)
hip=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220094032543957-4508f978)
llama=$(uv run --no-sync python -m tools.benchmark_archive fetch runs 20261120071231701250-5ba2ac25)
uv run --no-sync python -m tools.plot_comparison \
  --webgpu-run "$web" --hip-run "$hip" --llama-run "$llama" \
  --out docs/assets/qwen3-asr/latency.svg
```

## Radeon RX 6700 XT: HIP evidence

The retained HIP runs are
[asr-length-v1](https://github.com/kreasof-ai/akas/blob/9fde97ef82bded371773781efdef583c65021057/benchmarks/runs/20261220094032543957-4508f978/report.json)
and
[asr-demo-v1](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095819378608-2b5a2f3c/report.json).
They reuse the archived references and exact transcript checks; no new timing or
cross-backend claim is made here. Fetch a run to inspect its source snapshot,
benchmark profile, program manifests, kernel evidence, and raw request samples:

```sh
uv run --no-sync python -m tools.benchmark_archive fetch runs 20261220094032543957-4508f978
```

HIP's timing and transcript checks do not by themselves establish independent full-model
accuracy.
