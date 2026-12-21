# AKAS enhancement measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Warm wall time covers WAV decoding and complete offline enhancement. Model loading and WAV writing are excluded. RTF is wall seconds per input audio second. These public Inworld demo/golden clips are not the private VIBE evaluation set. Golden error is against the independent training-reference output; other errors are against the upstream CPU runtime. Operation and golden checks are not an independent VIBE quality evaluation. The upstream CPU comparison covers only cases completed and validated by both runtimes.

Run [20261220093945450693-ea1278e6](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/run.json). Report SHA-256 `7273bbfd63f22c54e1b4c3381712c010be8edb7a21f624e02a9d1a4a63f0f0c9`.
Model Inworld Voice Isolator v1 (offline). Source checkpoint `f32`. Execution storage `float32`.
Checkpoint SHA-256 `647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53`. Each clip has 1 warmup and 3 measured requests.
Compiled program SHA-256 `ddd491331f255fe65e19c2090b268e91f5ccfe93117cb8a5e29b6f37456ec673`.

| Case | Audio s | Wall s | RTF | Deterministic | Golden max abs | Upstream RMS | Repeats |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| golden-3s | 3.000 | 0.410 | 0.137 | yes | 2.980e-07 | 3.906e-08 | 3 |
| demo-hiss-10s | 10.770 | 2.759 | 0.256 | yes | — | — | 3 |
| demo-noisy-24s | 24.729 | 5.519 | 0.223 | yes | — | — | 3 |

## Retained audio (first measured repeat)

- `golden-3s`: [voice](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/audio/01-02-voice.wav) · [background](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/audio/01-02-background.wav)
- `demo-hiss-10s`: [voice](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/audio/02-02-voice.wav) · [background](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/audio/02-02-background.wav)
- `demo-noisy-24s`: [voice](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/audio/03-02-voice.wav) · [background](https://github.com/kreasof-ai/akas/blob/3a0971876be4d24d5f08018300587d9afc355ed6/benchmarks/runs/20261220093945450693-ea1278e6/audio/03-02-background.wav)
