# Offline enhancement comparison

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Warm wall time covers WAV decoding and complete offline enhancement. Model loading and WAV writing are excluded. RTF is wall seconds per input audio second. These public Inworld demo/golden clips are not the private VIBE evaluation set. Golden error is against the independent training-reference output; other errors are against the upstream CPU runtime. Operation and golden checks are not an independent VIBE quality evaluation. The upstream CPU comparison covers only cases completed and validated by both runtimes.


| Case | Audio s | Upstream wall s | AKAS wall s | Wall speedup | Upstream RTF | AKAS RTF | Golden parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| golden-3s | 3.000 | 10.154 | 0.410 | 24.773× | 3.385 | 0.137 | yes |
