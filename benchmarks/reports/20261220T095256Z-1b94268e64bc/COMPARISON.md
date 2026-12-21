# Speech benchmark comparison

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used the same case-specific presets. Intelligibility, pronunciation and MOS were outside the measurement scope.

| Language | Cases | AKAS passed | Baseline passed | Paired | Wall wins | Wall speedup | Audio throughput speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English (`en`) | 6 | 6 | 6 | 6 | 6 | 2.001× | 2.075× |
| French (`fr`) | 6 | 6 | 6 | 6 | 6 | 1.856× | 1.907× |
| Spanish (`es`) | 6 | 6 | 6 | 6 | 6 | 1.949× | 2.009× |
| German (`de`) | 6 | 6 | 6 | 6 | 6 | 2.132× | 2.074× |
| Italian (`it`) | 6 | 6 | 6 | 6 | 6 | 1.961× | 1.989× |
| Portuguese (`pt`) | 6 | 6 | 6 | 6 | 6 | 1.953× | 1.960× |
| Mandarin Chinese (`zh`) | 6 | 6 | 6 | 6 | 6 | 1.958× | 1.942× |
| Korean (`ko`) | 6 | 6 | 6 | 6 | 5 | 1.620× | 2.124× |
| Hindi (`hi`) | 6 | 6 | 6 | 6 | 6 | 1.899× | 1.912× |
| Telugu (`te`) | 6 | 6 | 6 | 6 | 6 | 1.862× | 1.887× |
| **All languages** | 60 | 60 | 60 | 60 | 59 | 1.915× | 1.986× |
