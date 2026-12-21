# akas speech measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used one fixed voice for all languages. Intelligibility, pronunciation and MOS were outside the measurement scope.

Model Zyphra/ZONOS3-Mini · q8_0 · 44,100 Hz · voice `Savannah_en-American_F_1`.
Run [20261220095732696163-4e6034f6](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095732696163-4e6034f6/run.json) · report SHA-256 `02d293ab8d90a4087a3546ae8a92ed9563006b006f0b4e3b3bf9f1396dd67bb2`.
Checkpoint SHA-256 `60568efc88e2f9231f4f5c061e246421f575986642d72ab9ae68f77d6cf76be4`. Projector SHA-256 `aeeb92325b4b6927bef656390b78e1246148065f947d8b59c2663557a809414d`.
Compiled program SHA-256 `e4bfda846ec7597942c9a84d73b73f7d3ac10fe70eaf92db2449f50e28e0d02e`.
Compiled codec frame capacities: 16, 32, 64, 80, 128, 160, 192, 256, 384.

| Language | Case | Tier | Status | Repeats | Wall ms | Audio s | RTF | PCM repeatable | Example | Error |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| en | hello | — | ok | 3 | 359.1 | 1.067 | 0.337 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095732696163-4e6034f6/audio/01-01.wav) |  |
| en | lighthouse | — | ok | 3 | 767.2 | 3.933 | 0.195 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095732696163-4e6034f6/audio/02-01.wav) |  |
