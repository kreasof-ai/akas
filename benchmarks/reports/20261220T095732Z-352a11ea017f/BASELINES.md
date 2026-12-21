# llama speech measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used one fixed voice for all languages. Intelligibility, pronunciation and MOS were outside the measurement scope.

Model Zyphra/ZONOS3-Mini · q8_0 · 44,100 Hz · voice `Savannah_en-American_F_1`.
Run [20261117043536429908-97bbd54d](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117043536429908-97bbd54d/run.json) · report SHA-256 `f2e4869f153a6a007ccd5f339d348dfbdae929092e678a12c44081848d40864a`.
Checkpoint SHA-256 `60568efc88e2f9231f4f5c061e246421f575986642d72ab9ae68f77d6cf76be4`. Projector SHA-256 `aeeb92325b4b6927bef656390b78e1246148065f947d8b59c2663557a809414d`.
Runtime version `version: 1.0.0-dev (build 12424, commit 7ae3c6b23) built with Clang 20.1.8 for Windows x86_64`.

| Language | Case | Tier | Status | Repeats | Wall ms | Audio s | RTF | PCM repeatable | Example | Error |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| en | hello | — | ok | 3 | 554.6 | 0.933 | 0.594 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117043536429908-97bbd54d/audio/01-01.wav) |  |
| en | lighthouse | — | ok | 3 | 1319.3 | 3.600 | 0.366 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117043536429908-97bbd54d/audio/02-01.wav) |  |
