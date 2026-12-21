# llama speech measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used one fixed voice for all languages. Intelligibility, pronunciation and MOS were outside the measurement scope.

Model Zyphra/ZONOS3-Mini · q8_0 · 44,100 Hz · voice `Savannah_en-American_F_1`.
Run [20261117054849877205-93674201](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/run.json) · report SHA-256 `8961166afe90c317e6e84f959ab8b02b24fd3182f4b774c57370393378477bf4`.
Checkpoint SHA-256 `60568efc88e2f9231f4f5c061e246421f575986642d72ab9ae68f77d6cf76be4`. Projector SHA-256 `aeeb92325b4b6927bef656390b78e1246148065f947d8b59c2663557a809414d`.
Runtime version `version: 1.0.0-dev (build 12424, commit 7ae3c6b23) built with Clang 20.1.8 for Windows x86_64`.

| Language | Case | Tier | Status | Repeats | Wall ms | Audio s | RTF | PCM repeatable | Example | Error |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| en | hello | short | ok | 3 | 603.3 | 0.933 | 0.646 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/01-01.wav) |  |
| en | question | short | ok | 3 | 598.9 | 0.933 | 0.642 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/02-01.wav) |  |
| en | warning | short | ok | 3 | 667.2 | 1.067 | 0.626 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/03-01.wav) |  |
| en | numbers | short | ok | 3 | 1014.3 | 2.467 | 0.411 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/04-01.wav) |  |
| en | reply | short | ok | 3 | 746.6 | 1.533 | 0.487 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/05-01.wav) |  |
| en | time | short | ok | 3 | 752.4 | 1.467 | 0.513 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/06-01.wav) |  |
| en | lighthouse | medium | ok | 3 | 1320.1 | 3.600 | 0.367 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/07-01.wav) |  |
| en | directions | medium | ok | 3 | 1345.6 | 3.600 | 0.374 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/08-01.wav) |  |
| en | announcement | medium | ok | 3 | 1654.8 | 4.533 | 0.365 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/09-01.wav) |  |
| en | names | medium | ok | 3 | 1682.6 | 4.933 | 0.341 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/10-01.wav) |  |
| en | dialogue | medium | ok | 3 | 1314.5 | 3.600 | 0.365 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/11-01.wav) |  |
| en | technical | medium | ok | 3 | 1617.4 | 4.533 | 0.357 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/12-01.wav) |  |
| en | story | long | ok | 3 | 3029.2 | 9.467 | 0.320 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/13-01.wav) |  |
| en | instructions | long | ok | 3 | 2600.5 | 7.600 | 0.342 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/14-01.wav) |  |
| en | conversation | long | ok | 3 | 2466.3 | 7.533 | 0.327 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/15-01.wav) |  |
| en | explanation | long | ok | 3 | 2822.5 | 8.867 | 0.318 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/16-01.wav) |  |
| en | announcement-long | long | ok | 3 | 3313.6 | 10.600 | 0.313 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/17-01.wav) |  |
| en | recipe | long | ok | 3 | 2632.4 | 8.200 | 0.321 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/audio/18-01.wav) |  |
