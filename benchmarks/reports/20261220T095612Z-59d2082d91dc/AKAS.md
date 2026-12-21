# akas speech measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used one fixed voice for all languages. Intelligibility, pronunciation and MOS were outside the measurement scope.

Model Zyphra/ZONOS3-Mini · q8_0 · 44,100 Hz · voice `Savannah_en-American_F_1`.
Run [20261220095612661610-c76d724c](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/run.json) · report SHA-256 `a7891425e9b84ecb0ad481fee16b5be40b937d7ba78fcf9b2ed42cb58cc856d8`.
Checkpoint SHA-256 `60568efc88e2f9231f4f5c061e246421f575986642d72ab9ae68f77d6cf76be4`. Projector SHA-256 `aeeb92325b4b6927bef656390b78e1246148065f947d8b59c2663557a809414d`.
Compiled program SHA-256 `e4bfda846ec7597942c9a84d73b73f7d3ac10fe70eaf92db2449f50e28e0d02e`.
Compiled codec frame capacities: 16, 32, 64, 80, 128, 160, 192, 256, 384.

| Language | Case | Tier | Status | Repeats | Wall ms | Audio s | RTF | PCM repeatable | Example | Error |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| en | hello | short | ok | 3 | 343.0 | 1.067 | 0.322 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/01-01.wav) |  |
| en | question | short | ok | 3 | 245.4 | 0.867 | 0.283 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/02-01.wav) |  |
| en | warning | short | ok | 3 | 333.3 | 1.067 | 0.313 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/03-01.wav) |  |
| en | numbers | short | ok | 3 | 527.5 | 2.467 | 0.214 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/04-01.wav) |  |
| en | reply | short | ok | 3 | 411.5 | 1.733 | 0.237 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/05-01.wav) |  |
| en | time | short | ok | 3 | 386.4 | 1.533 | 0.252 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/06-01.wav) |  |
| en | lighthouse | medium | ok | 3 | 673.0 | 3.933 | 0.171 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/07-01.wav) |  |
| en | directions | medium | ok | 3 | 669.2 | 3.867 | 0.173 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/08-01.wav) |  |
| en | announcement | medium | ok | 3 | 865.5 | 4.933 | 0.175 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/09-01.wav) |  |
| en | names | medium | ok | 3 | 856.1 | 5.067 | 0.169 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/10-01.wav) |  |
| en | dialogue | medium | ok | 3 | 765.9 | 4.200 | 0.182 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/11-01.wav) |  |
| en | technical | medium | ok | 3 | 759.4 | 4.267 | 0.178 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/12-01.wav) |  |
| en | story | long | ok | 3 | 1536.5 | 9.667 | 0.159 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/13-01.wav) |  |
| en | instructions | long | ok | 3 | 1270.0 | 8.000 | 0.159 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/14-01.wav) |  |
| en | conversation | long | ok | 3 | 1466.1 | 8.667 | 0.169 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/15-01.wav) |  |
| en | explanation | long | ok | 3 | 1546.0 | 9.333 | 0.166 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/16-01.wav) |  |
| en | announcement-long | long | ok | 3 | 1891.5 | 11.400 | 0.166 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/17-01.wav) |  |
| en | recipe | long | ok | 3 | 1414.0 | 8.333 | 0.170 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/audio/18-01.wav) |  |
