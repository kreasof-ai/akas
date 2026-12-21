# akas speech measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used the same case-specific presets. Intelligibility, pronunciation and MOS were outside the measurement scope.

Model Zyphra/ZONOS3-Mini · q8_0 · 44,100 Hz · case-specific voices are listed in the overview.
Run [20261220095256485319-a33412f5](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/run.json) · report SHA-256 `8e3cb254eae17794662404876c8859aa3d2135f4cf25f251c71a9d723c75e735`.
Checkpoint SHA-256 `60568efc88e2f9231f4f5c061e246421f575986642d72ab9ae68f77d6cf76be4`. Projector SHA-256 `aeeb92325b4b6927bef656390b78e1246148065f947d8b59c2663557a809414d`.
Compiled program SHA-256 `e4bfda846ec7597942c9a84d73b73f7d3ac10fe70eaf92db2449f50e28e0d02e`.
Compiled codec frame capacities: 16, 32, 64, 80, 128, 160, 192, 256, 384.

| Language | Case | Tier | Status | Repeats | Wall ms | Audio s | RTF | PCM repeatable | Example | Error |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| en | en-0007 | short | ok | 2 | 557.9 | 2.733 | 0.204 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/01-01.wav) |  |
| en | en-0320 | short | ok | 2 | 556.3 | 2.733 | 0.204 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/02-01.wav) |  |
| en | en-0942 | medium | ok | 2 | 625.2 | 3.333 | 0.188 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/03-01.wav) |  |
| en | en-0030 | medium | ok | 2 | 689.4 | 4.000 | 0.172 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/04-01.wav) |  |
| en | en-0082 | long | ok | 2 | 1122.2 | 6.467 | 0.174 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/05-01.wav) |  |
| en | en-0977 | long | ok | 2 | 1117.8 | 6.267 | 0.178 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/06-01.wav) |  |
| fr | fr-0007 | short | ok | 2 | 1081.8 | 5.400 | 0.200 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/07-01.wav) |  |
| fr | fr-0320 | short | ok | 2 | 1048.1 | 5.333 | 0.197 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/08-01.wav) |  |
| fr | fr-0942 | medium | ok | 2 | 1236.1 | 7.200 | 0.172 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/09-01.wav) |  |
| fr | fr-0030 | medium | ok | 2 | 1458.2 | 8.533 | 0.171 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/10-01.wav) |  |
| fr | fr-0082 | long | ok | 2 | 1875.2 | 11.733 | 0.160 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/11-01.wav) |  |
| fr | fr-0977 | long | ok | 2 | 1892.7 | 11.867 | 0.159 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/12-01.wav) |  |
| es | es-0007 | short | ok | 2 | 563.8 | 2.733 | 0.206 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/13-01.wav) |  |
| es | es-0320 | short | ok | 2 | 686.5 | 4.067 | 0.169 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/14-01.wav) |  |
| es | es-0942 | medium | ok | 2 | 766.8 | 4.400 | 0.174 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/15-01.wav) |  |
| es | es-0030 | medium | ok | 2 | 832.7 | 5.067 | 0.164 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/16-01.wav) |  |
| es | es-0082 | long | ok | 2 | 1221.7 | 7.333 | 0.167 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/17-01.wav) |  |
| es | es-0977 | long | ok | 2 | 1530.8 | 9.400 | 0.163 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/18-01.wav) |  |
| de | de-0007 | short | ok | 2 | 666.3 | 3.800 | 0.175 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/19-01.wav) |  |
| de | de-0320 | short | ok | 2 | 647.9 | 3.467 | 0.187 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/20-01.wav) |  |
| de | de-0942 | medium | ok | 2 | 755.7 | 4.267 | 0.177 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/21-01.wav) |  |
| de | de-0030 | medium | ok | 2 | 780.0 | 4.467 | 0.175 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/22-01.wav) |  |
| de | de-0082 | long | ok | 2 | 1299.7 | 7.867 | 0.165 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/23-01.wav) |  |
| de | de-0977 | long | ok | 2 | 1275.5 | 7.733 | 0.165 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/24-01.wav) |  |
| it | it-0007 | short | ok | 2 | 630.0 | 3.200 | 0.197 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/25-01.wav) |  |
| it | it-0320 | short | ok | 2 | 787.5 | 4.533 | 0.174 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/26-01.wav) |  |
| it | it-0942 | medium | ok | 2 | 773.5 | 4.400 | 0.176 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/27-01.wav) |  |
| it | it-0030 | medium | ok | 2 | 1139.4 | 6.667 | 0.171 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/28-01.wav) |  |
| it | it-0082 | long | ok | 2 | 1283.5 | 8.133 | 0.158 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/29-01.wav) |  |
| it | it-0977 | long | ok | 2 | 1512.9 | 8.867 | 0.171 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/30-01.wav) |  |
| pt | pt-0007 | short | ok | 2 | 619.7 | 3.200 | 0.194 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/31-01.wav) |  |
| pt | pt-0320 | short | ok | 2 | 672.3 | 3.667 | 0.183 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/32-01.wav) |  |
| pt | pt-0942 | medium | ok | 2 | 800.4 | 4.400 | 0.182 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/33-01.wav) |  |
| pt | pt-0030 | medium | ok | 2 | 942.8 | 5.067 | 0.186 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/34-01.wav) |  |
| pt | pt-0082 | long | ok | 2 | 1371.8 | 8.333 | 0.165 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/35-01.wav) |  |
| pt | pt-0977 | long | ok | 2 | 1491.4 | 8.933 | 0.167 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/36-01.wav) |  |
| zh | zh-0007 | short | ok | 2 | 528.2 | 2.467 | 0.214 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/37-01.wav) |  |
| zh | zh-0320 | short | ok | 2 | 614.0 | 3.200 | 0.192 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/38-01.wav) |  |
| zh | zh-0942 | medium | ok | 2 | 620.3 | 3.333 | 0.186 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/39-01.wav) |  |
| zh | zh-0030 | medium | ok | 2 | 638.1 | 3.467 | 0.184 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/40-01.wav) |  |
| zh | zh-0082 | long | ok | 2 | 833.9 | 4.800 | 0.174 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/41-01.wav) |  |
| zh | zh-0977 | long | ok | 2 | 1007.2 | 5.400 | 0.187 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/42-01.wav) |  |
| ko | ko-0007 | short | ok | 2 | 684.1 | 3.800 | 0.180 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/43-01.wav) |  |
| ko | ko-0320 | short | ok | 2 | 776.5 | 4.400 | 0.176 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/44-01.wav) |  |
| ko | ko-0942 | medium | ok | 2 | 623.2 | 3.400 | 0.183 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/45-01.wav) |  |
| ko | ko-0030 | medium | ok | 2 | 1183.8 | 6.067 | 0.195 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/46-01.wav) |  |
| ko | ko-0082 | long | ok | 2 | 1121.6 | 6.333 | 0.177 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/47-01.wav) |  |
| ko | ko-0977 | long | ok | 2 | 1543.9 | 9.667 | 0.160 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/48-01.wav) |  |
| hi | hi-0007 | short | ok | 2 | 1166.3 | 5.600 | 0.208 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/49-01.wav) |  |
| hi | hi-0320 | short | ok | 2 | 730.5 | 4.067 | 0.180 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/50-01.wav) |  |
| hi | hi-0942 | medium | ok | 2 | 669.6 | 3.533 | 0.190 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/51-01.wav) |  |
| hi | hi-0030 | medium | ok | 2 | 864.9 | 5.067 | 0.171 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/52-01.wav) |  |
| hi | hi-0082 | long | ok | 2 | 1481.8 | 8.467 | 0.175 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/53-01.wav) |  |
| hi | hi-0977 | long | ok | 2 | 1392.9 | 7.867 | 0.177 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/54-01.wav) |  |
| te | te-0007 | short | ok | 2 | 673.6 | 3.667 | 0.184 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/55-01.wav) |  |
| te | te-0320 | short | ok | 2 | 841.2 | 4.600 | 0.183 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/56-01.wav) |  |
| te | te-0942 | medium | ok | 2 | 712.4 | 4.000 | 0.178 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/57-01.wav) |  |
| te | te-0030 | medium | ok | 2 | 1090.4 | 5.600 | 0.195 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/58-01.wav) |  |
| te | te-0082 | long | ok | 2 | 1244.8 | 7.000 | 0.178 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/59-01.wav) |  |
| te | te-0977 | long | ok | 2 | 1930.9 | 11.000 | 0.176 | yes | [WAV](https://github.com/kreasof-ai/akas/blob/e31e4dbdd81e42b07f4a201369edc5ad06f245c7/benchmarks/runs/20261220095256485319-a33412f5/audio/60-01.wav) |  |
