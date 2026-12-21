# Speech benchmark report

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Workload `speech-english-v1` covers **1 languages**, **18 utterances** and 3 measured requests per utterance after 1 warmup.

Protocol `client-speech-pcm-v1`. UTC 2026-12-20T09:56:12.661610Z to 2026-12-20T09:57:28.736644Z.

Timings cover one warm localhost request through receipt of complete PCM16. Wall time and real-time factor (RTF, wall time divided by audio duration) are per-utterance medians. Comparison ratios use geometric means of matched successful utterances. Pass counts cover request completion, format and non-silent audio. AKAS also reports end of speech. WAV byte determinism is assessed within each runtime. Both runtimes used one fixed voice for all languages. Intelligibility, pronunciation and MOS were outside the measurement scope.

| Runtime | Device | Successful cases | Deterministic cases | Run |
| --- | --- | ---: | ---: | --- |
| akas (hip) | AMD Radeon RX 6700 XT | 18/18 | 18/18 | [20261220095612661610-c76d724c](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095612661610-c76d724c/run.json) |
| llama (vulkan) | AMD Radeon RX 6700 XT (12272 MiB, 11474 MiB free) | 18/18 | 18/18 | [20261117054849877205-93674201](https://github.com/kreasof-ai/akas/blob/29a2780fc14067ed944d70544a0352369a16b1d7/benchmarks/runs/20261117054849877205-93674201/run.json) |
