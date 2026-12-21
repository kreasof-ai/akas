# llama.cpp transcription measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Warm wall time covers the request through receipt of the complete transcript over local process pipes. The timer includes WAV loading, feature extraction and greedy decoding. Model loading and context reset are outside the timer. RTF is wall seconds per second of input audio. WER and CER use case-folded NFKC text with punctuation removed. The demonstration uses synthesized speech. Both profiles are unqualified for independent full-model accuracy.

Run [20261120053940317821-2b110105](https://github.com/kreasof-ai/akas/blob/adccae56076a078b2e9b6acf3eb62ddc75f90e4b/benchmarks/runs/20261120053940317821-2b110105/run.json). Report SHA-256 `8b9332f86b567428bf57ef56a756db057f83423e1b69cc765fa2c4a225ae28ab`.
Model Qwen3 ASR (Rumble-2-Flash). Format `q8_0`. Context 512 tokens.
Decoder SHA-256 `600821d04cd1a7caa42f4622f6ac42b84e6db00f73196ed73493d06c221886bc`. Projector SHA-256 `97116d3656cbe4912ac9aee43eb4a887832121e2a2c07c5ee61617052bdd30f8`.
Each clip has 1 warmup and 3 measured requests.
Runtime `version: 1.0.0-dev (build 12521, commit 6f311d7ad) built with Clang 20.1.8 for Windows x86_64`.

| Case | Status | Wall ms | Audio s | RTF | Error rate | Transcript |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| en-0942 | ok | 78.9 | 3.4 | 0.023 | WER 0.0% | The major religion in Moldova is Orthodox Christian. |
| id-0942 | ok | 85.5 | 4.3 | 0.020 | WER 0.0% | Agama utama di Moldova adalah Kristen Ortodoks. |
| ja-0942 | ok | 93.3 | 4.7 | 0.020 | CER 10.0% | モルドバの主な宗教は聖徒派キリスト教です。 |
