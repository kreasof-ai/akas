# AKAS transcription measurements

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Warm wall time covers the request through receipt of the complete transcript over local process pipes. The timer includes WAV loading, feature extraction and greedy decoding. Model loading and context reset are outside the timer. RTF is wall seconds per second of input audio. WER and CER use case-folded NFKC text with punctuation removed. The demonstration uses synthesized speech. Both profiles are unqualified for independent full-model accuracy.

Run [20261220095819378608-2b5a2f3c](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095819378608-2b5a2f3c/run.json). Report SHA-256 `2ea73d8c0859a351f2bd27617a879cebf9a4f00c960e6a950c1f92656fd9ddec`.
Model Qwen3 ASR (Rumble-2-Flash). Format `q8_0`. Context 512 tokens.
Decoder SHA-256 `600821d04cd1a7caa42f4622f6ac42b84e6db00f73196ed73493d06c221886bc`. Projector SHA-256 `97116d3656cbe4912ac9aee43eb4a887832121e2a2c07c5ee61617052bdd30f8`.
Each clip has 1 warmup and 3 measured requests.
Compiled program SHA-256 `bbab70e2744a3e62303982b7fbf46a1a137cd83d81821cc3ef2402296691bc88`.

| Case | Status | Wall ms | Audio s | RTF | Error rate | Transcript |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| en-0942 | ok | 60.6 | 3.4 | 0.018 | WER 0.0% | The major religion in Moldova is Orthodox Christian. |
| id-0942 | ok | 72.9 | 4.3 | 0.017 | WER 0.0% | Agama utama di Moldova adalah Kristen Ortodoks. |
| ja-0942 | ok | 72.9 | 4.7 | 0.016 | CER 10.0% | モルドバの主な宗教は聖徒派キリスト教です。 |
