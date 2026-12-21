# Transcription comparison

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Warm wall time covers the request through receipt of the complete transcript over local process pipes. The timer includes WAV loading, feature extraction and greedy decoding. Model loading and context reset are outside the timer. RTF is wall seconds per second of input audio. WER and CER use case-folded NFKC text with punctuation removed. The demonstration uses synthesized speech. Both profiles are unqualified for independent full-model accuracy.

| Case | AKAS wall ms | llama.cpp wall ms | llama.cpp / AKAS | Exact transcript match |
| --- | ---: | ---: | ---: | --- |
| en-0942 | 60.6 | 78.9 | 1.303 | yes |
| id-0942 | 72.9 | 85.5 | 1.173 | yes |
| ja-0942 | 72.9 | 93.3 | 1.280 | yes |

Geometric mean wall-time ratio across 3 matched clips is 1.251×.
