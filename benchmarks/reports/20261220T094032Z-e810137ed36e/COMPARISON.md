# Transcription comparison

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Warm wall time covers the request through receipt of the complete transcript over local process pipes. The timer includes WAV loading, feature extraction and greedy decoding. Model loading and context reset are outside the timer. RTF is wall seconds per second of input audio. WER and CER use case-folded NFKC text with punctuation removed. The clips are recorded speech from LibriSpeech dev-clean, validation subset, reader 1272. Both profiles are unqualified for independent full-model accuracy.

| Case | Duration band | Audio s | AKAS wall ms | llama.cpp wall ms | llama.cpp / AKAS | Exact transcript match |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1272-135031-0009 | short | 1.9 | 42.5 | 56.6 | 1.332 | yes |
| 1272-128104-0014 | short | 2.2 | 52.3 | 66.2 | 1.265 | yes |
| 1272-135031-0004 | short | 4.2 | 66.3 | 84.5 | 1.275 | yes |
| 1272-128104-0005 | medium | 9.0 | 117.1 | 131.6 | 1.124 | yes |
| 1272-135031-0000 | medium | 10.9 | 139.7 | 171.1 | 1.224 | yes |
| 1272-128104-0002 | medium | 12.5 | 147.6 | 177.3 | 1.201 | yes |
| 1272-128104-0011 | long | 15.1 | 181.4 | 201.0 | 1.108 | yes |
| 1272-128104-0009 | long | 18.3 | 218.1 | 243.5 | 1.116 | yes |
| 1272-128104-0004 | long | 29.4 | 367.2 | 377.5 | 1.028 | yes |

Band medians use clips completed deterministically by both runtimes. Ratios are geometric means of the paired per-clip ratios.

| Duration band | Completed clips | Audio s | AKAS wall ms | llama.cpp wall ms | llama.cpp / AKAS |
| --- | ---: | --- | ---: | ---: | ---: |
| short | 3/3 | 1.91–4.22 | 52.3 | 66.2 | 1.3 |
| medium | 3/3 | 9.01–12.48 | 139.7 | 171.1 | 1.2 |
| long | 3/3 | 15.12–29.40 | 218.1 | 243.5 | 1.1 |

Geometric mean wall-time ratio across 9 matched clips is 1.182×.
