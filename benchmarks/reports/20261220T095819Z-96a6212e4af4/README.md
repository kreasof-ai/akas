# Qwen3 ASR benchmark

[Overview](README.md) · [Comparison](COMPARISON.md) · [AKAS](AKAS.md) · [Baselines](BASELINES.md) · [Measurements](measurements.csv)

Workload `asr-demo-v1` uses 3 fixed clips. Protocol `warm-asr-request-v1`.

Warm wall time covers the request through receipt of the complete transcript over local process pipes. The timer includes WAV loading, feature extraction and greedy decoding. Model loading and context reset are outside the timer. RTF is wall seconds per second of input audio. WER and CER use case-folded NFKC text with punctuation removed. The demonstration uses synthesized speech. Both profiles are unqualified for independent full-model accuracy.

| Runtime | GPU | Complete and deterministic cases | Run |
| --- | --- | ---: | --- |
| AKAS (hip) | AMD Radeon RX 6700 XT | 3/3 | [20261220095819378608-2b5a2f3c](https://github.com/kreasof-ai/akas/blob/ad0cbb197a4d45d4ef6e01016606f65330ca2872/benchmarks/runs/20261220095819378608-2b5a2f3c/run.json) |
| llama.cpp (vulkan) | AMD Radeon RX 6700 XT (12272 MiB, 11474 MiB free) | 3/3 | [20261120053940317821-2b110105](https://github.com/kreasof-ai/akas/blob/adccae56076a078b2e9b6acf3eb62ddc75f90e4b/benchmarks/runs/20261120053940317821-2b110105/run.json) |
