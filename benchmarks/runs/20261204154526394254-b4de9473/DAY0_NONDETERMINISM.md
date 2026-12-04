# Day-0 vLLM nondeterminism evidence

Three repetitions of the canonical P2048/TG128 greedy workload on `vllm/vllm-openai:qwen4` produced different token IDs for batches 4, 16, 64 and 256. Batch 1 was deterministic. This run is retained as evidence for the caveat on the one-repetition vLLM timing baseline `20261204160411286804-005c5762`.
