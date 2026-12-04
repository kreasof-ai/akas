# Day-0 vLLM nondeterminism caveat

The separate 3-repeat run `20261204154526394254-b4de9473` observed different greedy token IDs across repetitions for batches 4, 16, 64 and 256. Batch 1 matched. The one-repetition timing payload in this directory is published for performance comparison only; it is not a determinism qualification.
