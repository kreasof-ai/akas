# Nanbeige

Experimental Nanbeige 4.3 dense looped text support. The declaration reads the
official GGUF bytes directly; it does not repack or expand the quantized
matrices. Each physical layer is reused for every loop, while every logical
layer owns an independent KV cache index, matching the llama.cpp Nanbeige
graph.

- Source: `Nanbeige/Nanbeige4.3-3B-GGUF`, architecture `nanbeige`.
- Geometry: 22 physical layers, two loops, 48 query heads, 8 KV heads,
  128-channel heads, 10752-wide SwiGLU, 166144-token vocabulary.
- KV cache: the `fp8` storage path uses signed Q8 values with one FP32 scale per
  128-channel block (one byte per value), plus packed FP32 scale metadata. FP16
  is available for short-context qualification.
- Status: experimental. It is not serving-qualified and is not registered as
  a canonical baseline. The short-context decode path is fused (Q/K/V
  projection, in-place rotary, and cache write); prefill keeps separate
  projections. The performance targets in the Nanbeige campaign have not yet
  been demonstrated.

## Checkpoint

`NanbeigeCheckpoint` accepts the official `Nanbeige4.3-3B-Q4_K_M.gguf` file.
The 44 logical KV caches make FP16 impractical at long context, so benchmark
runs use FP8 or another quantized cache and report the cache precision.