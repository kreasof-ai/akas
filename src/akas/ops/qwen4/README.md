# Qwen4 hybrid operations

## Purpose

Qwen4 combines four-stream hyper-connections, per-layer n-gram embeddings (PLE),
and Qwen Sparse Attention (QSA). These kernels implement the pieces that do not
exist in the Qwen3.5 GDN/MoE path while leaving the proven expert, projection and
recurrent operations shared.

## Backend choice

**Recommendation: CUDA-only initially.** The model is being qualified on NVIDIA
Blackwell. The kernels use the same functional `@kernel` boundary and are
independent host references; WebGPU remains unregistered until the model is
validated there.

## Current code

| File | Responsibility |
| --- | --- |
| `__init__.py` | Package boundary. |
| `definition.py` | Output ABIs and CUDA registration inventory. |
| `kernel.py` | Shared TileLang computations for hyper mixing, PLE and QSA. |
| `cuda.py` | Hyper-connection projection and residual fusions, CTA-parallel PLE gating, warp-resident GDN scan, and parallel QSA scoring, selection, and split attention. |
| `webgpu.py` | Empty WebGPU inventory until support is qualified. |
| `hip.py` | Empty HIP inventory until support is qualified. |
| `validation.py` | Independent host references for every operation. |

## Validation

QSA scores each compressed key by summing the positive query-head dot products.
The CUDA selector keeps the highest-scoring complete groups, emits them in
context order, and appends the causal tail. Sparse decode splits the KV scan
across CTAs at small batches and merges its softmax statistics before gating.

Operation cases cover grouped normalization, hyper-connection mixing/injection,
n-gram hashing and FP8 embedding gather, PLE gating and dilated convolution,
QSA index compression/selection, and sparse attention. Model-level qualification
uses full greedy token agreement against the day-0 vLLM and SGLang runtimes.

Return to the [operation index](../README.md).
