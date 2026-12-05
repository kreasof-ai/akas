# Qwen4-35B-A3B

`from akas.models.qwen4 import Qwen4MoE` selects the text branch of the
official Qwen4-35B-A3B FP8 checkpoint. The reader validates the hybrid GDN/QSA
layout, routed-expert block-FP8 scales, and the 128-shard n-gram embedding
before any device allocation.

## Supported contract

- 40 decoder layers in the `3 × Gated DeltaNet + 1 × QSA` cadence.
- Four-stream hyper-connections around attention and MoE blocks, including the
  layer-2 per-layer n-gram embedding (PLE).
- QSA indexer compression (ratio 4), 2,048-token budget, and sparse attention
  for decode beyond the budget.
- Native FP8 routed experts with exact BF16 block scales; BF16 projections,
  shared experts, embeddings, and LM head.
- Text-only AR prefill/decode. Vision, MTP, and the multimodal wrapper are not
  part of this declaration.

The PLE table stays FP8 on device and is dequantized only for gathered rows.
The reader combines its 128 shards into one logical `[160003584, 128]` table,
so the 19 GiB table is not expanded to BF16.

For each attention/MLP hyper-connection, the low-rank down projection and the
four injection rows are packed into one zero-padded 32-row GEMM. This avoids a
separate four-column tensor-core projection; consumers read the down and
injection slices directly from the fused output.

## Compilation

```python
from akas.models.qwen4 import Qwen4MoE
from akas.compilation import compile_checkpoint

compile_checkpoint(
    Qwen4MoE,
    "build/checkpoints/qwen4-35b-a3b-fp8",
    "build/qwen4-35b-a3b-fp8/program",
    geometries=[
        (1, 2048),
        (4, 2048),
        (1, 1),
        (4, 1),
        (16, 1),
        (32, 1),
        (64, 1),
        (256, 1),
    ],
    max_requests=256,
    max_context=2176,
    provider="cuda",
    target="sm_120",
)
```

Prefill uses dense attention when the compiled context is at most 2,176
tokens, where QSA's 2,048-token budget covers every complete group for the
canonical 2,048-token prompt. Longer compiled contexts select the sparse
prefill path automatically; the `sparse_prefill=True` option forces it.

CUDA accepts `model_options={"fused_experts": True}` to fuse the routed FP8
gate/up products, BF16 SwiGLU, and down-input quantization. With fused experts,
`packed_experts=True` stages prefill activations in expert order so both
products read contiguous FP8 tiles.

The `policy={"gdn": {"chunk_size": 32}}` prefill path uses a blocked tensor-core
scan based on FlashQLA's SM120 factorization. Recurrent state defaults to FP32;
`model_options={"gdn_state_dtype": "bfloat16"}` selects lower-bandwidth storage
and changes numerical rounding across decode steps.

`policy={"qwen4": {"fuse_hyper": True}}` can fuse an up projection with its
sigmoid mix and a residual update with the following grouped RMS normalization.
Both fusions retain the BF16 buffer boundaries in the arithmetic.

## Validation

Operation-level references live in `akas.ops.qwen4.validation`. Full-model
qualification requires greedy token agreement against the day-0 vLLM and
SGLang runtimes on the canonical C1/4/16/64/256, P2048, TG128 workload.
