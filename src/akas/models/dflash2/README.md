# DFlash2 (LFM3, HIP)

DFlash2 is an external speculative head: a five-layer block-diffusion drafter
proposes 15 tokens from one verified anchor, then the target verifies the
16-token chain. This package targets the GGUF layout published by
`LiquidAI/LFM3-1.7B-DFlash2-GGUF` and executes its DFlash2-specific primitives
through the native HIP provider.

The HIP graph includes both DFlash2-specific pieces:

- two-tap block-local dynamic convolution around every attention and FFN block;
- top-16 candidate extraction and the predecessor/successor selector that picks
  one chain through the candidate lattice.

Token embeddings and the vocabulary head are borrowed from the target, matching
the GGUF checkpoint. The target must be compiled with auxiliary hidden features
for layers `(2, 6, 10, 18, 22)` and a 16-token `verify` phase.
`exact_multirow=True` selects the HIP Q4 multi-row GEMV for verification;
it preserves the one-row decode accumulation order instead of the generic
multi-row GEMM's rounded operands.

## Compile and run

The target and draft contexts must have the same capacity. The published draft
is limited to a 128,000-token context.

```python
from akas.compilation import compile_checkpoint
from akas.compilation.tuning import SearchSettings
from akas.models.dflash2 import DFlash2Draft
from akas.models.lfm3 import LFM3, LFM3Checkpoint

target_checkpoint = "build/checkpoints/lfm3-1.7b/q4_0.gguf"
auxiliary = (2, 6, 10, 18, 22)
compile_checkpoint(
    LFM3,
    target_checkpoint,
    "build/lfm3-dflash2/target",
    checkpoint_options={"tokenizer": False},
    geometries=[
        (1, 1),
        (1, 512),
        (1, 16, "verify"),
        (1, 16, "verify_tree"),
    ],
    max_requests=1,
    max_context=128000,
    model_options={
        "auxiliary_layers": auxiliary,
        "prefill_chunk": 512,
        "exact_multirow": True,
        "tree_verify": True,
    },
    provider="hip",
    search=True,
    search_settings=SearchSettings(cover_implementations=True),
)

loaded = LFM3Checkpoint(target_checkpoint, tokenizer=False)
compile_checkpoint(
    DFlash2Draft,
    "build/checkpoints/lfm3-dflash2/q4_0.gguf",
    "build/lfm3-dflash2/draft",
    checkpoint_options={"target": loaded},
    geometries=[
        (1, 1, "context"),
        (1, 512, "context"),
        (1, 16, "context"),
        (1, 16, "proposal"),
    ],
    max_requests=1,
    max_context=128000,
    provider="hip",
    search=True,
    search_settings=SearchSettings(cover_implementations=True),
)
```

Open the compiled target first, then `load(target, checkpoint=..., bundle=...)`
from this package, and wrap it with `SpeculativeDecoder(window=16,
capture=False)`. The draft borrows target allocations, so close the proposer
before the target.

For long contexts, the draft proposal can restrict its K/V reads to a local
window without changing target verification. Set `attention_window=1024` in
`DFlash2Draft` model options; the target still verifies every proposed token
against its full-context state, so the output remains target-greedy. The window
trades draft acceptance for proposal latency and should be measured on the
workload. The adaptive decoder also skips proposals when recent accepted work
cannot cover the measured draft and verification cost; after sustained
near-zero acceptance it stays on exact target-only decoding.

The target has both a chain `verify` phase (for short remaining request budgets)
and a `verify_tree` phase. Tree proposals use the DFlash2 lattice to build a
best-first 15-node candidate tree; the target verifies it with ancestor-masked
attention and convolution, then commits only the accepted root-to-node path.
Keep both target phases compiled: the decoder falls back to chain verification
when a request has fewer than 16 tokens of verification budget.

Do not report a speedup until the full HIP target and drafter pass operation,
workload and full-model qualification on the exact measured binaries.
