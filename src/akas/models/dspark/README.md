<!-- DSPARK-EXPERIMENTAL: unqualified speculative work; see DSPARK_EXPERIMENTAL.md. -->

# DSpark draft model

DSpark is a sidecar paired with a target model. It has its own weights and KV cache,
and borrows the target embedding and vocabulary projection. The GGUF reader checks
the sidecar geometry and target hidden-state indices before allocating device memory.

| File | Responsibility |
| --- | --- |
| `model.py` | Compose context injection and proposal phases through ordinary operations |
| `config.py` | Validate draft geometry and target feature order |
| `weights.py` | Read native draft weights and borrow target weight views |
| `proposer.py` | Consume target features, propose blocks and refresh accepted context |
| `__init__.py` | Export the draft declaration and proposer |

`DSparkDraft.compose(..., phase="context")` projects concatenated target features,
normalizes them, and injects keys/values into each draft layer. The feature input
contains one chunk, rather than a complete prompt history.

`phase="proposal"` embeds an anchor followed by mask tokens, applies bidirectional
attention within that block, and computes the shared vocabulary projection. Each
position adds a low-rank Markov bias conditioned on the preceding sampled token.
The confidence head scores those choices. Proposal execution leaves logical draft
positions unchanged.

Draft matrices may use F32, F16 or any GGUF matrix codec supported by the
shared GGML weight loader. Norms and biases remain F32.
Encoded matrices bind the ordinary GGML codec at their operation loads; adding a
draft format does not require a second set of DSpark kernels. Keep draft weight
precision separate from target weights and both KV-cache precisions in reports,
and remeasure acceptance after quantization.

On WebGPU, target LFM2 and DSpark draft compilation accept
`activation_quantization="q4_q8"`. This converts Q4_0/Q4_K projection inputs to
block-32 signed-byte activations and uses packed integer dot products. The
activation policy is approximate and is not bitwise-equivalent to the floating
or half-activation paths; qualify output tokens, greedy agreement, and sampled
acceptance before using it for a deployment claim.

The common `SpeculativeDecoder` verifies `[anchor, *draft_tokens]` with the target.
Target convolution histories are journaled and commit only the accepted prefix.
`DSparkProposer.repair()` replaces temporary draft KV with the accepted target
features and advances draft context by that same count. Future rejected KV remains
outside the live prefix. Close the proposer before the target so borrowed weights
remain valid throughout execution.

At temperature zero, proposal and acceptance reduce to the greedy path. At
positive temperature, the draft samples its per-position logits and exposes the
sampled-token probability. `SpeculativeDecoder` uses the target logits for
distribution-preserving speculative acceptance and correction. The proposal
program can optionally apply top-k filtering (`sampling_top_k`); target-side
filtering is configured separately on `SpeculativeDecoder` and defines the
distribution whose samples are preserved.

LFM2 DSpark GGUF tensors use the NeoX half-split rotary layout, matching the
GGUF target. SGLang's interleaved-RoPE path applies to the original HF weights,
not to this GGUF path.

Target composition must expose the sidecar's named layer features in decode,
prefill and verify phases. Intermediate prefill declares those features explicitly;
the compiler keeps them live until the chunk consumer runs. Both models use the
same generic program compiler, executor, operation families and backend selection.
An external draft currently uses uncaptured coordinator rounds; individual model
forwards can still use captured graphs. Whole-round capture requires support for
this external feature handoff and must not reuse assumptions of a shared MTP head.

The model's [official sidecar](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF)
defines a nine-position block and five target feature layers. A full proposal can
produce up to ten target outputs after verification, including its bonus token;
actual speed depends on acceptance and the cost of both forwards. Cache and weight
precision, accepted tokens and timing boundaries must accompany any report.

Open a compiled pair through `proposer.load(target, checkpoint=path, bundle=program)`.
The result owns the draft executor. Supply it to `SpeculativeDecoder` with
`window=head.config.block_size + 1` and `capture=False`, then use the ordinary
`Engine`. Target and draft programs must include matching context geometries.

Confidence filtering can leave fewer tokens than the nine-position draft block.
Compile small target verification chunks, such as 1, 2 and 4, alongside the full
ten-token window, and include matching draft `context` chunks. The common decoder
selects the smallest qualified verification chunk that fits the actual proposal;
repair consumes features from that same chunk. The draft's trained proposal
geometry remains nine positions. Measure the complete round after changing these
shapes: an acceptance percentage alone does not establish a decode speedup.

A deployment records this factory as its `head`, its arguments in `head_options`,
and `round_capture=False`. The descriptor retains the draft program and every
compiled dependency alongside the target artifacts, and locks both draft program
and checkpoint identities. Loading resolves their recorded paths and checks those
identities before allocation. Individual target and draft graphs remain captured
when `graphs=True`.
