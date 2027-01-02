# Attention

## Purpose

Causal attention over a KV cache, with preparation, cache updates, decode/prefill
algorithms and optional output gating. Conceptually: `attention(query, cache, sequence)
-> out`; preparation also returns updated cache state.

## Backend choice

On gfx1031 HIP, `{"attention": {"fuse_rotary": true}}` forwards each
64-channel FP32 head from RMSNorm to precise RoPE through a shared tile.
It accepts an adjacent pair or two independent head normalizations followed
by their rotations. The position buffer is read-only across this interval.
Each normalized buffer must be private, with no other readers or views.
The `ordered`, `prefix` and `sink` schedules start rotation after publication,
move the independent angle calculation before publication, or also move
the sine and cosine polynomials before publication. `early` starts the angle
calculation before the first cross-lane reduction. Each placement is searched
with both shuffle lowerings and with either a decision tree or a constant
table for the 160 phase coefficients. In a frozen regional build, each replacement must match
both source binaries run in sequence and beat both latency controls without
spills. Rejected pairs retain their calls and scratch declarations.

The HIP reference policy `{"attention": {"specialize_tiles": true}}`
searches alternative load loops for direct FP16 grouped-query attention
with four query heads per KV head and 64 channels. Tensor checks the tile
coordinates before removing individual masks. Partial tiles retain the
original lazy loads. The search includes the original masked loop and,
for decode, a variant exposing proven coordinate bounds to HIP lowering.
All paths retain the reduction, causal mask and output layout.

On these specialized phases, `{"attention": {"group_tile_loads": true}}`
searches 1, 2 or 4 consecutive elements per lane in decode and up to 8
in prefill. The original scalar assignment is always available. Grouping
requires unique shared destinations, immutable inputs, a uniform branch
and barriers before use and reuse. The partial tile keeps its original mask.

For grouped phases on gfx1031, `{"attention": {"pipeline_tiles": true}}`
keeps the selected complete-tile width and indexing mode. The search
includes the original copy, scalar and unrolled register prefetch, and
double and triple shared buffering within 64 KiB per workgroup. Every
variant uses the same FP16 cache ABI and independent attention reference.
The `keys-2`, `keys-4`, `keys-8` and `keys-16` alternatives interleave
adjacent channels in the shared key tile. Its padded stride is 17 elements
in decode and 33 in prefill. `values-2` and `values-4` interleave tokens
in the value tile. `kv-2` and `kv-4` apply both permutations. Copy and
computation use the same layout, including on the masked tail.
`defer` copies the value tile after key publication. `stagger` issues
full-tile value reads there, computes the scores and publishes the values
at the last unconditional workgroup barrier before their first use.
In decode, `stagger-raw` also delays FP16 conversion and scaling until
publication. It keeps grouped key reads and distributes successive values
across lanes, avoiding an early unpack of contiguous FP16 pairs. All three
preserve the masked tail and original release barrier.
In long prefill, `broadcast` forwards the four probability rows within each
wave. It removes the workgroup publication barrier and 2,048-byte probability
array. `readlane` requests the HIP uniform lane-read instruction for the
same exchange. Both require the compiled image to use 32-lane waves;
the query, key and value tiles retain their original barriers.
In decode, both modes keep the shared score tile. Each wave computes the
same 16 probabilities for a head. Once Tensor proves this remains true
across loop iterations, the wave can read those values directly from its
own lanes. This avoids overwriting the scores and synchronizing twice.
`keys-4+readlane`, `kv-2+readlane` and `kv-4+readlane` combine each
shared layout with this exchange. Decode also supports
`readlane+stagger-raw`, which publishes the staged values at the score
barrier. The compiled wave width must remain 32 after composition.
For each pipeline, `permute` compares ordinary XOR shuffles with HIP
DPP and lane permutations for supported constant masks. Other masks
keep the ordinary shuffle. This leaves the reduction order unchanged.

For frozen batch-one HIP programs, `SearchSettings.decode_positions`
accepts up to 32 increasing positions. `compile_regions` splits them at
the program's decode threshold. Use the canonical prompt lengths to
sample the first decode step. Every position in a phase gets its own
independent reference, bitwise check and conditioned timings. Search
minimizes the worst latency ratio to the default over the entire phase.
The ordinary full-capacity validation remains part of qualification.

For block-bidirectional prompts, `uniform_limit` guarantees a common
inclusive last key position for every query in a request. The CUDA kernel
uses this bound for complete KV tile loads and masks the final partial
tile before softmax. It requires four queries per KV head, 256 channels,
and aligned capacity. Arbitrary per-query bounds use the general kernel.

**Recommendation: Share the operation contract and portable computations; retain
specialized accelerated algorithms.**

- **Reason to share:** Causal masking, head mapping, online-softmax mathematics, cache
  access contracts and partial/merge semantics should have one definition. Portable
  paths live together in `kernel.py`; a split/merge plan is still one
  public attention feature.
- **Reason to split:** CUDA decode uses warp shuffles and matrix schedules; WebGPU paths
  use subgroup externs, score/value partitioning and their own launch geometry. Native
  and Hopper paths have additional cache and tiling constraints. Keep these algorithms
  where useful instead of replacing them with one serial fallback. Bind the cache codec
  in quantization rather than branching on encoding throughout attention.

The seven-file structure is implemented. Consolidation preserves the existing
registered support; shared bindings alone do not establish new device support. See the [shared authoring and backend
guide](../../../../docs/operations.md)
for the fixed file roles and the distinction between construction,
compilation, execution and performance.

## Current code

| File | Responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package boundary. |
| [definition.py](definition.py) | Public composition, semantic/output contracts, execution policies, registrations and eligibility. |
| [kernel.py](kernel.py) | Shared TileLang computations and inline helpers. |
| [cuda.py](cuda.py) | CUDA specializations, shared bindings and approved CUDA registration inventory. |
| [webgpu.py](webgpu.py) | WebGPU specializations, shared bindings and approved WebGPU registration inventory. |
| [hip.py](hip.py) | HIP registrations; portable computations and packed layouts are shared from kernel.py. |
| [validation.py](validation.py) | Independent host expectations for qualification. |

Shared preparation/cache/online/floating-decode functions are in `kernel.py`. CUDA decode, prefill, partial/merge and Hopper variants are together in `cuda.py`; subgroup score/value algorithms are in `webgpu.py`. The split/decoded-cache policy is `definition.lower`.

For packed NVFP4 KV prefill, `quantized_nvfp4` decodes each token's E4M3 block
scales once per K/V tile and reuses them across the 16-channel block. Packed
E2M1 pairs are loaded once per byte, decoded into BF16 shared tiles, and consumed
by tensor-core QK/PV. This avoids decoding the scale independently for every
channel as the generic codec accessor does. The path is experimental: local SM89
measurements improved on the generic packed decode but remained slower than
BF16 KV, so it is not the default precision choice.

CUDA floating prefill offers a tensor-core load pipeline for native FP16 KV.
The model declares `unit_scales` only when its cache writer stores unit metadata;
generic scaled caches keep their scaling computation. Query/key tile sizes,
load pipelining, stage count and thread count are explicit schedule choices.
Constant groups of four key tiles keep asynchronous waits static even when
sequence lengths are dynamic. The outer loop advances those groups; online
softmax remains ordered. Merely changing a serial loop annotation does not make
loads asynchronous, and additional stages can reduce occupancy. Qualify and
measure the generated code before promoting a schedule.

On SM89, compiler-staged F16 KV can use `floating_ordered(spec, schedule)`.
Each warp owns a query row's 64-key tile. Its two 32-key partial sums retain the
established per-lane F32 addition order, then combine inside the warp. This
removes cross-warp softmax barriers while preserving the qualified output bits.
The factory requires Q64/K64, 128 threads, one stage, unit metadata and finite
padding supplied by cache staging. Native scaled caches keep their existing
implementations. See the [ordered attention checks](../../../../tests/test_attention_ordered.py).

Floating decode exposes its KV partition count through the attention graph
policy. The policy updates the partial buffer and both producer and merger
contracts together. Grouped decode shares each KV tile across query heads and
updates online softmax per tile. Its value depends on the provider and shape;
compatible implementations remain available for measured selection.

CUDA SM89 grouped relative-bias decode can stage contiguous BF16 cache tiles
with a bulk copy, including at batch one. The kernel uses indexed loads for
tiles that wrap the cache or contain the current token. Single-request
qualification populates the cache to exercise both paths.

The batch-one full-context candidate initializes empty partitions directly
with zero context, zero mass, and the masked maximum. The first partition
still incorporates the attention sink. Live partitions use the same BF16
cache loading and two-term value product as grouped relative-bias decode.

The SM89 batch-one shared tile candidate stages keys for QK, then reloads
the same shared allocation with values for the two PV products. The barrier
between these phases protects key reads before threads overwrite the tile.
Reusing the allocation saves one 64 × 128 BF16 tile per block. Cache wraps,
the current token and inactive partitions use the same output contract.

The SM89 tiled merge skips partitions whose rescaling factor is zero at the
end of the buffer. It maps the same split residue classes to the original 128
accumulation lanes and retains their FMA and final reduction order. Channel
tiles bound each block's scratch, and a full-capacity merge uses the same ABI.

The chunked CUDA relative-bias prefill candidate copies contiguous BF16 cache
tiles into shared memory and bypasses relative-bias work for tiles that are fully
visible and outside the bias range. Its default keeps the original 16-query,
64-key tile order. Search can change the tile dimensions and group query heads
with shared K/V. Larger query tiles reuse each cache load across more queries.
Key tile width trades shared memory and occupancy against softmax updates.
Schedules with different reduction layouts are qualified independently.

CUDA's `mma_partial` shares a staged FP16 KV tile across a group of query heads
and uses tensor-core QK/PV products. Queries and probabilities round to FP16;
softmax statistics and accumulated values stay F32. The `unit_scales` contract
selects direct native loads only when cache scales are one. Encoded caches with
`read_packed` stage encoded tiles and their metadata, then decode each tile to
FP16 once before QK/PV. FP8 remains FP8 in persistent storage; its per-position
scales apply during decoding, never as one global factor. Unsupported codecs
retain their compatible implementations. Report native F16 KV and FP8 KV as
separate precision configurations, including numerical drift versus F16.

`attention.decode_precision="float16"` explicitly enables this arithmetic at
short contexts. It changes query/probability operand precision while retaining
the declared KV storage. `minimum_split_groups` optionally reduces the selected
partition count once the batch supplies enough independent KV-head groups; `splits`
remains its upper bound. Scratch, producer and merge descriptors change together.
The `copy_complete_tiles` schedule uses contiguous native loads for complete
tiles in the final group and retains guarded loads for the partial tile.

Encoded-cache `packed_prefill` stages each encoded K/V tile and its scales,
decodes into FP16 shared memory, then shares that tile across grouped queries.
It retains FP32 softmax statistics and accumulation. Query tile size, stage
count and threads are explicit schedule choices; fewer staging buffers can
improve occupancy. Native F16 prefill keeps its direct-load implementation.
The maximum **live** query position determines the cache extent, so inactive
query tails cannot expose future cache entries to the value product.

The compiler can also materialize decoded KV once per prefill operation.
`attention_cache_extent(positions, enabled) -> lengths` establishes the live
prefix, then the quantization codec's `kv_stage` produces temporary FP16 keys,
values and unit metadata. Native pipelined attention reads these coefficients
directly. FP8 payloads and F32 cache scales remain persistent; the FP16 values
have the same rounding as the fused FP8-to-MMA path. One temporary pair is
shared across compatible attention calls, rather than allocated per layer.

The CUDA `decoded_kv` graph-policy candidate applies to chunks of at least 256
tokens and capacities divisible by 512, so native load groups stay in bounds.
Smaller chunks keep their fused path. Search measures the complete conversion
and attention plan, including its extra temporary memory. Both providers expose
extent and conversion operations; selecting this full attention policy is
currently qualified on CUDA. A conversion capability alone establishes no
WebGPU model speedup.

Complete groups of four key tiles use `T.Pipelined`. At most four final tiles
use guarded loads, keeping unused or nonfinite future cache entries out of PV.
Separating the tail also avoids asking the compiler to pipeline a dynamically
sized final group. Partial buffers and the merge ABI stay the same; the
independent oracle accounts for tile-aligned partitions and FP16 probability
rounding. These implementations declare `key_rows` in `reference_keys`, so
tuning cannot reuse an oracle with different tile rounding or split boundaries.
See [decode qualification](../../../../tests/test_attention_mma_decode.py).

WebGPU's `tiled_prefill` shares key/value tiles across query rows and grouped
heads. It performs online softmax per key tile and retains the output
accumulators in private registers. The score and value loops load a KV vector
once and reuse it across query rows. Query rows, key rows, staging precision,
padding and dot width are qualified search axes. Native FP16 KV permits half
staging without changing stored values; other cache formats use FP32 staging.
The launch stays within 32 KiB of workgroup storage. Decode and ineligible
prefill shapes continue through their registered attention implementations.

`full_attention` is a separate WebGPU operation for two-sided fixed-shape
attention. It reads F32 Q, K, and V directly and returns normalized F32
attention, with no cache, causal mask, padding, or split/merge stage. The
single-query implementation remains the default. For 64-channel heads, search
can choose a query-tiled implementation that stages 32 keys and values once per
tile and reuses them across several queries. Its online softmax masks the
incomplete final key tile, and incomplete query tiles never cross into the
next sequence. The same independent NumPy reference qualifies both schedules.

Long-context RoPE declares `position_limit`. Beyond 8K, it uses split inverse
frequencies and compensated angle reduction before sine/cosine. CUDA uses fused
multiply-add for product errors; WebGPU splits operands because fused rounding
is not guaranteed there. Exact bit-pattern constants avoid loss through WGSL
decimal formatting. Both implement the same rotation and qualify against a
double-precision host reference, including the final context position.

## How to extend

State query/cache shapes, mask semantics, cache mutations and output gating before
choosing an algorithm. For a new split algorithm, declare the partial values and
normalization-statistics layout and provide its merge. Add an equivalent feature to both
providers without requiring identical internal launches. Existing native preparation,
mapped/cache ABIs and pipeline coverage are uneven; shared helpers do not establish full
parity.

Keep the typed tensor inputs → explicit results format and lazy compiler imports.
Declare new choices and effects in `definition.py`; it is the discovered
registration boundary. Keep numerical expectations in `validation.py`.

## Validation

Test decode and prefill, context tails, masked/future entries, inactive requests, cache
scales, split versus unsplit results and gating. Start with [attention pipeline
tests](../../../../tests/test_attention_pipeline.py), [KV
tests](../../../../tests/test_kv_quantization.py) and [WebGPU lowering
tests](../../../../tests/test_webgpu_model_lowering.py). Benchmark the complete
preparation/attention/merge plan.

Host prefill qualification computes online softmax in bounded key tiles. Batched
matrix products reuse query groups without constructing a full query-by-context
score matrix. The reference retains each implementation's declared operand and
probability precision, including FP16 rounding between tensor-core tiles.
Large prefill references use F32 working arrays; small cases and decode retain
F64. Cross-checks compare both host paths with identical fixtures and unchanged
tolerances. Single-block cache scales broadcast over channels, avoiding a full
materialized scale matrix. GPU arithmetic is independent of this host policy.

For native F16 KV on CUDA SM89, the `native_tail` policy exposes live-prefix
calculation and `cache_pad(kc, vc, lengths) -> (kc, vc)` before ordered attention.
It zeroes at most 255 unused positions per head, preserving every live cache bit
and its scale metadata. This supplies the finite padding needed by async loads
without converting or copying a complete cache. Search can compare this pipeline
with the guarded native path. The zeroing body is shared with WebGPU; the complete
ordered-attention policy is qualified for CUDA SM89.

For mapped native attention, only live rows of a freshly returned output are
defined. Padding rows are not borrowed state and need not preserve old buffer
contents. Qualification compares live output rows numerically and checks all
inputs and KV state in full.

## ZONOS3 and ZAC

Adjacent-pair rotary with optional per-head RMS normalization supports the ZONOS3 backbone and ZAC. The WebGPU grouped causal kernel covers its 32-channel attention heads with a bounded native F16 cache.

## Long bidirectional attention

For long, fixed-length bidirectional attention, `full_attention_matrix` and
`full_attention_softmax` expose a three-stage FP32 alternative with tiled QK,
row-local normalization and tiled PV. The head-major scores are scratch only.
`full_attention_flash_partial` and `full_attention_flash_merge` instead keep
score tiles in workgroup storage, retaining only a maximum, denominator and
weighted value per query and key partition. These WebGPU candidates preserve
all sequence positions and are qualified independently; their relative speed
depends on the geometry and device.

Return to the [operation index](../README.md).
