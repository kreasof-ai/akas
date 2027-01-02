# Linear projection

## Purpose

Dense and paired feed-forward projections, optional residual fusion, quantized operands
and split-reduction plans. Conceptually: `linear(x, weights) -> out`; paired/fused
variants have additional explicit results or effects.

## Backend choice

On gfx1031, `{"linear":{"wave_decode":true}}` searches FP32 wave exchanges
and byte alignment for Q4_0 shuffle projections, including residual adds.
Paired gate/up projections also search one to four load stages. The
16-lane shared tree keeps its original reduction and only searches load
stages and alignment. Regional compilation checks the parent kernel IR
and requires bitwise-identical outputs before timing.

`{"linear":{"packed_ffn":true}}` searches byte loads and signed field
conversion for raw Q4_0 paired projections with the 32-lane reduction.
`{"linear":{"packed_decode":true}}` extends this search to shuffle
projections, residual projections and the Q6_K vector projection with
layout zero. Both policies leave the 16-lane paired tree unchanged.
Q4_0 searches portable alignment, native alignment and direct byte loads,
each with either offset-binary conversion or signed extraction. Q6_K keeps
its original field conversion. Each combination also searches ordinary and
permutation shuffles at 64, 128 and 256 threads per workgroup.
`regroup_threads=0` keeps the original workgroup size. Other sizes
reconstruct the original coordinates of every 32-lane wave and require
that all shared storage is private to the indexing lane.
When the grid divides evenly by four, the `:coarsened` implementation
also searches two and four original blocks at the original thread count.
It interleaves their serial iterations to expose repeated activation
loads while preserving the accumulation order of each output. The
smaller physical grid and extra live registers can reduce occupancy.
Regional compilation reconstructs the original
physical schedule from each binary and requires identical output bits
before timing. Use `compile_regions(..., decode_pipelines=...)` with a
policy name for a fresh phase search or a tuple of bundle directory,
program SHA-256 and policy name for a verified prior phase.

`{"linear":{"pipeline_decode":true}}` adds one to four load stages for
shuffle projections of depth at least 1024. The final lane in each group
keeps its conditional packed-word read. The 16-lane gate/up tree can also
forward root sums directly through XOR shuffles in the original tree order.
The search retains the shared tree, ordinary HIP shuffles and native
permutations. Every changed tree pins the parent product rounding.

`{"linear":{"overlap_blocks":8}}` stages the first 1, 2, 4 or 8 blocks
of each compatible decode projection. RMSNorm workgroups share a grid with
workgroups extracting Q4 scales or assembling the two packed gate/up words.
The paired projection can also stage down-projection scales in that same
graph. Each dispatch waits for its predecessor before reading activations
or staged values. Search checks integer scratch against the byte layout and
main outputs against the frozen kernels. Unsupported chains keep their
original calls. Dispatch timestamps are needed to establish actual overlap.
The decode search compares lazy selection inside the consumer loop with
separate loop versions chosen once by workgroup ID (`specialize`).
For the 16-lane tree FFN the specialized versions explicitly preserve the
original fused multiply-adds and the separately rounded products. The
frozen binary remains the reference for both versions.
`compact_scales: true` with `overlap_blocks` assigns one scratch slot
to each group of four projection lanes using the same Q4_0 scale. Tensor
checks that every grouped lane executes the same guard and load. Gate/up
words remain separate because the four lanes read different weight bytes.

`compile_regions(..., compare_staged=True)` treats `overlap_blocks` as
an upper bound. For each complete pair or triple in each decode phase it
compares all supported depths up to that bound (1, 2, 4, 8) with the
frozen ordered graph. All depths use the same weight bytes,
activation, residual binding and independent working set. It requires
bitwise intermediates before timing and after each sample set. The staged
graph must beat the fastest ordered control in each measurement order
with verified residency and zero spills. Rank by the worse of the two
latency ratios, preferring fewer staged blocks on ties. If no depth
qualifies, restore the original calls. Retain only live scratch and save
all measurements and rejected searches in `staged_partitions`.

The standalone gfx1031 `q4_half` policy covers 8- and 32-row projections
with raw Q4_0 weights, FP16 activations and FP32 output. Keep the verified
output tile and vary shared-memory depth (16 or 32), padding (0 or 1), and
scalar or packed FP16 FMA. Each pair of lanes still accumulates eight terms
before contributing to the ordered FP32 total. Depth 32 processes two
successive groups per shared-memory tile. The frozen binary supplies the
bitwise reference for every choice.

The standalone HIP `prefetch_half` policy searches the original FP16
projection and paired FFN tiles with and without next-tile register
prefetch and native packed FP16 FMA. It requires flat FP16 inputs and
weights, FP32 outputs, complete tiles, and distinct storage. It retains
the original shared-memory layout, barriers, lane order and FP32 sum.
Regional searches check each output against the frozen binary before timing.

The HIP `parallel_linear` policy groups two or three adjacent one-row
Q4_0 projections sharing one FP32 activation. Depth must be a multiple of
256. Each projection keeps its own weights and FP32 output. The compiler
keeps 128 threads for a group of vector layout 0 projections. Mixed
shuffle and vector groups use 256 threads, preserving each reduction order.
Other historical algorithms, different
input views, overlapping writes, state and labeled calls prevent grouping.
Packed tree and archived decode schedules retain the original lanes per row,
dot products, unrolling and accumulation order. The workgroup size grows to
fit the widest participating workgroup. The search compares contiguous and
interleaved block assignments.

For prefill, `parallel_q16` shares packed activations, scales and sums
between adjacent Q4_0 projections. The compiler restores each projection's
2-D tile coordinates within its block range. This requires matching historical
two-component layouts (0 or 1), depth tiles of 32 and no fixed residual.
The packed Q16 default has the same tile and ownership as layout 0.
When Q has a different layout, compatible K and V can still share a grid.

The HIP `parallel_unpack` policy moves two independent Q4_0 weight
dequantizations across an add and RMSNorm into a preceding Q16 projection.
It uses layout 1, at least 128 activation rows, and input and output widths
divisible by 256. The two FP16 matrices remain available to later consumers.
Aliased buffers, state, labels and unsupported layouts keep their original
order. The search compares contiguous and interleaved workgroups. Both FP16
outputs require bitwise agreement with the host decoder.

For gfx1031, `{"linear":{"interleave_unpack":true,"overlap_blocks":8}}`
searches proportional prefill grids alongside staged decode expressions.
The prefill search tries 2, 4, 8, 16 and the maximum number of equal
repetitions of projection, gate and up workgroups. It requires activation
rows divisible by 128 and unpack rows divisible by 16. Each candidate must
reproduce all three original binaries' outputs before regional timing.
Workgroup placement can expose overlap; device timestamps establish how
often it happens on a particular driver.
Regional compilation compares the selected grid with the original three
launches measured separately and as an ordered graph. When the grid spills
or fails either latency comparison, the original five calls (including
add and RMSNorm) stay in their original order. `region_partitions` records
the decision and retains the search evidence for rejected grids.
`interleave_unpack: "nested"` also tests 7, 21 and 168 rounds of alternating
gate and up blocks per maximal cycle when the post-packing grids admit all
three layouts. For a 512-row projection with 168 blocks per weight stream
in each cycle, this gives runs of 24, 8 or 1 block per stream. These layouts
must pass the same output, residency, spill and ordered timing checks.

`interleave_unpack: "cast"` leaves the projection, add and RMSNorm in
place. It groups two adjacent Q4_0 weight conversions with the following
FP32-to-FP16 activation conversion. This keeps the projection tile's
registers and shared memory out of the conversion grid. All three outputs
must match bitwise. If the partition loses, all three conversions return
to their original positions.

Add `packed_prefix_words` (256, 512 or 1024) to `interleave_unpack` for
direct Q4_0 FFNs. The conversion at 8 or 32 rows, or RMSNorm at one row,
shares its grid with copies of the first words of both immutable weights.
The FFN reads these prefixes from private scratch and the remaining words
from the original weights. The activation dependency still requires a
completion boundary.

`fuse_half_input` folds the `linear_half_input` conversion into the last
store loop of a HIP prefill RMSNorm. The FP32 temporary must be private.
Independent weight unpacking may intervene. Search retains the original
reduction and compares serial and unrolled output loops. Regional builds
run both original binaries on the validation inputs and require identical
FP16 bytes before timing each candidate.

`pipeline_ffn` applies Tensor's register pipeline to paired raw Q4_0
decode projections with depth divisible by 256 and both widths at least
2048. It preserves the archived subgroup or 16-lane tree reduction. The
baseline uses the original serial loop; search can group two, three or
four iterations of packed reads. A partial last group runs serially.
Search also compares the native AMD byte-alignment instruction against
the shift implementation. Regional builds compare each candidate to the
frozen binary on the validation inputs before timing. The same TIRx
operation order can produce different floating-point contractions in ISA.
The 16-lane HIP tree uses the observed per-tile pattern of the retained
binary: eight fused gate updates and one fused up update followed by seven
separately rounded products. The single-stage baseline is unchanged. The
regional search rejects candidates that fail the byte comparison.

With `projection_prefix_words` from 1 to 16384, a compatible preceding
single-row serial-tree or parallel-tree normalization, including the subgroup
variant, becomes `rms_projection_prefix`.
It writes both the normalized activation and a fresh scratch prefix for
each immutable weight. A completion edge protects the subsequent projection.
The count is in packed 32-bit words per weight. Oversized prefixes leave
normalization separate. The validation case replaces the original prefix
with zeroes after staging to check that the consumer actually uses scratch.

Aligned CUDA FP8 prefill tiles rescale each 128-channel product in FP32.
`bf16_output` rounds on store for consumers that already round to BF16.
`fp8_swiglu` shares an activation tile between gate and up projections
and keeps both accumulators in registers through the activation.

On gfx1031, `linear.hip.q4_i8_rows` takes 16 rows of signed INT8 activations
packed four per word, one FP16 scale per 32 activations, and raw or planar Q4_0 weights.
Each lane unpacks signed weights once for all 16 rows. The kernel computes
INT32 block dots and applies scales and reductions in FP16. It requires
`signed_q8_input=True`, `output_dtype="float16"` and a depth divisible by 512.
This contract excludes `exact_rows` and does not include activation packing.
With `q8_stripe=8`, both activation words and scales group eight consecutive
blocks per row in `[depth / 256, 16, 8, words per block]` order. Adjacent
output columns share a packed FP16 lane reduction on 8- and 16-lane groups.
`q4_interleave` of 8 or 16 requires planar weights with each plane ordered by
output group, depth block, then channel. It pairs with `q8_stripe=1` so consecutive
threads reuse activation blocks across channels. The group reduces partial
sums through shared memory. Weight and activation permutations are external.
+`q8_correction=True` packs the FP16 activation scale in the low 16 bits and
+`-8*sum(activation)` in the high 16 bits of each scale word; it uses unsigned
+Q4 nibbles to avoid Q4 bias conversion in the inner loop. Width-16 groups
+pair adjacent output rows in shared memory.

**Recommendation: Share contracts and portable arithmetic; retain accelerated backend algorithms.**

- **Reason to share:** The portable projection and common epilogue mathematics can be
  shared. Selection by rows, dimensions, weight representation and output view should be
  explicit rather than hidden behind model identity. Shared helpers can also serve dense
  and routed projections.
- **Reason to split:** CUDA uses warp reductions, packed hardware loads, MMA and Hopper
  WGMMA. WebGPU uses subgroup reductions, vector externs and packed-integer matmul.
  These are concrete instruction/layout/schedule differences. The `cuda.py:_mma`
  helper is shared between consumers but still contains CUDA-oriented FP8/external
  operations; its name does not prove cross-backend portability.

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

Portable projections and epilogue/ABI helpers are in `kernel.py`. CUDA GEMV/GEMM, shared dense/expert FP8 MMA, split/merge and Hopper variants are in `cuda.py`. WebGPU subgroup/integer implementations are in `webgpu.py`. `definition.py` contains projection composition, scheduling, rewrites and split policy.


Small F32 vector projections can use `column_projection(spec, schedule)` on
both providers. One workgroup reduces each output column; `threads` controls the
F32 reduction geometry. WebGPU selects it for single-row, unencoded matrices
with at most 256 outputs and depth at least 128. CUDA keeps its measured warp
implementation as the default; the shared alternative remains selectable.
Changing the reduction geometry needs numerical and model qualification.

CUDA search can select a warp reduction for single-row BF16 projections over
raw or planar Q8_0 weights. Each warp owns an output column and accumulates the same
FP16-rounded operands in FP32. The warp reduction avoids the shared staging
barriers of the general projection while keeping the same packed weight ABI.
On SM89, the planar word candidate loads four aligned bytes per lane. Its
strided schedule shuffles the words to retain the accumulation order of the
scalar warp schedule. The contiguous schedule gives each lane neighboring
coefficients and requires its own numerical qualification.

Packed CUDA prefill also exposes 128-row and 256-column tiles to tuning. These
retain FP16 operands and F32 accumulation; larger tiles trade more register and
shared-memory use for greater input and weight reuse. Small or narrow matrices
can still favor the smaller tiles, so qualified schedule profiles record the
selected geometry for each shape.

## How to extend

Declare the operand storage, accumulation/output precision and any residual effects
before adding an algorithm. Put new encoding arithmetic and layout rules in
quantization. Implement conversion and consuming projection together for a new format.
Preserve the existing eligible GEMV/GEMM selection; shared source must not force every
shape through the same slow algorithm.

Keep the typed tensor inputs → explicit results format and lazy compiler imports.
Declare new choices and effects in `definition.py`; it is the discovered
registration boundary. Keep numerical expectations in `validation.py`.

## Validation

Check small-row GEMV and larger GEMM, tails, paired outputs, fused residuals, block
scales, output views and split merges. Use [packed fusion
tests](../../../../tests/test_packed_fusions.py), [Q16
tests](../../../../tests/test_activation_q16.py), [kernel
tests](../../../../tests/test_qwen_kernels.py) and [WebGPU
tests](../../../../tests/test_webgpu_model_lowering.py). Benchmark complete
conversion/projection/merge plans.

## ZONOS3 and ZAC

The WebGPU `tiled_f32` choice uses Tensor's outer-product schedule with F32 shared storage and accumulation for wide ZAC projections and native-F32 fixed-shape audio projections. Its schedule search can select the default 32×64/4×4 geometry or alternative 64-row macro-tiles and 2×4, 4×8, or 8×8 micro-tiles while preserving F32 accumulation. Native F32 buffers are excluded from the packed-register path and retain their flattened ABI.

`linear_bias_activation` uses the same WebGPU F32 tiling but adds the column
bias and optional GELU or softplus in the output write. This avoids storing and
rereading the unactivated projection. Its NumPy oracle uses an independent
matrix product and activation.

The W16A16 projection choices use native F16 weight storage and packed half
operand pairs in shared memory. They round the F32 activation inputs during
staging, then unpack and accumulate in F32 via Tensor's packed outer-product
schedule. F32 bias and epilogues do not require a second output dispatch.

Return to the [operation index](../README.md).


## Encoded operands through the common codec interface

`quantized_linear` is an additive operation under the `quantized` contract.
It accepts F32 or FP8/Q8/Q16 activation storage and GGML or block-FP8 weights on
CUDA and WebGPU. Its kernel resolves `Format.bind` readers, uses GEMV for one
row and reusable decoded FP16 tiles for GEMM, and accumulates in F32. Payloads
and required scale buffers are explicit inputs; Q8/Q16 correction sums are only
needed by packed integer consumers. No full decoded operand is allocated.

CUDA's existing packed prefill path also requests weight `read_tile` and
`read_pair` through this binding. Linear, paired FFN and residual projections
therefore share format-specific load optimizations while retaining their
tensor-core schedules and fused epilogues. Codec word views preserve each
input's pointer identity, including the two separate FFN weight matrices.

Existing tuned packed/integer/native FP8 registrations remain separate and keep
their original algorithms. This common consumer supplies compatibility; it is
not a claim that every shape outperforms a specialized native kernel. FP16
staging has its usual rounding/range and requires shader FP16 on WebGPU.

See the [quantization guide](../../quantization/README.md) for a complete graph
example and [measurement guide](../../../../docs/benchmarking.md).

`quantized_projection` consumes `quantization.weights.Weight`, which describes
one logical matrix with up to four physical pieces. Each piece has its own format
reader and optional group permutation. `project(...)` accepts this descriptor or
a native buffer through the same entry. Combined QKV/GDN/FFN projections therefore
do not need to unpack or requantize mixed checkpoint encodings at load time.

The computation shares GEMV and tiled GEMM with the common codec consumer. CUDA
prefill tunes its M/N/K tile sizes and uses FP16 tensor-core operands with F32
accumulation. WebGPU has F32-input shader coverage; Qwen's BF16 activation graph
still requires CUDA. See [GGUF qualification tests](../../../../tests/test_qwen_gguf.py).

Native F32 projections have a CUDA warp specialization, useful for small
routers as well as larger row batches. It assigns one output column to each
warp and replaces shared reduction barriers with warp shuffles. Both operands
and accumulation stay F32; this path does not quantize router weights. Output
strides, offsets and partial columns retain the common projection contract.

CUDA SM89 `q4_q8_linear` consumes packed Q4_0 coefficients, block-32 signed-byte
activations and their FP32 scales. Integer tensor cores produce exact partial
sums, followed by FP32 scaling and accumulation. It optionally pairs gate/up
projections with SwiGLU. `q4_q8_ffn` additionally rounds that activation to FP16
and packs its block-32 Q8 values and scales before leaving the kernel. Neither
operation creates a floating weight copy. The independent reference includes
original GGML scales and the explicit activation rounding boundary.

WebGPU Q8_0 projections can read aligned signed-byte words and the original
block scales. The single-row floating path groups four coefficients per lane.
The signed-byte paths use packed integer dot products, staging both operands
for multirow tiles and sharing the packed activation when projecting Q, K
and V. Accumulation across blocks is FP32. Independent references decode the
original GGML blocks and use a floating matrix product for validation.
