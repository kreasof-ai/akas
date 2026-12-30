# Linear projection

## Purpose

Dense and paired feed-forward projections, optional residual fusion, quantized operands
and split-reduction plans. Conceptually: `linear(x, weights) -> out`; paired/fused
variants have additional explicit results or effects.

## Backend choice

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
