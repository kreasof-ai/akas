# Normalization

## Purpose

RMS normalization, residual-add/RMS fusion and Q/K normalization variants. Conceptually:
`rms(x, weight) -> out` or `add_rms(x, residual, weight) -> (residual, out)` when the
residual is mutated.

CUDA `post_add_rms(x, post_weight, residual, w)` returns the updated FP32 hidden
state and its next RMS-normalized value. It fuses sandwich normalization,
residual addition and the next normalization, using the same epsilon for both
reductions. The normalized output can be FP16; residual arithmetic stays FP32.

## Backend choice

On gfx1031 HIP, `{"normalization":{"wave_tree":true}}` can replace the
last five levels of a flat FP32 RMSNorm sum with wave32 XOR shuffles.
Search keeps the shared tree and tries ordinary shuffles and native
permutations. The root sums retain the original addition order. A final
workgroup barrier publishes the root for the normalization pass. Regional
compilation skips existing subgroup reductions and requires bitwise agreement
with the frozen binary for every measured alternative.
The `row_reads` schedule can keep the original loops, retain repeated
FP32 input values across the reduction (`retain`), or also issue the
independent normalization-weight reads early (`prefetch`). The last two
require complete row traversals and at most 64 retained values per lane.
They compose with all three tree choices. Confirm register allocation and
spills in the selected HSACO.

**Recommendation: Share normalization mathematics and bind the appropriate reduction
primitive/schedule.**

- **Reason to share:** Centering, epsilon placement, residual writes and rounding are
  common semantics. `kernel.py` already contains fragment, serial-tree and parallel-tree
  variants. Different reduction orders do not require separate copies of all
  normalization logic.
- **Reason to split:** WebGPU subgroup externs justify a specialized reduction helper. A
  target-dependent fragment lowering or measured launch choice may justify a schedule.
  Keep those differences local, and preserve the existing precision contract instead of
  assuming every RMS variant is interchangeable.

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

Fragment, parallel-tree and serial-tree algorithms remain in `kernel.py`; target subgroup helpers live in [kernel infrastructure](../../kernels/README.md). Fused graph rewrites are in `definition.py`.

## How to extend

State whether weights are zero-centered, when inputs/residuals round and which buffer is
updated. Bind a backend reduction helper instead of importing WebGPU intrinsics into an
otherwise shared path. Add qualification recipes for new variants; `qnorm`/`kvnorm`
currently lack local registry recipes.

Keep the typed tensor inputs → explicit results format and lazy compiler imports.
Declare new choices and effects in `definition.py`; it is the discovered
registration boundary. Keep numerical expectations in `validation.py`.

## Validation

Test ordinary and zero-centered weights, large/small values, residual alias/write
behavior, tails and intentional rounding. Use [normalization parity
tests](../../../../tests/test_normalization_parity.py) and [operation write
tests](../../../../tests/test_operation_writes.py).

## ZONOS3 and ZAC

Affine layer normalization uses mean and centered variance in F32 with separate scale and bias weights on CUDA and WebGPU. ZAC uses this path.
For complete aligned rows, the WebGPU specialization keeps centered values in
registers and reduces the mean and variance with subgroups.

Return to the [operation index](../README.md).
