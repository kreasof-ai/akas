# Gated delta network

## Purpose

Prepare and apply a gated delta recurrence with convolution history and recurrent matrix
state. Conceptually: `gdn(operands, state, sequence) -> (state, out)`; verification can
return tentative results/checkpoints without committing persistent state.

## Backend choice

CUDA block-FP8 prefill can combine four-tap convolution and preparation
for paired 128-channel heads. Only the first tile updates the history;
later tiles read their three preceding inputs directly. FP16 panels feed
the chunk solver. The compact path stores the recurrent output in BF16
and can normalize each gated head with a single warp.

**Recommendation: Share core preparation/recurrence computations first; keep state plans
and any justified accelerated schedules explicit.**

- **Reason to share:** The current convolution, preparation, normalization and scan
  bodies use TileLang loops, copies, arithmetic and reductions rather than explicit
  warp/WGMMA intrinsics. Sharing their source avoids duplicating the recurrence. Shared arithmetic makes state-update and rounding fixes apply to both
  providers.
- **Reason to split:** A different parallel scan, resource limit, conversion lowering or
  measured schedule can justify a specialized implementation after qualification.
  Preserve existing recurrent/scan algorithms and launch geometry while assessing
  sharing; do not replace them with a naive serial implementation. Snapshot,
  recomputation and deferred-journal policies have distinct state contracts even when
  shared across providers.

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

Convolution, preparation, scan, normalization, journals and restoration now live together in `kernel.py`. Both backend modules bind these functions; only existing CUDA cases are registered. `definition.lower` owns the snapshot/recompute policy.

For CUDA Qwen4 prefill, the `gdn.chunk_size` policy factors token tiles in
parallel and carries the recurrent matrix across them in FP32. The 32-token
schedule uses the blocked triangular solve described by
[FlashQLA's SM120 implementation](https://github.com/QwenLM/FlashQLA/blob/ba07c7820eb065a202a125c07a3595a246f62572/flash_qla/ops/gated_delta_rule/chunk/blackwell_sm120/kkt_solve.py).
It keeps the tensor-core operands in FP16 and folds the log-decay differences
into the tile factors. The mapped CUDA decode kernel reads and writes contiguous
state vectors per warp; it accepts FP32 or BF16 state storage.

Qwen4 can also store the recurrent matrix as UINT8 codes with one FP32 scale per
value row across keys. The decode specialization dequantizes a state vector,
applies the delta-rule update, and deterministically requantizes it with
round-to-nearest. Prefill uses the same chunked factors as BF16, then
`gdn_chunk_recurrent_int8` carries and requantizes the state instead of falling
back to the serial scan. Both paths return the state codes and scales as mutated
outputs; reset clears the scale buffer along with the codes. The independent
validation reference quantizes the initial and final states and checks decoded
values, scale buffers, and token outputs.

## How to extend

Separate the mathematical recurrence from request mapping, logical dimensions and commit
policy. Introduce a shared candidate with the existing arithmetic before changing
schedules. Compile and execute BF16/reduction cases on WebGPU before registering
support. Port preparation, scan and commit/recovery together so a model has a usable
feature rather than an isolated recurrent kernel.

Keep the typed tensor inputs → explicit results format and lazy compiler imports.
Declare new choices and effects in `definition.py`; it is the discovered
registration boundary. Keep numerical expectations in `validation.py`.

## Validation

Compare token-by-token recurrence with chunked execution and test nonadjacent request
mappings, inactive rows, unselected pool entries, and zero/partial/full acceptance.
Start with [Qwen kernel tests](../../../../tests/test_qwen_kernels.py), [recompute
tests](../../../../tests/test_qwen_recompute.py) and [state
tests](../../../../tests/test_state_prefill.py). Measure the full state plan, including
recovery.

## ZONOS3 and ZAC

The reference contract binds the mapped convolution, preparation, scan and normalization with F32 activations and recurrent state. This path covers the ZONOS3 Gated DeltaNet layers.

Return to the [operation index](../README.md).
