# Majorana weight codec

`majorana` stores the released `inkling_packed_v1` expert banks without
re-quantizing them. The logical weight shape is `(experts, rows, depth)` and the
codec-owned storage consists of:

- `values`: packed trellis, wave-gamma, scale and sign bytes as `uint32` words;
- `descriptions`: per-expert decode descriptors (`int32`);
- optional `fp4`: the small set of FP4 exception matrices (`float16`).

WebGPU decoding is performed by `majorana_decode_experts` in `ops/moe`, which
uses `kernel.decode`. It reconstructs the native radix-12 Hadamard transform
into scratch and then uses the common quantized-expert product. HIP exposes the
same provider surface through `hip.py` when the format is registered for HIP. Native weights
deliberately have no scalar `read` binding: a single weight depends on a whole
transformed tile, so random-access reads would be both incorrect and
prohibitively expensive.

This is an exact, experimental reference path. It can allocate a large FP16
scratch bank and is not a serving implementation.

## Validation

The independent host reference in `validation.py` decodes synthetic V1, V4CC
and FP4 banks, including the radix-12 transform and per-expert descriptor
offsets. `tests/test_majorana_native.py` covers host descriptor/FP4 contracts
and, when `AKAS_MAJORANA_WEBGPU=1` is set, compares the WebGPU decode operation
against that independent reference.

The research-only VQ transcode and direct native-trellis product kernels are
not part of this codec's supported surface.