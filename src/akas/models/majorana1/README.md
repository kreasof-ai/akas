# Majorana 1 (experimental native reference)

`Majorana1` is a separate declaration for
[SyzygyResearch/Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1).
The checkpoint has the fixed-pass Inkling 2 Mini text topology, so the model
shares that architecture while owning its distinct packed checkpoint contract.

This package is **experimental reference support**, not a qualified serving or
benchmark path. It exists to preserve the exact native checkpoint semantics and
an independent oracle for future optimization work.

## Checkpoint layout

The released `inkling_packed_v1` files are the native 5.59 GB source artifact
and remain unchanged. Use source revision
`286650951c520d657809d1893a1bcf5b47047413` and the native decoder revision
`8296e2fd53ad9813ff9d2bec4fc12ff1be87781e` to produce the decoded
non-expert tensors. The checkpoint directory must contain:

```text
config.json
nonexpert.safetensors
packed/experts/codebook.safetensors
packed/experts/L00.safetensors
...
```

`Majorana1NativeCheckpoint` and `Majorana1ExactCheckpoint` read this exact
layout. `nonexpert=` can override the non-expert tensor path. The native
artifact is never re-quantized.

The VQ transcode, lossy 2–4-bit serving format, direct native-trellis product
kernels, and benchmark declarations from the research prototype are
intentionally not part of this reference surface. The native decoder
reconstructs the trellis and radix-12 Hadamard transform into FP16 scratch, so
it is slow and requires substantial memory.

## Compile and validate

Compile for WebGPU with the native checkpoint directory:

```sh
uv run --no-sync akas compile \
  --definition akas.models.majorana1:Majorana1 \
  --checkpoint build/majorana-1-native \
  --out build/majorana-1/program \
  --config '{"geometries":[[1,1],[1,32]],"max_requests":1,"max_context":131072,"provider":"webgpu"}'
```

The synthetic native codec checks run without a checkpoint. The independent
WebGPU decode qualification is opt-in:

```sh
AKAS_MAJORANA_WEBGPU=1 uv run --no-sync python -m pytest \
  tests/test_majorana_native.py -q
```

No canonical throughput, baseline comparison, or full-model qualification is
claimed for this experimental path.