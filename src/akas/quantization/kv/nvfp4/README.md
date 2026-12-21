# NVFP4 KV

Packed E2M1 key/value storage with one E4M3 scale per 16 channels. The layout
matches the block-scaled FP4 KV format used by the optimized Qwen4 baselines:
`[slots, heads, capacity, channels // 2]` payload bytes followed by
`[slots, heads, capacity, channels // 16]` scale bytes. The low nibble stores
the even channel. Scales use the E4M3 encoding of `clamp(amax / 6, 2^-9, 448)`.

CUDA reads decode values and scales in the attention kernel. Writes quantize
post-normalization/post-RoPE K and V rows directly into the packed cache.
WebGPU has no NVFP4 KV provider.

| File | Purpose |
| --- | --- |
| [__init__.py](__init__.py) | Public `FORMAT` export. |
| [definition.py](definition.py) | Storage layout, operation ABI, and registrations. |
| [kernel.py](kernel.py) | Portable E2M1/E4M3 codec and standalone pair conversion. |
| [cuda.py](cuda.py) | CUDA binding and pair encode/decode factories. |
| [webgpu.py](webgpu.py) | Explicit unsupported backend declaration. |
| [hip.py](hip.py) | Explicit unsupported backend declaration. |
| [validation.py](validation.py) | Independent host encode/decode references. |
