# SealKV K4V4 KV

SealKV K4V4 stores each attention head's cache as a 128-token BF16 sink, a
256-token BF16 ring window, and a sealed middle of complete 16-token blocks.
Sealed blocks use the SealKV construction: a randomized Hadamard rotation
(RHT), an INT4 per-channel block mean with one BF16 scale per block, a BF16
per-token residual scale, and a 4-bit CPTC trellis stream over the shared
L=10 codebook. A two-pass circular Viterbi search picks each 64-value token's
symbols. K and V use separate payloads and metadata; the mean record reserves
72 bytes per role per block (144 bytes per K/V block including padding), which
keeps the K4V4 bit accounting at 4.41 bits/value for 128-channel heads.

This provider requires 64-channel heads, matching LFM2.  Prefill executes in
compiled chunks (for example 512, 1024, or 2048 tokens) and carries the exact
SealKV state from one chunk to the next; the compiled state capacity, not the
chunk size, is the context limit.  Each chunk seals its new complete blocks
directly from that chunk's dense K/V, normalized to the same BF16 precision as
the ring so crossing and interior blocks produce identical payloads.  Mixed
prefill attention then reads the compressed prefix from SealKV and the current
chunk directly from its dense K/V, so there is no full-prefix dense
materialization and no chunk re-encoding at a boundary by default.

On CUDA, `attention.decoded_kv=true` selects a staged alternative for mixed
chunks of at least 512 rows and aligned capacities (multiples of 512, at
least 4096). `sealkv_stage` decodes the live prefix once per KV head, appends
the rotated current chunk, and clears padding through the last tile. Causal
tensor-core attention shares these FP16 rows across query tiles. Two scratch
buffers are reused across layers; their combined capacity is
`4 * slots * kv_heads * capacity * depth` bytes. Neither is checkpointed.
`akas.benchmarking.scaling.staged_prefill_cost` models padded compute and
logical traffic separately from the assumed fraction that reaches DRAM.

For a batch of one, `Q` new tokens after a prefix of `P` visit
`Q*P + Q*(Q+1)/2` useful pairs. Multiply by `4*layers*query_heads*depth`
for QK and PV FLOP. The staged schedule rounds each query tile's causal
extent up to four key tiles; the cost function counts these issued FLOP
and the corresponding tiled FP16 K/V reads separately. Its time model is

```
seconds = Q * base_seconds_per_token + stage_bytes / stage_bytes_per_second
        + max(issued_flops / attention_flops_per_second,
              kv_tile_bytes * miss_fraction / dram_bytes_per_second)
```

Use the sum of captured non-attention, non-staging kernels for the base,
including the sealer. The staging rate can include decode work. Holding
the base fixed and using hardware peaks gives an optimistic bound for
attention-only changes. For a dense start the staging term vanishes;
use its own tile geometry and measured base. For sparse FP8 models, a
cold launch accessing `E` distinct layer/expert pairs with three one-byte
matrices of shape `width × intermediate` needs at least
`3*E*width*intermediate` bytes of expert weights before scales. This
traffic is already included in a measured base; do not add it twice.

Decode reads the compressed cache directly. The grouped FP32 kernel unpacks
32 keys at a time into shared memory. The tensor-core candidate stages sealed
tiles through a packed payload tile and a shared codebook; dense sink/ring
tiles bypass the payload. Both feed the same online-softmax partials to the
merge. The selected implementation depends on full-context qualification,
not just the requested decode precision. WebGPU has no SealKV provider.

The codec owns `cache_write`, the `seal` block sealer, prefill `attention`,
decode `attention_partial`, and the `rht` operation. Decode invokes `seal`
before `cache_write` at a 16-token ring boundary, using the warp-parallel
Viterbi sealer; `cache_write` then writes the dense sink/ring value. LFM2 uses
`rht` to rotate Q after RoPE and to unrotate the attention output before the
output projection. Long prefill chunks rotate K/V once before `seal` and
`cache_write`; shorter writes rotate in `cache_write`, so FP8 projection
weights do not need to be rewritten.

## File roles

| File | Responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Public `FORMAT` export. |
| [definition.py](definition.py) | Storage geometry, providers, operation registrations, RHT ABI. |
| [kernel.py](kernel.py) | RHT, Viterbi encoder, block sealer, cache reads and attention. |
| [cuda.py](cuda.py) | CUDA binding and capability inventory. |
| [webgpu.py](webgpu.py) | Explicit unsupported backend declaration. |
| [hip.py](hip.py) | Explicit unsupported backend declaration. |
| [validation.py](validation.py) | Independent host codec, encoder and attention references. |

## Validation

`cache_write`, `attention`, `attention_partial`, and `rht` use independent host
references. Cache writes compare decoded K/V values and exact seal watermarks;
attention compares the full softmax result against the host decode of the same
stored bytes. The host Viterbi mirrors the device two-pass search.
