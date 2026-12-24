# DFlash2 draft-head primitives

These HIP-only operations implement the DFlash2-specific pieces that are not
ordinary transformer projections:

- block-local two-tap dynamic convolution around the attention and FFN blocks;
- top-k candidate extraction and the predecessor/successor lattice;
- ancestor-masked tree attention for target verification;
- tree convolution journals and accepted-path KV/convolution commit;
- the ZE fixed-randomness lattice transform and the shared ZE/MZE certificate
  selector.

The proposer builds the best-first candidate tree from the device-produced
lattice. The target-side 16-token verification and the draft encoder remain
ordinary AKAS graph composition. Keep these kernels under the HIP provider
until a second backend supplies equivalent implementations; a graph compiled
for WebGPU must not silently claim DFlash2 support.

`dflash_ze_lattice` replaces each draft candidate distribution with normalized
`log Φβ(q; u)` weights before the existing tree builder runs. The certificate
operation uses the full-vocabulary Q6 head, applies the configured top-k/top-p
sampling filter, and selects either the exact prescribed ZE path or the longest
admissible MZE path on device. Its accepted-node, count, and emitted-token
outputs feed the existing commit and repair kernels; no host-side tree walk is
part of certificate selection.
