# Dense vision operations

These fixed-shape operations cover static layout changes, spatial interpolation,
depthwise filtering, coordinate transformations, selection and deformable attention.
They use the same portable functional kernels on CUDA and WebGPU, with explicit
FP32 arithmetic. HIP registers the portable bindings from `kernel.py` through `hip.py`. The model uses the existing tiled projection/attention operations
for dense work, rather than a separate compiler or host-side neural-network path.
Sampling uses zero padding and half-pixel coordinates; resize uses border clamping.
Box-referenced attention with non-nominal point scales takes the actual stored
scale tensor. The nominal portable variant remains available for unscaled and
pose-reference geometry; checkpoint values must never be reconstructed from the
point counts for a release that stores its own scale buffer.
Separate reference-order box sampling and distribution expectation variants
normalize probabilities before accumulation and retain the normalized grid
coordinate arithmetic. They are explicit model candidates, not replacements
for the default qualified computations.
Each operation has an independent NumPy reference.

On CUDA the block-FP8 graph can also use BF16 tensor cores for the vision
tower. `aligned_attention` keeps probabilities in registers for 64-channel
heads and whole 128-patch tiles. `vision_linear_residual` adds the FP32 bias
and skip connection to the projection accumulator before storing the result.

`vision_rgb_patches` uses the CUDA BF16 contract. It reads packed RGB8 images
and writes the two identical temporal planes of a still image directly into
16×16 patches in 2×2 merge order. This avoids uploading expanded FP32 inputs.
The host reference checks exact BF16 agreement across random byte values.

