# Diffusion operations

These operations support fixed-shape latent diffusion transformers and image
autoencoders. They use NHWC image tensors and row-major token matrices. The CUDA
implementations are intentionally local to this family so existing LLM kernel
bodies and their qualification records remain unchanged.

- `conv2d`: implicit-GEMM 2-D convolution with OIHW filters and optional SiLU or
  approximate GELU epilogue.
- `group_norm`: NHWC GroupNorm with per-channel affine parameters.
- `diffusion_attention`: tiled online-softmax attention with GQA and optional causal
  masking.
- `diffusion_rope`: precomputed rotary frequencies with half-split or interleaved pairs.
- `modulate_indexed` / `gated_add_indexed`: per-token conditioning rows.
- `timestep_embedding`: sinusoidal timestep features and the two-layer SiLU MLP.

All arithmetic accumulates in FP32. Matrix products use FP16 operands with FP32
accumulation on CUDA. Independent NumPy references live in `validation.py`.

HIP currently has no registered implementations in this family; `hip.py` keeps the
provider inventory explicitly empty until portable kernels are qualified.