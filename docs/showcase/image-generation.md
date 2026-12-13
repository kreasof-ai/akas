# Image generation on NVIDIA L4

[All showcases](README.md)

Native Q4_K_M denoisers with each model's required text encoder and VAE on the
NVIDIA L4. Each showcase uses one request at 512², 1024² and 2048² with seed 42
and the prompt `a lovely cat holding a sign that says 'hello'`. Latency covers
text encoding, denoising and VAE decode; initial model loads, weight uploads
and compilation are excluded. The baseline is stable-diffusion.cpp `f036d77`
with `--offload-to-cpu`. At 2048², both runtimes use 1024² VAE tiles with 0.5
overlap. RGB mean absolute error is shown as a numerical difference metric,
not a perceptual-quality score.

## Qwen-Image-2.1

**Q4_K_M denoiser · NVIDIA L4 (23,034 MiB) · CUDA · 20 Euler steps · CFG 6.0**

[Model package](../../src/akas/models/qwen_image_2_1/) with the Qwen3-VL text encoder
and Wan VAE.

![Qwen-Image-2.1 latency across 512, 1024 and 2048 output resolutions on NVIDIA L4, comparing AKAS and stable-diffusion.cpp.](../assets/image-generation/qwen-image-2.1/latency.svg)

![Qwen-Image-2.1 output comparison: stable-diffusion.cpp on the left and AKAS on the right at 512, 1024 and 2048 resolution.](../assets/image-generation/qwen-image-2.1/outputs.png)

<details>
<summary>Latency and output difference</summary>

| Output resolution | AKAS latency s | stable-diffusion.cpp latency s | RGB MAE |
| ---: | ---: | ---: | ---: |
| 512² | 55.2 | 61.5 | 0.05697 |
| 1024² | 346.8 | 147.6 | 0.03221 |
| 2048² | 1741.8 | 564.8 | 0.04141 |

</details>

## FLUX.3 Image Klein

**Q4_K_M denoiser · NVIDIA L4 (23,034 MiB) · CUDA · 16 Euler steps**

[Model package](../../src/akas/models/flux_3_image_klein/) with the Qwen3-VL text
encoder and FLUX.2 autoencoder.

![FLUX.3 Image Klein latency across 512, 1024 and 2048 output resolutions on NVIDIA L4, comparing AKAS and stable-diffusion.cpp.](../assets/image-generation/flux-3-image-klein/latency.svg)

![FLUX.3 Image Klein output comparison: stable-diffusion.cpp on the left and AKAS on the right at 512, 1024 and 2048 resolution.](../assets/image-generation/flux-3-image-klein/outputs.png)

<details>
<summary>Latency and output difference</summary>

| Output resolution | AKAS latency s | stable-diffusion.cpp latency s | RGB MAE |
| ---: | ---: | ---: | ---: |
| 512² | 15.6 | 31.8 | 0.00981 |
| 1024² | 72.0 | 74.5 | 0.00484 |
| 2048² | 446.0 | 324.1 | 0.00692 |

</details>

## MOSS-Image-SFT

**Q4_K_M denoiser · NVIDIA L4 (23,034 MiB) · CUDA · 50 Euler steps · CFG 3.0**

[Model package](../../src/akas/models/moss_image_sft/) with the Qwen3.5 text encoder
and FLUX.2 autoencoder.

![MOSS-Image-SFT latency across 512, 1024 and 2048 output resolutions on NVIDIA L4, comparing AKAS and stable-diffusion.cpp.](../assets/image-generation/moss-image-sft/latency.svg)

![MOSS-Image-SFT output comparison: stable-diffusion.cpp on the left and AKAS on the right at 512, 1024 and 2048 resolution.](../assets/image-generation/moss-image-sft/outputs.png)

<details>
<summary>Latency and output difference</summary>

| Output resolution | AKAS latency s | stable-diffusion.cpp latency s | RGB MAE |
| ---: | ---: | ---: | ---: |
| 512² | 89.3 | 162.0 | 0.08609 |
| 1024² | 477.9 | 565.8 | 0.07627 |
| 2048² | 3151.3 | 2782.7 | 0.07430 |

</details>

The figures are rendered from the local image benchmark report by
`python -m tools.image_showcase`.
