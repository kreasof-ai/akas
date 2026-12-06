# MOSS-Image-SFT

`MOSSImageSFTSpec` runs MOSS-Image-SFT with a Q4_K_M denoiser, Qwen3.5 text
encoder, and FLUX.2 autoencoder. Text encoding, denoising, and VAE decode are
separate lazily loaded stages; weights are released after each stage.

The public interface is `compile_moss_image_sft` / `generate_moss_image_sft`.
The package follows the standard `config.py`, `weights.py`, `model.py`, and
`interface.py` layout.

```python
from pathlib import Path

import tensor

from akas.models.moss_image_sft import (
    MOSSImageSFTRequest,
    MOSSImageSFTSpec,
    compile_moss_image_sft,
    generate_moss_image_sft,
    save_image,
)

spec = MOSSImageSFTSpec(
    denoiser=Path("build/image-models/moss-image-sft/MOSS-Image-SFT-Q4_K_M.gguf"),
    text=Path("build/image-models/moss-image-sft/Qwen3.5-9B-Q4_K_M.gguf"),
    vae=Path(
        "build/image-models/moss-image-sft/vae/diffusion_pytorch_model.safetensors"
    ),
    tokenizer=Path("build/image-models/moss-image-sft/tokenizer/tokenizer.json"),
)
bundle = Path("build/moss-image-sft")
request = MOSSImageSFTRequest(prompt="a lovely cat holding a sign that says 'hello'")

compile_moss_image_sft(spec, 512, request, bundle)
with tensor.Device(provider="cuda") as device:
    image = generate_moss_image_sft(spec, bundle, request, device=device)
save_image(bundle / "image.png", image)
```

`MOSSImageSFTRequest` defaults to seed 42, 50 Euler steps, and CFG 3.0. The
negative prompt defaults to an empty string. Compilation writes separate text,
negative text, denoiser, negative denoiser, and VAE bundles, plus `model.json`.
At 2048², the VAE bundle is compiled for 1024² tiles and generation uses 0.5
overlap; other resolutions use one VAE pass.

The returned image is an HWC float32 RGB array in `[0, 1]`. `save_image` writes
it directly. Model files must be staged locally as shown above; the paths are
not downloaded by this package.
