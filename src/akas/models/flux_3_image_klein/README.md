# FLUX.3 Image Klein

`Flux3ImageKleinSpec` runs FLUX.3 Image Klein with a Q4_K_M denoiser, Qwen3-VL
text encoder, and FLUX.2 autoencoder. Text encoding, denoising, and VAE decode
are separate lazily loaded stages; weights are released after each stage.

The public interface is `compile_flux_3_image_klein` /
`generate_flux_3_image_klein`. The package follows the standard `config.py`,
`weights.py`, `model.py`, and `interface.py` layout.

```python
from pathlib import Path

import tensor

from akas.models.flux_3_image_klein import (
    Flux3ImageKleinRequest,
    Flux3ImageKleinSpec,
    compile_flux_3_image_klein,
    generate_flux_3_image_klein,
    save_image,
)

spec = Flux3ImageKleinSpec(
    denoiser=Path(
        "build/image-models/flux-3-image-klein/flux-3-image-klein-Q4_K_M.gguf"
    ),
    text=Path("build/image-models/flux-3-image-klein/Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
    vae=Path("build/image-models/flux-3-image-klein/vae/flux2-vae.safetensors"),
)
bundle = Path("build/flux-3-image-klein")
request = Flux3ImageKleinRequest(prompt="a lovely cat holding a sign that says 'hello'")

compile_flux_3_image_klein(spec, 512, request, bundle)
with tensor.Device(provider="cuda") as device:
    image = generate_flux_3_image_klein(spec, bundle, request, device=device)
save_image(bundle / "image.png", image)
```

`Flux3ImageKleinRequest` defaults to seed 42 and 16 Euler steps. Compilation
writes separate text, denoiser, and VAE bundles, plus `model.json`. At 2048²,
the VAE bundle is compiled for 1024² tiles and generation uses 0.5 overlap;
other resolutions use one VAE pass.

The returned image is an HWC float32 RGB array in `[0, 1]`. `save_image` writes
it directly. Model files must be staged locally as shown above; the paths are
not downloaded by this package.
