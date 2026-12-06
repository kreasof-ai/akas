# Qwen-Image-2.1

`QwenImage21Spec` runs Qwen-Image-2.1 with a Q4_K_M denoiser, Qwen3-VL text
encoder, and Wan VAE. Text encoding, denoising, and VAE decode are separate
lazily loaded stages; weights are released after each stage.

The public interface is `compile_qwen_image_2_1` / `generate_qwen_image_2_1`.
The package follows the standard `config.py`, `weights.py`, `model.py`, and
`interface.py` layout.

```python
from pathlib import Path

import tensor

from akas.models.qwen_image_2_1 import (
    QwenImage21Request,
    QwenImage21Spec,
    compile_qwen_image_2_1,
    generate_qwen_image_2_1,
    save_image,
)

spec = QwenImage21Spec(
    denoiser=Path("build/image-models/qwen-image-2.1/qwen-image-2.1-Q4_K_M.gguf"),
    text=Path("build/image-models/qwen-image-2.1/Qwen3-VL-8B-Instruct-Q4_K_M.gguf"),
    vae=Path(
        "build/image-models/qwen-image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors"
    ),
)
bundle = Path("build/qwen-image-2.1")
request = QwenImage21Request(prompt="a lovely cat holding a sign that says 'hello'")

compile_qwen_image_2_1(spec, 512, request, bundle)
with tensor.Device(provider="cuda") as device:
    image = generate_qwen_image_2_1(spec, bundle, request, device=device)
save_image(bundle / "image.png", image)
```

`QwenImage21Request` defaults to seed 42, 20 Euler steps, and CFG 6.0. The
negative prompt defaults to an empty string. Compilation writes separate text,
negative text, denoiser, negative denoiser, and VAE bundles, plus `model.json`.
At 2048², the VAE bundle is compiled for 1024² tiles and generation uses 0.5
overlap; other resolutions use one VAE pass.

The returned image is an HWC float32 array in `[0, 1]` with four channels.
`save_image` writes it directly. Model files must be staged locally as shown
above; the paths are not downloaded by this package.
