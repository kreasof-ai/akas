"""FLUX.3 Image Klein native image generation."""

from akas.models.diffusion import runtime_api

save_image = runtime_api().save_image
from akas.models.flux_3_image_klein.pipeline import (
    ModelSpec,
    Request,
    compile_model,
    generate,
)

Flux3ImageKleinSpec = ModelSpec
Flux3ImageKleinRequest = Request
compile_flux_3_image_klein = compile_model
generate_flux_3_image_klein = generate

__all__ = [
    "Flux3ImageKleinRequest",
    "Flux3ImageKleinSpec",
    "compile_flux_3_image_klein",
    "generate_flux_3_image_klein",
    "save_image",
]
