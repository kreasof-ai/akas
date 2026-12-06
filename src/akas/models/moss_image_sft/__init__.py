"""MOSS-Image-SFT native image generation."""

from akas.models.diffusion import runtime_api

save_image = runtime_api().save_image
from akas.models.moss_image_sft.pipeline import (
    ModelSpec,
    Request,
    compile_model,
    generate,
)

MOSSImageSFTSpec = ModelSpec
MOSSImageSFTRequest = Request
compile_moss_image_sft = compile_model
generate_moss_image_sft = generate

__all__ = [
    "MOSSImageSFTRequest",
    "MOSSImageSFTSpec",
    "compile_moss_image_sft",
    "generate_moss_image_sft",
    "save_image",
]
