"""MOSS-Image-SFT native image generation."""

from akas.models.diffusion import runtime_api
from akas.models.moss_image_sft.config import ModelSpec, Request
from akas.models.moss_image_sft.interface import compile_model, generate

save_image = runtime_api().save_image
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
