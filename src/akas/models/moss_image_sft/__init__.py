"""MOSS-Image-SFT native image generation."""

from .model import save_image
from akas.models.moss_image_sft.config import ModelSpec, Request
from akas.models.moss_image_sft.interface import compile_model, generate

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
