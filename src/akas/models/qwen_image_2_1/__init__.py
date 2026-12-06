"""Qwen-Image-2.1 native image generation."""

from akas.models.diffusion import runtime_api

save_image = runtime_api().save_image
from akas.models.qwen_image_2_1.pipeline import (
    ModelSpec,
    Request,
    compile_model,
    generate,
)

QwenImage21Spec = ModelSpec
QwenImage21Request = Request
compile_qwen_image_2_1 = compile_model
generate_qwen_image_2_1 = generate

__all__ = [
    "QwenImage21Request",
    "QwenImage21Spec",
    "compile_qwen_image_2_1",
    "generate_qwen_image_2_1",
    "save_image",
]
