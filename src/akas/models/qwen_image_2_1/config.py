"""Qwen-Image-2.1 model and request configuration."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    denoiser: Path
    text: Path
    vae: Path
    id: str = "qwen-image-2.1"


@dataclass(frozen=True)
class Request:
    prompt: str = "a lovely cat holding a sign that says 'hello'"
    negative: str = ""
    seed: int = 42
    steps: int = 20
    cfg: float = 6.0
