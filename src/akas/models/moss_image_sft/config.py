"""MOSS-Image-SFT model and request configuration."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    denoiser: Path
    text: Path
    vae: Path
    tokenizer: Path
    id: str = "moss-image-sft"


@dataclass(frozen=True)
class Request:
    prompt: str = "a lovely cat holding a sign that says 'hello'"
    negative: str = ""
    seed: int = 42
    steps: int = 50
    cfg: float = 3.0
