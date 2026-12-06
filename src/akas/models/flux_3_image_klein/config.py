"""FLUX.3 Image Klein model and request configuration."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    denoiser: Path
    text: Path
    vae: Path
    id: str = "flux-3-image-klein"


@dataclass(frozen=True)
class Request:
    prompt: str = "a lovely cat holding a sign that says 'hello'"
    seed: int = 42
    steps: int = 16
