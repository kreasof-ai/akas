"""Portable CUDA implementations; no model-specific specialization."""

from .definition import IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple(c for c in _CHOICES if c.provider == "cuda")
