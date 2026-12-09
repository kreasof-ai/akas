"""CUDA binding for native Majorana packed experts."""

from .definition import IMPLEMENTATIONS as _CHOICES


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "cuda")
