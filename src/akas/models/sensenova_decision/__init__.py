"""SenseNova Decision classification."""

from .config import SenseNovaConfig
from .interface import decision_chunk, probabilities
from .model import SenseNovaDecision
from .weights import SenseNovaCheckpoint

__all__ = [
    "SenseNovaConfig",
    "SenseNovaDecision",
    "SenseNovaCheckpoint",
    "decision_chunk",
    "probabilities",
]


def architecture_factory():
    from akas.models.elephant1.model import architecture

    return architecture
