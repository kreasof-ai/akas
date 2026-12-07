"""Elephant-1 decision model declarations."""

from .config import Elephant1Config, Elephant1VisionConfig
from .interface import (
    MAX_SLOTS,
    SLOT_LABELS,
    Elephant1Decision,
    RenderedQuestion,
    render_question,
    slot_token_ids,
)
from .model import Elephant1
from .weights import Elephant1Checkpoint

__all__ = [
    "Elephant1",
    "Elephant1Decision",
    "Elephant1Checkpoint",
    "Elephant1Config",
    "Elephant1VisionConfig",
    "MAX_SLOTS",
    "SLOT_LABELS",
    "RenderedQuestion",
    "render_question",
    "slot_token_ids",
]


def architecture_factory():
    from akas.models.elephant1.model import architecture

    return architecture
