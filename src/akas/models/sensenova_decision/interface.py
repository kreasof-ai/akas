"""Read probabilities for the active answer codes only."""

import numpy as np


def decision_chunk(executor, tokens):
    """A bidirectional decision must fit in a single compiled forward."""
    chunk = executor.prefill_geometry(tokens)
    if tokens < 1 or tokens > chunk:
        raise ValueError("Decision exceeds the largest compiled prompt")
    return chunk


def probabilities(logits, choices):
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (255,) or not 1 <= choices <= 255:
        raise ValueError("Expected 255 logits and 1 to 255 active codes")
    active = values[:choices]
    scores = np.exp(active - active.max())
    return scores / scores.sum()
