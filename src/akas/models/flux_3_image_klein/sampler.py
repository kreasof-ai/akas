"""FLUX.3 Image Klein sigma schedule."""

from __future__ import annotations

import numpy as np


def sigmas(steps, shift=6.93):
    values = []
    for i in range(steps + 1):
        u = 1.0 - i / steps
        values.append(shift * u / (1.0 + (shift - 1.0) * u))
    return np.asarray(values, dtype=np.float32)
