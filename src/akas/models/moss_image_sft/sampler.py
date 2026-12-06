"""MOSS-Image-SFT discrete flow sigma schedule."""

from __future__ import annotations

import numpy as np


def _time_snr_shift(alpha, t):
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def sigmas(steps, shift=5.0):
    values = []
    for i in range(steps):
        t = 999.0 - (999.0 / (steps - 1)) * i
        values.append(_time_snr_shift(shift, (t + 1) / 1000.0))
    values.append(0.0)
    return np.asarray(values, dtype=np.float32)
