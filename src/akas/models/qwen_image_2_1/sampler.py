"""Exact Qwen-Image-2.1 sigma schedule."""

from __future__ import annotations

import numpy as np


def sigmas(steps, image_seq_len):
    base_seq, max_seq = 256, 8192
    base_shift, max_shift, terminal = 0.5, 0.9, 0.02
    m = (max_shift - base_shift) / float(max_seq - base_seq)
    b = base_shift - m * base_seq
    mu = image_seq_len * m + b
    values = []
    for i in range(steps + 1):
        t = 1.0 - i / steps
        if t <= 0:
            values.append(0.0)
        else:
            values.append(float(np.exp(mu) / (np.exp(mu) + (1.0 / t - 1.0))))
    if steps > 1:
        scale = (1.0 - values[steps - 1]) / (1.0 - terminal)
        if np.isfinite(scale) and scale > 0:
            for i in range(steps):
                values[i] = 1.0 - (1.0 - values[i]) / scale
    values[steps] = 0.0
    return np.asarray(values, dtype=np.float32)
