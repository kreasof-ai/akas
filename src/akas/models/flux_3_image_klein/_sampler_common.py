"""Schedulers, noise, and Euler updates for the L4 diffusion workload."""

from __future__ import annotations

import numpy as np


def time_snr_shift(alpha, t):
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def discrete_flow_sigmas(steps, shift):
    values = []
    for i in range(steps):
        t = 999.0 - (999.0 / (steps - 1)) * i
        values.append(time_snr_shift(shift, (t + 1) / 1000.0))
    values.append(0.0)
    return np.asarray(values, dtype=np.float32)


def flux_scheduler_sigmas(steps, image_seq_len, *, qwen21):
    if qwen21:
        base_seq, max_seq = 256, 8192
        base_shift, max_shift, terminal = 0.5, 0.9, 0.02
    else:
        base_seq, max_seq = 256, 4096
        base_shift, max_shift, terminal = 0.5, 1.15, 0.0
    m = (max_shift - base_shift) / float(max_seq - base_seq)
    b = base_shift - m * base_seq
    mu = image_seq_len * m + b
    sigmas = []
    for i in range(steps + 1):
        t = 1.0 - i / steps
        if t <= 0:
            sigmas.append(0.0)
        else:
            sigmas.append(float(np.exp(mu) / (np.exp(mu) + (1.0 / t - 1.0))))
    if terminal > 0 and steps > 1:
        scale = (1.0 - sigmas[steps - 1]) / (1.0 - terminal)
        if np.isfinite(scale) and scale > 0:
            for i in range(steps):
                sigmas[i] = 1.0 - (1.0 - sigmas[i]) / scale
    sigmas[steps] = 0.0
    return np.asarray(sigmas, dtype=np.float32)


def flux3_sigmas(steps, shift=6.93):
    values = []
    for i in range(steps + 1):
        u = 1.0 - i / steps
        values.append(shift * u / (1.0 + (shift - 1.0) * u))
    return np.asarray(values, dtype=np.float32)


def philox_randn(n, seed=42):
    """stable-diffusion.cpp's CUDA/Philox normal stream in flat memory order."""
    counter0 = np.full(n, 0, dtype=np.uint32)
    counter1 = np.zeros(n, dtype=np.uint32)
    counter2 = np.arange(n, dtype=np.uint32)
    counter3 = np.zeros(n, dtype=np.uint32)
    key0 = np.uint32(seed & 0xFFFFFFFF)
    key1 = np.uint32((seed >> 32) & 0xFFFFFFFF)
    m0, m1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    w0, w1 = np.uint32(0x9E3779B9), np.uint32(0xBB67AE85)
    for round_index in range(10):
        v1 = counter0.astype(np.uint64) * m0
        v2 = counter2.astype(np.uint64) * m1
        new0 = ((v2 >> np.uint64(32)).astype(np.uint32)) ^ counter1 ^ key0
        new1 = v2.astype(np.uint32)
        new2 = ((v1 >> np.uint64(32)).astype(np.uint32)) ^ counter3 ^ key1
        new3 = v1.astype(np.uint32)
        counter0, counter1, counter2, counter3 = new0, new1, new2, new3
        if round_index != 9:
            key0 = np.uint32(key0 + w0)
            key1 = np.uint32(key1 + w1)
    two_pow32_inv = np.float32(2.3283064e-10)
    two_pow32_inv_2pi = np.float32(2.3283064e-10 * 6.2831855)
    x = counter0.astype(np.float32)
    y = counter1.astype(np.float32)
    u = x * two_pow32_inv + np.float32(two_pow32_inv / 2)
    v = y * two_pow32_inv_2pi + np.float32(two_pow32_inv_2pi / 2)
    s = np.sqrt(np.float32(-2.0) * np.log(u)).astype(np.float32)
    return (s * np.sin(v)).astype(np.float32)


def latent_noise(shape, seed=42):
    """Generate NHWC noise matching stable-diffusion.cpp's flat memory order."""
    h, w, c = shape
    flat = philox_randn(h * w * c, seed)
    return flat.reshape(c, h, w).transpose(1, 2, 0).copy()


def euler_step(x, denoised, sigma, sigma_next):
    d = (x - denoised) / sigma
    return x + d * (sigma_next - sigma)
