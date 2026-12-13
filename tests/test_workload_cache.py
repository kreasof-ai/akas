"""Non-token checkpoint semantics and registered audio adapter boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest

from akas.cache import CacheConfig, WorkloadCache
from akas.models.qwen3_asr import Qwen3ASR
from akas.models.qwen3_asr.audio import CONV_FRAMES, CONV_ROWS, WINDOW_CHUNKS
from akas.models.voice_isolator import VoiceIsolator


def test_phase_identity_and_ssd_integrity(tmp_path):
    config = CacheConfig(ram_bytes=0, ssd_path=tmp_path / "store", ssd_bytes=1 << 20)
    index, weights = tmp_path / "index", tmp_path / "weights"
    index.write_bytes(b"first program")
    weights.write_bytes(b"first weights")
    device = SimpleNamespace(info={"provider": "cpu"})
    image = np.arange(12, dtype=np.float32).reshape(3, 4).T
    calls = []

    def open_cache():
        return WorkloadCache.for_forward(
            config, index=index, weights=[weights], device=device
        )

    def run(cache, pixels=image, *, seed=4, phase="encode"):
        def compute():
            calls.append(phase)
            return {"latent": np.array([1, 2], dtype=np.float16)}

        return cache.phase(
            phase,
            {"pixels": pixels, "seed": seed},
            {"latent": ((2,), "float16")},
            compute,
        )["latent"]

    cache = open_cache()
    run(cache)[:] = 0
    cache.close()
    cache = open_cache()
    np.testing.assert_array_equal(run(cache, image.copy()), [1, 2])
    assert len(calls) == 1 and cache.stat("ssd_hits") == 1
    (path,) = config.ssd_path.glob("*.akc")
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    np.testing.assert_array_equal(run(cache), [1, 2])
    assert cache.stat("restore_failures") == 1
    run(cache, image.copy().reshape(2, 6))
    run(cache, image.view("int32"))
    run(cache, seed=5)
    run(cache, phase="other")
    assert len(calls) == 6
    cache.close()
    for path in (weights, index):
        path.write_bytes(b"replacement")
        cache = open_cache()
        run(cache)
        assert cache.stat("misses") == 1
        cache.close()


def test_phase_lru_demotion_cost_and_invalid_output(tmp_path):
    cache = WorkloadCache(
        CacheConfig(
            ram_bytes=8, ssd_path=tmp_path, ssd_bytes=4096, ssd_fixed_seconds=1
        ),
        identity="example",
    )
    outputs = {"value": ((), "int32")}
    calls = []

    def get(i, seconds=None):
        def compute():
            calls.append(i)
            return {"value": np.array(i, dtype=np.int32)}

        return cache.phase(
            "feature", {"x": i}, outputs, compute, recompute_seconds=seconds
        )

    for i in (1, 2, 1, 3, 1):
        assert get(i)["value"] == i
    assert calls == [1, 2, 3]
    get(2, 0.001)
    assert cache.stat("recomputes") == 1
    assert cache.stat("ssd_hits") == 0
    get(2, 2)
    assert cache.stat("ssd_hits") == 1
    with pytest.raises(ValueError, match="layout"):
        cache.phase("bad", {}, outputs, lambda: {"value": np.zeros(1, np.int32)})
    with pytest.raises(ValueError, match="numeric"):
        cache.phase("bad", {"x": object()}, outputs, lambda: {})
    cache.close()


def test_causal_frame_reduction_resumes_only_compatible_boundaries(tmp_path):
    config = CacheConfig(ram_bytes=0, ssd_path=tmp_path, ssd_bytes=1 << 20)
    frames = np.arange(22, dtype=np.float32).reshape(-1, 2)
    initial = {"tail": np.zeros(2, np.float32), "sum": np.zeros(2, np.float32)}
    offsets = []

    def advance(state, block, offset):
        offsets.append(offset)
        for frame in block:
            state["sum"] += frame - state["tail"] * np.float32(0.25)
            state["tail"][:] = frame
        return state

    def run(x, chunk=4, gain=1):
        offsets.clear()
        return cache.reduce(
            "filter",
            x,
            initial,
            advance,
            chunk=chunk,
            units_per_second=100,
            inputs={"gain": gain},
        )

    cache = WorkloadCache(config, identity="filter-v1")
    run(frames)
    assert offsets == [0, 4, 8]
    cache.close()
    cache = WorkloadCache(config, identity="filter-v1")
    run(frames)
    assert not offsets
    branch = np.vstack((frames, [[1, 2]])).astype(np.float32)
    # The short final 3-frame launch cannot be used inside a longer request.
    result = run(branch)
    assert offsets == [8]
    branch[6, 1] += 1
    changed = run(branch)
    assert offsets == [4, 8]
    assert not np.array_equal(result["sum"], changed["sum"])
    expected = advance({k: v.copy() for k, v in initial.items()}, branch, 0)
    for key in expected:
        assert changed[key].tobytes() == expected[key].tobytes()
        assert not initial[key].any()
    run(branch, chunk=3)
    assert offsets == [0, 3, 6, 9]
    run(branch, gain=2)
    assert offsets == [0, 4, 8]
    initial["tail"][0] = 10
    run(branch)
    assert offsets == [0, 4, 8]
    cache.close()


def test_frame_spacing_obeys_state_budget():
    # Space for the terminal and one intermediate state, regardless of the
    # token scheduler's default 2048-token minimum.
    config = CacheConfig(ram_bytes=32)
    cache = WorkloadCache(config, identity="stream")
    offsets = []

    def advance(state, frames, start):
        offsets.append(start)
        return {"memory": state["memory"] + frames.sum(axis=0)}

    frames = np.ones((12, 4), dtype=np.float32)
    for value in (1, 2):
        offsets.clear()
        frames[-1] = value
        result = cache.reduce(
            "accumulate",
            frames,
            {"memory": np.zeros(4, np.float32)},
            advance,
            chunk=2,
            units_per_second=100,
        )
        assert np.all(result["memory"] == 11 + value)
    assert offsets == [6, 8, 10]
    cache.close()


def test_voice_isolator_caches_before_crossfade_and_recomputes_changed_window():
    model = VoiceIsolator.__new__(VoiceIsolator)
    model.config = SimpleNamespace(sample_rate=4, chunk_samples=8, overlap_seconds=0.5)
    model.cache = WorkloadCache(CacheConfig(), identity="offline")
    model._forwards = {8: None}
    calls = []

    def enhance(window):
        calls.append(window.copy())
        return window - window.mean()

    model._enhance = enhance
    samples = np.arange(14, dtype=np.float32)
    model.isolate(samples)
    samples[-1] += 1
    warm = model.isolate(samples)
    assert len(calls) == 3 and model.cache.stat("hits") == 1
    cold = model.isolate(samples, profile=True)
    assert len(calls) == 5
    np.testing.assert_array_equal(warm.voice, cold.voice)
    np.testing.assert_array_equal(warm.background, cold.background)
    model.cache.close()


def test_asr_caches_whole_mel_windows_before_language_conditioning():
    model = Qwen3ASR.__new__(Qwen3ASR)
    model.config = SimpleNamespace(width=3)
    model.cache = WorkloadCache(CacheConfig(), identity="speech")
    model.encoder_rows = [2 * CONV_ROWS, WINDOW_CHUNKS * CONV_ROWS]
    calls = []

    def encode(window, count, capacity, mark, profile):
        calls.append((len(window), capacity))
        return np.full((count, 3), window.mean(), dtype=np.float32)

    model._encode_window = encode
    size = WINDOW_CHUNKS * CONV_FRAMES
    mel = np.ones((size + 2, 4), np.float32)
    model._encode(mel, None, False)
    mel[-1] += 1
    actual = model._encode(mel, None, False)
    assert [n for n, _ in calls] == [size, 2, 2]
    np.testing.assert_array_equal(actual, model._encode(mel, None, True))
    model.cache.close()
