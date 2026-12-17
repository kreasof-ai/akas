# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Distribution-preserving temperature sampling for speculative decoding."""

import numpy as np

from akas.generation.sampling import draw, probabilities, speculative_prefix


# DSPARK-EXPERIMENTAL
def test_zero_temperature_is_argmax_and_seeded_sampling_is_repeatable():
    logits = np.array([1.0, 3.0, 2.0], dtype=np.float32)
    assert np.argmax(probabilities(logits, 0)) == 1
    first = np.random.default_rng(7)
    second = np.random.default_rng(7)
    assert draw(probabilities(logits, 1), first) == draw(
        probabilities(logits, 1), second
    )


# DSPARK-EXPERIMENTAL
def test_speculative_sampling_preserves_target_distribution():
    rng = np.random.default_rng(123)
    q = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    p = np.array([0.4, 0.4, 0.2], dtype=np.float32)
    logits = np.log(np.array([p, p], dtype=np.float32))
    counts = np.zeros(3, dtype=np.int64)
    for _ in range(20000):
        token = draw(q, rng)
        output, count = speculative_prefix([token], [q], logits, temperature=1, rng=rng)
        assert count == len(output)
        counts[output[0]] += 1
    observed = counts / counts.sum()
    np.testing.assert_allclose(observed, p, atol=0.015)


# DSPARK-EXPERIMENTAL
def test_top_k_distribution_keeps_only_the_requested_tokens():
    logits = np.array([1.0, 3.0, 2.0, 0.0], dtype=np.float32)
    distribution = probabilities(logits, 1, top_k=2)
    assert np.count_nonzero(distribution) == 2
    assert np.flatnonzero(distribution).tolist() == [1, 2]
    np.testing.assert_allclose(distribution.sum(), 1.0)


# DSPARK-EXPERIMENTAL
def test_speculative_rejection_uses_target_minus_draft_correction():
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    target = np.array([[0.0, 5.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float32)
    output, count = speculative_prefix(
        [0], [q], target, temperature=0, rng=np.random.default_rng(0)
    )
    assert output == [1]
    assert count == 1

    q = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    output, count = speculative_prefix(
        [1], [q], target, temperature=0, rng=np.random.default_rng(0)
    )
    assert output == [1, 2]
    assert count == 2
