# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Temperature sampling and distribution-level speculative acceptance."""

import numpy as np


# DSPARK-EXPERIMENTAL
def probabilities(logits, temperature=1.0, *, top_k=0):
    """Return a stable categorical distribution for one logit row."""
    values = np.asarray(logits, dtype=np.float32)
    if values.ndim != 1 or not len(values):
        raise ValueError("sampling requires one nonempty logit row")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(top_k) is not int or not 0 <= top_k < len(values):
        raise ValueError("top-k must be between zero and the vocabulary size")
    if temperature == 0:
        result = np.zeros_like(values)
        result[int(np.argmax(values))] = 1.0
        return result
    scaled = values / np.float32(temperature)
    if top_k:
        keep = np.argpartition(scaled, -top_k)[-top_k:]
        mask = np.zeros(len(values), dtype=bool)
        mask[keep] = True
        scaled = np.where(mask, scaled, -np.float32(np.inf))
    scaled -= np.max(scaled)
    np.exp(scaled, out=scaled)
    total = np.sum(scaled, dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("sampling produced an invalid distribution")
    return (scaled / np.float32(total)).astype(np.float32, copy=False)


# DSPARK-EXPERIMENTAL
def draw(distribution, rng):
    """Draw one index from a normalized categorical distribution."""
    values = np.asarray(distribution, dtype=np.float32)
    if values.ndim != 1 or not len(values):
        raise ValueError("sampling requires one nonempty distribution")
    target = np.float32(rng.random()) * np.sum(values, dtype=np.float32)
    index = int(np.searchsorted(np.cumsum(values), target, side="right"))
    return min(index, len(values) - 1)


# DSPARK-EXPERIMENTAL
def sample(logits, *, temperature=1.0, rng=None):
    """Sample one token, returning the token and its distribution."""
    rng = np.random.default_rng() if rng is None else rng
    distribution = probabilities(logits, temperature)
    return draw(distribution, rng), distribution


# DSPARK-EXPERIMENTAL
def _draft_probability(candidate, token):
    if hasattr(candidate, "probability"):
        return candidate.probability(token)
    return float(candidate[token])


# DSPARK-EXPERIMENTAL
def _draft_distribution(candidate):
    if hasattr(candidate, "distribution"):
        return candidate.distribution()
    return candidate


# DSPARK-EXPERIMENTAL
def speculative_prefix(
    draft_tokens,
    draft_probabilities,
    target_logits,
    *,
    temperature=1.0,
    top_k=0,
    rng=None,
):
    """Accept a draft block while preserving the target's sampling distribution.

    ``target_logits[i]`` predicts sequence position ``i + 1`` and
    ``draft_probabilities[i]`` is the draft distribution for that same
    position. The returned commit count always equals the output length: the
    final correction/bonus token is emitted but not yet committed.
    """
    rng = np.random.default_rng() if rng is None else rng
    draft_tokens = list(map(int, draft_tokens))
    if len(draft_tokens) != len(draft_probabilities):
        raise ValueError("every draft token requires its proposal distribution")
    if len(target_logits) < len(draft_tokens) + 1:
        raise ValueError("verification is missing target distributions")
    target_cache = {}

    # DSPARK-EXPERIMENTAL
    def target_row(index):
        if index not in target_cache:
            if index >= len(target_logits):
                raise ValueError("verification is missing target distributions")
            target_cache[index] = probabilities(
                target_logits[index], temperature, top_k=top_k
            )
        return target_cache[index]

    accepted = []
    for index, token in enumerate(draft_tokens):
        target = target_row(index)
        if not 0 <= token < len(target):
            raise ValueError("draft token is outside the target vocabulary")
        q = float(_draft_probability(draft_probabilities[index], token))
        p = float(target[token])
        if q < 0 or p < 0:
            raise ValueError("invalid speculative probability")
        if q == 0:
            if p == 0:
                continue
            raise ValueError("draft assigned zero probability to its sampled token")
        if rng.random() < min(1.0, p / q):
            accepted.append(token)
            continue
        adjusted = np.maximum(
            target - _draft_distribution(draft_probabilities[index]), 0
        )
        total = float(np.sum(adjusted, dtype=np.float64))
        if total <= 0:
            correction = draw(target, rng)
        else:
            correction = draw(adjusted / np.float32(total), rng)
        return [*accepted, correction], len(accepted) + 1
    bonus = draw(target_row(len(draft_tokens)), rng)
    return [*accepted, bonus], len(accepted) + 1
