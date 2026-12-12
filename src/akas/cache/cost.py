"""Fetch-versus-recompute decisions for tiered KV checkpoints.

The latency model follows arXiv:2610.21500v1, Eq. (1):
``T_recompute = n / R`` and ``T_load = T0 + n*s/B``.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TierCost:
    bandwidth_bytes_per_second: float
    fixed_seconds: float = 0.0
    queue_seconds: float = 0.0
    upload_seconds: float = 0.0

    def __post_init__(self):
        if self.bandwidth_bytes_per_second <= 0:
            raise ValueError("tier bandwidth must be positive")
        for name in ("fixed_seconds", "queue_seconds", "upload_seconds"):
            if getattr(self, name) < 0:
                raise ValueError("tier time components must be nonnegative")

    @property
    def setup_seconds(self):
        return self.fixed_seconds + self.queue_seconds + self.upload_seconds


@dataclass(frozen=True)
class CostModel:
    prefill_tokens_per_second: float
    kv_bytes_per_token: float
    tiers: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.prefill_tokens_per_second <= 0:
            raise ValueError("prefill rate must be positive")
        if self.kv_bytes_per_token <= 0:
            raise ValueError("KV bytes per token must be positive")

    def recompute_seconds(self, tokens):
        return max(0, int(tokens)) / self.prefill_tokens_per_second

    def fetch_seconds(self, tier, tokens):
        cost = self.tiers.get(tier)
        if cost is None:
            return float("inf")
        return cost.setup_seconds + (
            max(0, int(tokens))
            * self.kv_bytes_per_token
            / cost.bandwidth_bytes_per_second
        )

    def break_even_bandwidth(self):
        return self.kv_bytes_per_token * self.prefill_tokens_per_second

    def minimum_tokens(self, tier):
        """Minimum cached tokens for a latency win at this tier's bandwidth."""
        cost = self.tiers.get(tier)
        if cost is None:
            return float("inf")
        bandwidth = cost.bandwidth_bytes_per_second
        threshold = self.break_even_bandwidth()
        if bandwidth <= threshold:
            return float("inf")
        if cost.setup_seconds == 0:
            return 0.0
        return (
            self.prefill_tokens_per_second
            * cost.setup_seconds
            / (1.0 - threshold / bandwidth)
        )

    def should_fetch(self, tier, tokens):
        tokens = max(0, int(tokens))
        if tokens == 0:
            return False
        return self.fetch_seconds(tier, tokens) < self.recompute_seconds(tokens)

    def queue_utilization(self, tier, tokens, arrival_rate):
        """Synchronous-loader utilization; values >= 1 have no steady state."""
        cost = self.tiers.get(tier)
        if cost is None:
            return float("inf")
        return (
            max(0.0, float(arrival_rate))
            * max(0, int(tokens))
            * self.kv_bytes_per_token
            / cost.bandwidth_bytes_per_second
        )