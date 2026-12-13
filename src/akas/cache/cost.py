"""Fetch-versus-recompute decisions for tiered KV checkpoints.

The latency model follows arXiv:2610.21500v1, Eq. (1):
``T_recompute = n / R`` and ``T_load = T0 + n*s/B``.
"""

from dataclasses import dataclass, field
from math import ceil, isfinite, sqrt


def checkpoint_interval(
    tokens,
    *,
    chunk,
    snapshot_bytes,
    capacity_bytes,
    prefill_tokens_per_second,
    write_bandwidth,
    read_bandwidth,
    history_bytes_per_token=0.0,
    expected_hits=1.0,
    minimum=1,
):
    """Choose an aligned spacing, or zero for prompt/turn boundaries only.

    Capacity is the remaining budget after the terminal checkpoint. Under
    uniform divergence, moving the boundary forward by one token avoids one
    replay token but adds one token's immutable history to the fetch.
    """
    if (
        any(
            type(x) is not int or x <= 0
            for x in (tokens, chunk, snapshot_bytes, minimum)
        )
        or type(capacity_bytes) is not int
        or capacity_bytes < 0
        or not isfinite(history_bytes_per_token)
        or history_bytes_per_token < 0
        or any(
            not isfinite(x) or x <= 0
            for x in (
                prefill_tokens_per_second,
                write_bandwidth,
                read_bandwidth,
                expected_hits,
            )
        )
    ):
        raise ValueError("invalid checkpoint interval parameters")
    slots = capacity_bytes // snapshot_bytes
    saving = 1 / prefill_tokens_per_second - history_bytes_per_token / read_bandwidth
    if not slots or saving <= 0 or chunk >= tokens:
        return 0
    optimum = sqrt(
        2 * tokens * snapshot_bytes / (expected_hits * saving * write_bandwidth)
    )
    # floor((tokens-1)/spacing) intermediate snapshots must fit. Evaluate
    # both neighbours of the continuous optimum, including no snapshot.
    lower = max(ceil(minimum / chunk), ceil(tokens / ((slots + 1) * chunk)))
    steps = max(lower, int(optimum / chunk))
    candidates = (tokens, steps * chunk, (steps + 1) * chunk)

    def cost(interval):
        count, tail = divmod(tokens - 1, interval)
        replay = (count * interval * (interval - 1) + tail * (tail + 1)) / (2 * tokens)
        return (
            expected_hits * replay * saving + count * snapshot_bytes / write_bandwidth
        )

    best = min(candidates, key=cost)
    return best if best < tokens else 0


@dataclass(frozen=True)
class StreamingCost:
    """Steady-state batch restore model. Times in seconds, bandwidth in bytes/s."""

    # Effective pageable scatter calibration, including per-range dispatch.
    # See cache/README.md for the L40S measurement and deployment overrides.
    bulk_bandwidth: float = 7.25e9
    bulk_range_seconds: float = 17e-6
    staging_bandwidth: float = 8e9
    dma_bandwidth: float = 22e9
    prefill_tokens_per_second: float = 27000
    attention_seconds_per_pair: float = 3.8e-10
    setup_seconds: float = 0.004
    group_seconds: float = 0.0006
    margin_seconds: float = 0.002

    def __post_init__(self):
        if (
            any(not isfinite(x) or x < 0 for x in vars(self).values())
            or min(
                self.bulk_bandwidth,
                self.staging_bandwidth,
                self.dma_bandwidth,
                self.prefill_tokens_per_second,
            )
            <= 0
        ):
            raise ValueError("invalid layer streaming calibration")

    def estimate(self, groups, sequences, *, ssd_bandwidth, ranges=0):
        """Compare serial upload with two pinned buffers and one copy stream.

        groups: ordered (all KV bytes, file-backed subset) per layer group.
        sequences: (cached tokens, live queries) per actual forward row.
        ranges: number of synchronous upload calls on the bulk path.
        """
        if (
            not groups
            or not sequences
            or not isfinite(ssd_bandwidth)
            or ssd_bandwidth <= 0
            or ranges < 0
        ):
            raise ValueError("invalid layer streaming geometry")
        compute = 0.0
        for prefix, queries in sequences:
            if prefix < 0 or queries <= 0:
                raise ValueError("invalid continuation length")
            compute += queries / self.prefill_tokens_per_second
            compute += (
                queries * (prefix + (queries + 1) / 2) * self.attention_seconds_per_pair
            )
        bulk = compute + ranges * self.bulk_range_seconds
        staged = dma = executed = 0.0
        reusable = [0.0, 0.0]
        for i, (size, disk) in enumerate(groups):
            if not 0 <= disk <= size:
                raise ValueError("invalid file-backed KV size")
            io = disk / ssd_bandwidth
            bulk += io + size / self.bulk_bandwidth
            staged = max(staged, reusable[i % 2]) + io + size / self.staging_bandwidth
            dma = max(staged, dma) + size / self.dma_bandwidth
            reusable[i % 2] = dma
            executed = max(executed, dma) + compute / len(groups)
        stream = self.setup_seconds + len(groups) * self.group_seconds + executed
        return dict(
            bulk_seconds=bulk,
            stream_seconds=stream,
            compute_seconds=compute,
            predicted_saving_seconds=bulk - stream,
            worth_streaming=len(groups) > 1 and bulk - stream > self.margin_seconds,
        )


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
