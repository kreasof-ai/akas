"""Request lifecycle data shared by scheduling and serving."""

from dataclasses import dataclass, field
from threading import Event
import time


@dataclass
class Request:
    prompt: list[int]
    limit: int
    channel: object = None
    cancelled: Event = field(default_factory=Event)
    slot: int | None = None
    offset: int = 0
    output: list[int] = field(default_factory=list)
    published: int = 0
    cached_tokens: int = field(default=0, compare=False)
    cache_prompt_key: object = field(default=None, compare=False)
    cache_prompt_checkpoint: object = field(default=None, compare=False, repr=False)
    cache_stream: object = field(default=None, compare=False, repr=False)
    cache_parent: object = field(default=None, compare=False, repr=False)
    cache_interval: int | None = field(default=None, compare=False)
    cache_next_boundary: int = field(default=0, compare=False)
    submitted_at: float = field(default_factory=time.perf_counter, compare=False)
    dequeued_at: float | None = field(default=None, compare=False)
    admitted_at: float | None = field(default=None, compare=False)
    first_token_at: float | None = field(default=None, compare=False)
    finished_at: float | None = field(default=None, compare=False)
    stop_token_ids: tuple[int, ...] = field(default=(), compare=False)
    cache_tier: str | None = field(default=None, compare=False)
    restored_bytes: int = field(default=0, compare=False)
