"""Coordinate request scheduling over an explicit model adapter."""

from collections import deque
from threading import get_ident

from akas.config import EngineConfig
from akas.requests import Request
from akas.scheduling.scheduler import Scheduler


class Engine:
    """Owner-thread engine for greedy, length-bounded token-ID generation.

    The caller owns the Tensor device. The engine owns its model adapter;
    close the engine before closing that device. GPU batching is an adapter
    capability, so independent handles do not imply native batching.
    """

    def __init__(self, model, *, config=None, publish=None, cache=None):
        self.thread = get_ident()
        self.model = model
        self.config = config or EngineConfig()
        self.events = deque()
        self.closed = False
        selected = cache if cache is not None else self.config.cache
        self.cache = self._build_cache(selected) if selected is not None else None
        self.scheduler = Scheduler(
            model,
            publish if publish is not None else self.events.extend,
            prefill_chunk=self.config.prefill_chunk,
            prefill_requests=self.config.prefill_requests,
            prefill_token_budget=self.config.prefill_token_budget,
            decode_prefill_token_budget=self.config.decode_prefill_token_budget,
            prefill_priority=self.config.prefill_priority,
            lifecycle=self if self.cache is not None else None,
        )

    def _build_cache(self, selected):
        from akas.cache.manager import CacheConfig, CacheManager

        if isinstance(selected, dict):
            selected = CacheConfig(**selected)
        if isinstance(selected, CacheManager):
            return selected
        if not hasattr(selected, "build"):
            raise TypeError("cache must be a CacheConfig or CacheManager")
        executor = self.model
        if not hasattr(executor, "export_state"):
            executor = getattr(self.model, "target", None)
        if executor is None or not hasattr(executor, "export_state"):
            raise TypeError("cache requires an executor with per-slot state export")
        if isinstance(selected, CacheConfig):
            geometry = getattr(self.model, "prefill_geometry", None)
            chunk = self.config.prefill_chunk
            return selected.build(
                executor,
                owner=self.model,
                prefill_chunk=geometry(chunk) if geometry else chunk,
            )
        return selected.build(executor, owner=self.model)

    @classmethod
    def from_checkpoint(
        cls,
        definition,
        checkpoint,
        bundle,
        device,
        *,
        adapter=None,
        config=None,
        publish=None,
        cache=None,
        **options,
    ):
        """Load caller-selected resources and optionally adapt their request API."""
        model = definition(checkpoint, bundle, device, **options)
        try:
            scheduled = model if adapter is None else adapter(model)
            return cls(scheduled, config=config, publish=publish, cache=cache)
        except BaseException:
            model.close()
            raise

    def admit_request(self, request):
        if self.cache is None:
            request.slot = self.model.admit()
            request.offset = 0
            return request.slot, None
        return self.cache.admit_request(request)

    def checkpoint_request(self, request, token):
        if self.cache is not None:
            self.cache.checkpoint_request(request, token)

    def checkpoint_chunk(self, request, token, chunk):
        capture = getattr(self.cache, "checkpoint_chunk", None)
        if capture is not None:
            capture(request, token, chunk)

    def finish_request(self, request, *, cancelled=False):
        if self.cache is None:
            if request.slot is not None:
                self.model.release(request.slot)
            return
        self.cache.finish_request(request, cancelled=cancelled)

    def submit(self, prompt, *, max_tokens, stop_token_ids=()):
        prompt = list(prompt)
        if not prompt or any(
            type(token) is not int or token < 0 or token >= self.model.config.vocab
            for token in prompt
        ):
            raise ValueError("prompt must contain valid integer token IDs")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if len(prompt) + max_tokens > self.model.context:
            raise ValueError("generation exceeds context capacity")
        stops = tuple(stop_token_ids)
        if any(
            type(t) is not int or not 0 <= t < self.model.config.vocab for t in stops
        ):
            raise ValueError("invalid stop token IDs")
        request = Request(prompt, max_tokens, stop_token_ids=stops)
        self.scheduler.submit(request)
        return request

    def _check_thread(self):
        if get_ident() != self.thread:
            raise RuntimeError("engine must run on its owner thread")

    def step(self):
        self._check_thread()
        if self.closed:
            raise RuntimeError("engine is closed")
        return self.scheduler.turn()

    def cancel(self, request):
        request.cancelled.set()

    def run(self):
        self._check_thread()
        try:
            self.scheduler.run()
        finally:
            self.close()

    def close(self):
        self._check_thread()
        if self.closed:
            return
        self.scheduler.stopped.set()
        try:
            for request in (
                *self.scheduler.prefilling,
                *self.scheduler.decoding,
                *(request for request, _ in self.scheduler.ready),
            ):
                if request.slot is not None:
                    self.scheduler._finish(request, cancelled=True)
            self.scheduler.prefilling.clear()
            self.scheduler.decoding.clear()
            self.scheduler.ready.clear()
            self.scheduler.pending.clear()
        finally:
            try:
                if self.cache is not None:
                    self.cache.close()
            finally:
                self.model.close()
                self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
