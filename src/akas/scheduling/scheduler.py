"""Continuous admission and compact execution for request-owned model state."""

from collections import deque
from queue import Empty, Queue
from threading import Event
import time

from akas.profiling import forward, timed


class Scheduler:
    """Model-independent policy; engine implements admit/release/batch/decode.

    Stable cache slots are never execution row IDs. Prefill receives a bounded
    token budget each turn; decoding compacts its active requests every turn.
    """

    def __init__(
        self,
        engine,
        publish,
        *,
        prefill_chunk=32,
        prefill_requests=32,
        prefill_token_budget=None,
        decode_prefill_token_budget=None,
        prefill_priority=False,
        lifecycle=None,
    ):
        if prefill_chunk <= 0 or prefill_requests <= 0:
            raise ValueError("invalid prefill budget")
        self.engine = engine
        self.publish = publish
        geometry = getattr(engine, "prefill_geometry", None)
        self.prefill_chunk = (
            geometry(prefill_chunk) if geometry is not None else prefill_chunk
        )
        self.prefill_requests = prefill_requests
        if prefill_token_budget is not None and (
            type(prefill_token_budget) is not int or prefill_token_budget < 1
        ):
            raise ValueError("prefill token budget must be a positive integer")
        self.prefill_token_budget = prefill_token_budget
        if decode_prefill_token_budget is not None and (
            type(decode_prefill_token_budget) is not int
            or decode_prefill_token_budget < 1
        ):
            raise ValueError("decode prefill token budget must be a positive integer")
        self.decode_prefill_token_budget = decode_prefill_token_budget
        self.prefill_priority = bool(prefill_priority)
        self.lifecycle = lifecycle
        self.incoming = Queue()
        self.pending = deque()
        self.prefilling = deque()
        self.decoding = []
        # Completed prefills whose first token is held until the admitted
        # burst is fully prefilled.  This keeps decode intervals comparable
        # across requests instead of charging the first request for the rest
        # of the burst's queueing delay.
        self.ready = []
        self.stopped = Event()
        self.stats = dict(
            tokens=0,
            completed=0,
            cancelled=0,
            decode_rounds=0,
            prefill_rounds=0,
            decode_rows=0,
            padded_decode_rows=0,
            max_active=0,
            capacity_counts={},
            prefill_tokens=0,
            prompt_tokens_computed=0,
            max_prefill_tokens_per_turn=0,
            max_prefill_tokens_with_decoding=0,
        )

    def submit(self, request):
        if self.stopped.is_set():
            raise RuntimeError("scheduler stopped")
        self.incoming.put(request)

    @timed("finish")
    def _finish(self, request, *, cancelled=False, discard_state=False):
        if request.slot is not None:
            if self.lifecycle is None:
                self.engine.release(request.slot)
            else:
                self.lifecycle.finish_request(
                    request, cancelled=cancelled or discard_state
                )
            request.slot = None
        if request.finished_at is None:
            request.finished_at = time.perf_counter()
        self.stats["cancelled" if cancelled else "completed"] += 1

    @timed("admission")
    def _admit(self, request):
        request.dequeued_at = time.perf_counter()
        if self.lifecycle is None:
            request.slot = self.engine.admit()
            request.offset = 0
            token = None
        else:
            slot, token = self.lifecycle.admit_request(request)
            request.slot = slot
        request.admitted_at = time.perf_counter()
        return token

    @timed("prompt_checkpoint")
    def _checkpoint(self, request, token):
        if self.lifecycle is not None:
            self.lifecycle.checkpoint_request(request, token)

    def _emit(self, requests, tokens):
        return self._emit_sequences(requests, [[token] for token in tokens])

    @timed("emit")
    def _emit_sequences(self, requests, sequences):
        if len(requests) != len(sequences):
            raise ValueError("missing generated request result")
        events = []
        continuing = []
        for request, tokens in zip(requests, sequences):
            if not tokens or len(tokens) > request.limit - len(request.output):
                raise ValueError("invalid generated token count")
            stopped = False
            overrun = False
            if request.stop_token_ids:
                for end, token in enumerate(tokens, 1):
                    if token in request.stop_token_ids:
                        stopped = True
                        overrun = end < len(tokens)
                        tokens = tokens[:end]
                        break
            request.output.extend(tokens)
            self.stats["tokens"] += len(tokens)
            now = time.perf_counter()
            if request.first_token_at is None:
                request.first_token_at = now
            finished = stopped or len(request.output) >= request.limit
            if finished:
                request.finished_at = now
            # Publish the first token immediately. Later chunks amortize HTTP
            # overhead; they still contain actual newly generated token IDs.
            if (
                request.published == 0
                or len(request.output) - request.published >= 4
                or finished
            ):
                events.append(
                    (
                        request,
                        dict(
                            output_ids=list(request.output),
                            meta_info=dict(
                                prompt_tokens=len(request.prompt),
                                completion_tokens=len(request.output),
                                cached_tokens=request.cached_tokens,
                                cache_tier=request.cache_tier,
                                restored_bytes=request.restored_bytes,
                                finish_reason=(
                                    dict(type="stop", matched=tokens[-1])
                                    if stopped
                                    else dict(type="length", length=request.limit)
                                    if finished
                                    else None
                                ),
                            ),
                        ),
                    )
                )
                request.published = len(request.output)
            if finished:
                # A speculative batch may have advanced past the stop. Never
                # publish that state under the shorter visible token history.
                self._finish(request, discard_state=overrun)
            else:
                continuing.append(request)
        if events:
            self.publish(events)
        return continuing

    @timed("scheduler")
    def turn(self):
        while True:
            try:
                self.pending.append(self.incoming.get_nowait())
            except Empty:
                break
        self.decoding = [r for r in self.decoding if not self._cancel(r)]
        self.prefilling = deque(r for r in self.prefilling if not self._cancel(r))
        if self.ready:
            waiting = []
            for request, token in self.ready:
                if not self._cancel(request):
                    waiting.append((request, token))
            self.ready = waiting
        while (
            self.pending
            and len(self.decoding) + len(self.prefilling) + len(self.ready)
            < self.engine.capacity
        ):
            request = self.pending.popleft()
            if request.cancelled.is_set():
                continue
            token = self._admit(request)
            if request.offset == len(request.prompt):
                if token is None:
                    self._finish(request, cancelled=True)
                    raise ValueError("cached full prompt has no next token")
                if self.prefill_priority:
                    self.ready.append((request, token))
                else:
                    self.decoding.extend(self._emit([request], [token]))
            else:
                self.prefilling.append(request)
        self.stats["max_active"] = max(
            self.stats["max_active"],
            len(self.decoding) + len(self.prefilling) + len(self.ready),
        )
        # Prefill-priority turns drain the admitted burst before resuming
        # decode.  Otherwise the first request's decode interval includes the
        # entire remaining prefill burst, which makes the burst metric report
        # prefill queueing rather than steady-state decode throughput.  First
        # tokens are held at the same barrier below, so every request's decode
        # interval starts with the same post-prefill decode wave.
        if self.decoding and not (self.prefill_priority and self.prefilling):
            count = len(self.decoding)
            capacity = 1 << (count - 1).bit_length()
            self.stats["decode_rounds"] += 1
            self.stats["decode_rows"] += count
            self.stats["padded_decode_rows"] += capacity - count
            counts = self.stats["capacity_counts"]
            counts[str(capacity)] = counts.get(str(capacity), 0) + 1
            if hasattr(self.engine, "decode_many"):
                sequences = self.engine.decode_many(self.decoding)
                self.decoding = self._emit_sequences(self.decoding, sequences)
            else:
                tokens = forward(
                    "decode",
                    capacity,
                    count,
                    self.engine.decode,
                    [r.slot for r in self.decoding],
                    [r.output[-1] for r in self.decoding],
                )
                self.decoding = self._emit(self.decoding, tokens)
        if self.prefilling:
            selected, sequences = [], []
            budget = self.prefill_token_budget
            remaining = (
                budget
                if budget is not None
                else self.prefill_chunk * self.prefill_requests
            )
            with_decoding = bool(self.decoding)
            if with_decoding and self.decode_prefill_token_budget is not None:
                remaining = min(remaining, self.decode_prefill_token_budget)
            while (
                self.prefilling and len(selected) < self.prefill_requests and remaining
            ):
                request = self.prefilling.popleft()
                count = min(
                    self.prefill_chunk, remaining, len(request.prompt) - request.offset
                )
                selected.append(request)
                sequences.append(
                    request.prompt[request.offset : request.offset + count]
                )
                remaining -= count
            live_tokens = sum(map(len, sequences))
            try:
                if hasattr(self.engine, "prefill_batch"):
                    tokens = forward(
                        "prefill",
                        len(selected),
                        live_tokens,
                        self.engine.prefill_batch,
                        selected,
                        sequences,
                        self.prefill_chunk,
                    )
                else:
                    batch = self.engine.batch(len(selected), self.prefill_chunk)
                    tokens = batch.run([r.slot for r in selected], sequences)
            except BaseException:
                # Keep selected requests owned until shutdown releases them.
                self.prefilling.extendleft(reversed(selected))
                raise
            self.stats["prefill_rounds"] += 1
            self.stats["prefill_tokens"] += live_tokens
            self.stats["prompt_tokens_computed"] += live_tokens
            self.stats["max_prefill_tokens_per_turn"] = max(
                self.stats["max_prefill_tokens_per_turn"], live_tokens
            )
            if with_decoding:
                self.stats["max_prefill_tokens_with_decoding"] = max(
                    self.stats["max_prefill_tokens_with_decoding"], live_tokens
                )
            finished = []
            first = []
            for request, sequence, token in zip(selected, sequences, tokens):
                request.offset += len(sequence)
                if request.offset == len(request.prompt):
                    finished.append(request)
                    first.append(token)
                    self._checkpoint(request, token)
                else:
                    self.prefilling.append(request)
                    capture = getattr(self.lifecycle, "checkpoint_chunk", None)
                    if capture is not None:
                        capture(request, token, self.prefill_chunk)
            if self.prefill_priority:
                self.ready.extend(zip(finished, first))
            else:
                self.decoding.extend(self._emit(finished, first))
        if self.prefill_priority and not self.prefilling and self.ready:
            ready, self.ready = self.ready, []
            self.decoding.extend(
                self._emit(
                    [request for request, _ in ready], [token for _, token in ready]
                )
            )
        return bool(self.pending or self.prefilling or self.decoding or self.ready)

    def _cancel(self, request):
        if not request.cancelled.is_set():
            return False
        self._finish(request, cancelled=True)
        return True

    def run(self):
        try:
            while not self.stopped.is_set():
                if not self.turn():
                    try:
                        self.pending.append(self.incoming.get(timeout=0.01))
                    except Empty:
                        pass
        finally:
            for request in (
                *self.prefilling,
                *self.decoding,
                *(request for request, _ in self.ready),
            ):
                if request.slot is not None:
                    self._finish(request, cancelled=True)
