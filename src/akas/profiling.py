"""Opt-in owner-thread spans for continuous serving, independent of the compiler."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from functools import wraps
import time


_current = ContextVar("akas_phase_profile", default=None)


def timed(name):
    """Attribute nested synchronous work once, even across cache demotions."""

    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            profile = _current.get()
            if profile is None:
                return fn(*args, **kwargs)
            with profile.span(name):
                return fn(*args, **kwargs)

        return wrapped

    return decorate


def _overlap(left, right):
    """Intersection of two ordered, internally disjoint stream timelines."""
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


class PhaseProfile:
    """Trace live CUDA graphs and KV uploads on their respective streams.

    Unlike a repeated microbenchmark, every launch advances a real session.
    Resolve the events only after the normal synchronous prediction readback.
    """

    def __init__(self, device=None):
        self.device = device
        self._stack = []
        self._events = []
        self._phase = None
        self._calls = Counter()
        self._inclusive = Counter()
        self._exclusive = Counter()
        self._cuda = Counter()
        self._batches = {}

    @contextmanager
    def active(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)
            self._release()

    @contextmanager
    def span(self, name):
        self._stack.append(0.0)
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self._calls[name] += 1
            self._inclusive[name] += elapsed
            self._exclusive[name] += elapsed - self._stack.pop()
            if self._stack:
                self._stack[-1] += elapsed

    def _mark(self, stream):
        event = ct.c_void_p()
        call = self.device.driver.call
        call("cuEventCreate", ct.byref(event), 0)
        self._events.append(event)
        call("cuEventRecord", event, stream)
        return event

    def _release(self):
        while self._events:
            self.device.driver.call("cuEventDestroy_v2", self._events.pop())

    def _resolve(self):
        if not self._events:
            return 0.0
        origin = self._events[0]

        def offset(event):
            ms = ct.c_float()
            self.device.driver.call("cuEventElapsedTime", ct.byref(ms), origin, event)
            return ms.value / 1000

        graph, upload = [], []
        for stream, start, end in self._ranges:
            target = graph if stream == "graph" else upload
            target.append((offset(start), offset(end)))
        seconds = sum(b - a for a, b in graph)
        self._cuda[self._phase + "_graph"] += seconds
        self._cuda["kv_upload"] += sum(b - a for a, b in upload)
        self._cuda["kv_graph_overlap"] += _overlap(graph, upload)
        self._calls[self._phase + "_graph"] += len(graph)
        self._calls["kv_upload"] += len(upload)
        return seconds

    def forward(self, name, capacity, tokens, fn, *args):
        self._phase = name
        self._ranges = []
        try:
            with self.span(name):
                start = time.perf_counter()
                result = fn(*args)
                elapsed = time.perf_counter() - start
            gpu = self._resolve()
            key = f"{name}_b{capacity}"
            row = self._batches.setdefault(key, Counter())
            row.update(calls=1, tokens=tokens, wall_seconds=elapsed, graph_seconds=gpu)
            return result
        finally:
            self._phase = None
            self._release()

    def report(self):
        return dict(
            calls=dict(self._calls),
            inclusive_seconds=dict(self._inclusive),
            exclusive_seconds=dict(self._exclusive),
            cuda_seconds=dict(self._cuda),
            scheduler_batches={k: dict(v) for k, v in self._batches.items()},
        )


def forward(name, capacity, tokens, fn, *args):
    profile = _current.get()
    if profile is None:
        return fn(*args)
    return profile.forward(name, capacity, tokens, fn, *args)


def graph_launch(graph):
    profile = _current.get()
    if profile is None or profile._phase is None or profile.device is None:
        return graph.launch()
    stream = profile.device.stream
    start = profile._mark(stream)
    graph.launch()
    profile._ranges.append(("graph", start, profile._mark(stream)))


@contextmanager
def kv_upload(stream):
    profile = _current.get()
    if profile is None or profile._phase is None or profile.device is None:
        yield
        return
    start = profile._mark(stream)
    yield
    profile._ranges.append(("upload", start, profile._mark(stream)))
