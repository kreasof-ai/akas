# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""One speculative decoding coordinator for any proposal implementation."""

import numpy as np

from akas.generation.sampling import draw, probabilities, speculative_prefix
from akas.generation.speculative.acceptance import accepted_prefix
from akas.models.contracts import Capabilities


# DSPARK-EXPERIMENTAL
class SpeculativeDecoder:
    capabilities = Capabilities(native_batch=True, speculative=True)

    # DSPARK-EXPERIMENTAL
    def __init__(
        self,
        target,
        proposer,
        *,
        window=4,
        replay=None,
        capture=False,
        deferred=False,
        temperature=0.0,
        seed=None,
        sampling_top_k=0,
        allow_greedy=False,
    ):
        if type(window) is not int or window < 2:
            raise ValueError("speculative window must contain at least two tokens")
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if type(allow_greedy) is not bool:
            raise ValueError("allow_greedy must be a boolean")
        if (
            type(sampling_top_k) is not int
            or not 0 <= sampling_top_k < target.config.vocab
        ):
            raise ValueError("target sampling top-k must fit the vocabulary")
        self.target, self.proposer = target, proposer
        self.window, self.replay = window, replay
        self.capture, self.rounds = capture, {}
        if deferred and not capture:
            raise ValueError("deferred state requires a captured greedy round")
        self.deferred = deferred
        self.allow_greedy = allow_greedy
        self.capacity, self.context, self.config = (
            target.capacity,
            target.context,
            target.config,
        )
        self.stats = dict(rounds=0, request_rounds=0, proposed=0, accepted=0, emitted=0)
        self.sampling_top_k = sampling_top_k
        self.set_sampling(temperature, seed)

    # DSPARK-EXPERIMENTAL
    def set_sampling(self, temperature, seed=None):
        """Configure target sampling and the paired draft, if it supports it."""
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if temperature == 0 and not self.allow_greedy:
            raise ValueError(
                "greedy speculative decoding requires explicit allow_greedy=True"
            )
        self.temperature = float(temperature)
        self._rng = np.random.default_rng(seed)
        configure = getattr(self.proposer, "set_sampling", None)
        if configure is not None:
            configure(
                self.temperature,
                None
                if seed is None
                else np.random.SeedSequence(seed).generate_state(1)[0],
            )

    def admit(self):
        slot = self.target.admit()
        try:
            self.proposer.admit(slot)
        except BaseException:
            self.target.release(slot)
            raise
        return slot

    def release(self, slot):
        self.target.release(slot)
        self.proposer.release(slot)

    def retain(self, slot):
        """Retain verifier state and drop disposable proposal state."""
        generation = self.target.retain(slot)
        self.proposer.release(slot)
        return generation

    def reclaim(self, slot, generation):
        self.target.reclaim(slot, generation)
        self.proposer.admit(slot)
        return slot

    def discard_retained(self, slot, generation):
        self.target.discard_retained(slot, generation)

    def export_cache_state(self, slot):
        export = getattr(self.proposer, "cache_state", None)
        if export is None:
            return {}
        return dict(export(slot) or {})

    def restore_cache_state(self, slot, state):
        restore = getattr(self.proposer, "restore_cache_state", None)
        if restore is not None:
            restore(slot, dict(state or {}))

    # DSPARK-EXPERIMENTAL
    def prefill_geometry(self, requested=32):
        records = getattr(getattr(self.target, "batches", None), "records", ())
        phase = getattr(self.proposer, "phase", None)
        if phase is not None and records:
            chunks = {
                row["chunk"] for row in records if row["phase"] in ("decode", "prefill")
            }
            chunks &= {row["chunk"] for row in records if row["phase"] == phase}
            if not chunks:
                raise ValueError("target and proposer have no shared prefill geometry")
            return min(
                (chunk for chunk in chunks if chunk >= requested), default=max(chunks)
            )
        geometry = getattr(self.target, "prefill_geometry", None)
        return geometry(requested) if geometry is not None else requested

    # DSPARK-EXPERIMENTAL
    def prefill_batch(self, requests, sequences, chunk):
        group_size = getattr(self.target, "prefill_group_size", len(requests))
        result = []
        for begin in range(0, len(requests), group_size):
            group = requests[begin : begin + group_size]
            tokens = sequences[begin : begin + group_size]
            if getattr(self.proposer, "stream_prefill", False):
                by_slot = {request.slot: request for request in group}

                def consume(slots, sequences, frame):
                    self.proposer.prefill(
                        [by_slot[slot] for slot in slots],
                        sequences,
                        None,
                        target=self.target,
                        chunk=frame.chunk,
                    )

                predictions = self.target.prefill_batch(
                    group, tokens, chunk, on_chunk=consume
                )
            else:
                predictions = self.target.prefill_batch(group, tokens, chunk)
                self.proposer.prefill(
                    group, tokens, predictions, target=self.target, chunk=chunk
                )
            if self.temperature > 0:
                frame = getattr(self.target, "last_frame", None)
                if frame is None:
                    frame = getattr(self.target, "last_prefill_frame", None)
                if frame is None or frame.rows != len(group):
                    raise ValueError(
                        "target prefill logits are unavailable for sampling"
                    )
                logits = frame.feature("logits").to_numpy().reshape(frame.rows, -1)
                predictions = [
                    draw(probabilities(logits[row], self.temperature), self._rng)
                    for row in range(len(group))
                ]
            result.extend(predictions)
        return result

    # DSPARK-EXPERIMENTAL
    def decode_many(self, requests):
        records = getattr(getattr(self.target, "batches", None), "records", ())
        rows = [
            record["rows"]
            for record in records
            if record["phase"] == "verify" and record["chunk"] == self.window
        ]
        if rows and len(requests) > max(rows):
            size = max(rows)
            return [
                tokens
                for start in range(0, len(requests), size)
                for tokens in self.decode_many(requests[start : start + size])
            ]
        window = self.window
        chunks = None
        if records and requests:
            needed = max(
                min(
                    self.window,
                    request.limit - len(request.output),
                    self.context - int(self.target.positions[request.slot]),
                )
                for request in requests
            )
            phase = getattr(self.proposer, "phase", None)
            if phase is not None:
                chunks = {row["chunk"] for row in records if row["phase"] == phase}
            if self.capture:
                controls = {
                    row["window"] for row in self.target.program.get("rounds", ())
                }
                chunks = controls if chunks is None else chunks & controls
            window = self.target.batches.select_window(
                len(requests), max(1, needed), limit=self.window, chunks=chunks
            ).chunk
        if self.temperature > 0 and (self.capture or self.replay is not None):
            raise ValueError(
                "sampled speculative decoding requires an uncaptured round"
            )
        if self.capture:
            from akas.execution.replay import CapturedRound

            rows = self.target.batch(len(requests), window, verify=True).rows
            key = (rows, window)
            if key not in self.rounds:
                self.rounds[key] = CapturedRound(self, len(requests), window=window)
            return self.rounds[key].run(requests)
        if self.replay is not None:
            return self.replay.run(requests)
        slots = [request.slot for request in requests]
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("invalid speculative request batch")
        limits = [
            min(
                window,
                request.limit - len(request.output),
                self.context - int(self.target.positions[request.slot]),
            )
            for request in requests
        ]
        if any(
            limit < 1 or not request.output for request, limit in zip(requests, limits)
        ):
            raise ValueError("request cannot decode")
        proposals = self.proposer.propose(
            requests, [limit - 1 for limit in limits], target=self.target
        )
        if len(proposals) != len(requests) or any(
            len(row) > limit - 1 for row, limit in zip(proposals, limits)
        ):
            raise ValueError("proposer exceeded the verification budget")
        sequences = [
            [request.output[-1], *proposal]
            for request, proposal in zip(requests, proposals)
        ]
        # Confidence filtering can leave a much smaller live block than the
        # proposal budget. Verify and repair through the smallest qualified
        # geometry that fits it, retaining shared-head phase constraints.
        if records:
            window = self.target.batches.select_window(
                len(requests), max(map(len, sequences)), limit=window, chunks=chunks
            ).chunk
        positions = [int(self.target.positions[slot]) for slot in slots]
        inputs = np.zeros((len(slots), window), dtype="int32")
        verified = np.zeros_like(inputs)
        lengths = np.array(list(map(len, sequences)), dtype="int32")
        if self.temperature > 0:
            if not hasattr(self, "_verify_read"):
                import inspect

                self._verify_read = (
                    "read" in inspect.signature(self.target.verify).parameters
                )
            predictions = self.target.verify(
                slots,
                sequences,
                chunk=window,
                **({"read": False} if self._verify_read else {}),
            )
        else:
            predictions = self.target.verify(slots, sequences, chunk=window)
        try:
            if self.temperature > 0:
                distributions = getattr(self.proposer, "last_distributions", None)
                if distributions is None:
                    raise ValueError("proposer does not expose sampling distributions")
                frame = self.target.pending[slots[0]]
                target_logits = (
                    frame.feature("logits").to_numpy().reshape(frame.rows, window, -1)
                )
                counts, outputs = [], []
                for row, (sequence, proposal) in enumerate(zip(sequences, proposals)):
                    output, count = speculative_prefix(
                        proposal,
                        distributions[row],
                        target_logits[row, : len(sequence)],
                        temperature=self.temperature,
                        top_k=self.sampling_top_k,
                        rng=self._rng,
                    )
                    outputs.append(output)
                    counts.append(count)
            else:
                if len(predictions) != len(sequences):
                    raise ValueError("verifier returned an incomplete batch")
                for row, (sequence, prediction) in enumerate(
                    zip(sequences, predictions)
                ):
                    if len(prediction) != len(sequence):
                        raise ValueError(
                            "verifier returned an incomplete token sequence"
                        )
                    inputs[row, : len(sequence)] = sequence
                    verified[row, : len(sequence)] = prediction
                counts, outputs = accepted_prefix(inputs, verified, lengths)
            counts = counts.tolist() if hasattr(counts, "tolist") else list(counts)
            self.target.commit(slots, counts)
        except BaseException:
            self.target.discard(slots)
            raise
        self.proposer.repair(
            requests, outputs, positions, target=self.target, chunk=window
        )
        self.stats["rounds"] += 1
        self.stats["request_rounds"] += len(slots)
        self.stats["proposed"] += sum(map(len, proposals))
        self.stats["accepted"] += int(np.sum(np.asarray(counts) - 1))
        self.stats["emitted"] += int(np.sum(counts))
        return outputs

    def close(self):
        for replay in self.rounds.values():
            replay.close()
        self.rounds.clear()
        if self.replay is not None:
            self.replay.close()
        self.proposer.close()
        self.target.close()
