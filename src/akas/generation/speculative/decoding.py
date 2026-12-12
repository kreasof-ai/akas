"""One speculative decoding coordinator for any proposal implementation."""

import numpy as np

from akas.generation.speculative.acceptance import accepted_prefix
from akas.models.contracts import Capabilities


class SpeculativeDecoder:
    capabilities = Capabilities(native_batch=True, speculative=True)

    def __init__(self, target, proposer, *, window=4, replay=None, capture=False, deferred=False):
        if type(window) is not int or window < 2:
            raise ValueError("speculative window must contain at least two tokens")
        self.target, self.proposer = target, proposer
        self.window, self.replay = window, replay
        self.capture, self.rounds = capture, {}
        if deferred and not capture:
            raise ValueError("deferred state requires a captured greedy round")
        self.deferred = deferred
        self.capacity, self.context, self.config = target.capacity, target.context, target.config
        self.stats = dict(rounds=0, request_rounds=0, proposed=0, accepted=0, emitted=0)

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

    def prefill_geometry(self, requested=32):
        records = getattr(getattr(self.target, "batches", None), "records", ())
        phase = getattr(self.proposer, "phase", None)
        if phase is not None and records:
            chunks = {row["chunk"] for row in records if row["phase"] in ("decode", "prefill")}
            chunks &= {row["chunk"] for row in records if row["phase"] == phase}
            if not chunks:
                raise ValueError("target and proposer have no shared prefill geometry")
            return min((chunk for chunk in chunks if chunk >= requested), default=max(chunks))
        geometry = getattr(self.target, "prefill_geometry", None)
        return geometry(requested) if geometry is not None else requested

    def prefill_batch(self, requests, sequences, chunk):
        group_size = getattr(self.target, "prefill_group_size", len(requests))
        result = []
        for begin in range(0, len(requests), group_size):
            group = requests[begin:begin+group_size]
            tokens = sequences[begin:begin+group_size]
            if getattr(self.proposer, "stream_prefill", False):
                by_slot = {request.slot: request for request in group}

                def consume(slots, sequences, frame):
                    self.proposer.prefill([by_slot[slot] for slot in slots], sequences,
                                          None, target=self.target, chunk=frame.chunk)

                predictions = self.target.prefill_batch(group, tokens, chunk, on_chunk=consume)
            else:
                predictions = self.target.prefill_batch(group, tokens, chunk)
                self.proposer.prefill(group, tokens, predictions, target=self.target, chunk=chunk)
            result.extend(predictions)
        return result

    def decode_many(self, requests):
        records = getattr(getattr(self.target, "batches", None), "records", ())
        rows = [record["rows"] for record in records
                if record["phase"] == "verify" and record["chunk"] == self.window]
        if rows and len(requests) > max(rows):
            size = max(rows)
            return [tokens for start in range(0, len(requests), size)
                    for tokens in self.decode_many(requests[start:start + size])]
        window = self.window
        chunks = None
        if records and requests:
            needed = max(min(self.window, request.limit - len(request.output),
                             self.context - int(self.target.positions[request.slot]))
                         for request in requests)
            phase = getattr(self.proposer, "phase", None)
            if phase is not None:
                chunks = {row["chunk"] for row in records if row["phase"] == phase}
            if self.capture:
                controls = {row["window"] for row in self.target.program.get("rounds", ())}
                chunks = controls if chunks is None else chunks & controls
            window = self.target.batches.select_window(len(requests), max(1, needed),
                                                       limit=self.window, chunks=chunks).chunk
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
        limits = [min(window, request.limit-len(request.output),
                      self.context-int(self.target.positions[request.slot]))
                  for request in requests]
        if any(limit < 1 or not request.output for request, limit in zip(requests, limits)):
            raise ValueError("request cannot decode")
        proposals = self.proposer.propose(requests, [limit-1 for limit in limits], target=self.target)
        if len(proposals) != len(requests) or any(len(row) > limit-1 for row, limit in zip(proposals, limits)):
            raise ValueError("proposer exceeded the verification budget")
        sequences = [[request.output[-1], *proposal] for request, proposal in zip(requests, proposals)]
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
        predictions = self.target.verify(slots, sequences, chunk=window)
        try:
            if len(predictions) != len(sequences):
                raise ValueError("verifier returned an incomplete batch")
            for row, (sequence, prediction) in enumerate(zip(sequences, predictions)):
                if len(prediction) != len(sequence):
                    raise ValueError("verifier returned an incomplete token sequence")
                inputs[row, :len(sequence)] = sequence
                verified[row, :len(sequence)] = prediction
            counts, outputs = accepted_prefix(inputs, verified, lengths)
            self.target.commit(slots, counts.tolist())
        except BaseException:
            self.target.discard(slots)
            raise
        self.proposer.repair(requests, outputs, positions, target=self.target, chunk=window)
        self.stats["rounds"] += 1
        self.stats["request_rounds"] += len(slots)
        self.stats["proposed"] += sum(map(len, proposals))
        self.stats["accepted"] += int(np.sum(counts-1))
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
