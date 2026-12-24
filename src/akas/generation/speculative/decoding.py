"""One speculative decoding coordinator for any proposal implementation."""

import math

import numpy as np

from akas.generation.speculative.acceptance import accepted_prefix
from akas.models.contracts import Capabilities


class SpeculativeDecoder:
    capabilities = Capabilities(native_batch=True, speculative=True)

    def __init__(
        self,
        target,
        proposer,
        *,
        window=4,
        replay=None,
        capture=False,
        deferred=False,
        adaptive=False,
        verify_windows=None,
        verify_costs=None,
        draft_cost=0.0,
        decode_cost=0.0,
        confidence_scale=1.0,
        certificate=None,
        accept_all=False,
        repetition_penalty=1.0,
        repetition_window=64,
        sampling_temperature=1.0,
        sampling_top_k=0,
        sampling_seed=0,
    ):
        if type(window) is not int or window < 2:
            raise ValueError("speculative window must contain at least two tokens")
        if type(adaptive) is not bool:
            raise ValueError("adaptive must be a boolean")
        if verify_windows is None:
            windows = tuple(
                value for value in (2, 4, 6, 8, 10, 12, 14, 16)
                if value <= window
            )
        else:
            windows = tuple(sorted(set(verify_windows)))
        if not windows or any(
            type(value) is not int or not 2 <= value <= window for value in windows
        ):
            raise ValueError("adaptive verify windows must be within the window")
        costs = dict(verify_costs or {})
        if any(
            type(key) is not int or key not in windows
            for key in costs
        ) or any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in costs.values()
        ):
            raise ValueError("adaptive verify costs must cover selected windows")
        if any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in (draft_cost, decode_cost, confidence_scale)
        ) or confidence_scale <= 0:
            raise ValueError("adaptive costs and confidence scale must be positive")
        if certificate not in (None, "ze", "mze"):
            raise ValueError("certificate must be None, 'ze', or 'mze'")
        if type(accept_all) is not bool:
            raise ValueError("accept_all must be a boolean")
        if accept_all and (capture or replay is not None or deferred):
            raise ValueError("accept-all mode cannot use captured or replayed rounds")
        if (
            not isinstance(repetition_penalty, (int, float))
            or not math.isfinite(repetition_penalty)
            or repetition_penalty <= 0
        ):
            raise ValueError("repetition penalty must be finite and positive")
        if type(repetition_window) is not int or repetition_window < 1:
            raise ValueError("repetition window must be a positive integer")
        if repetition_penalty != 1.0 and not accept_all:
            raise ValueError("repetition penalty requires lossy accept-all sampling")
        if (
            not isinstance(sampling_temperature, (int, float))
            or not math.isfinite(sampling_temperature)
            or sampling_temperature < 0
        ):
            raise ValueError("sampling temperature must be finite and non-negative")
        if type(sampling_top_k) is not int or sampling_top_k < 0:
            raise ValueError("sampling top-k must be a non-negative integer")
        if type(sampling_seed) is not int:
            raise ValueError("sampling seed must be an integer")
        if not accept_all and (
            sampling_temperature not in (0, 1) or sampling_top_k
        ):
            raise ValueError("temperature/top-k sampling requires accept-all mode")
        self.target, self.proposer = target, proposer
        self.window, self.replay = window, replay
        self.capture, self.rounds = capture, {}
        if deferred and not capture:
            raise ValueError("deferred state requires a captured greedy round")
        self.deferred = deferred
        self.adaptive = adaptive
        self.verify_windows = windows
        self.verify_costs = costs
        self.draft_cost = float(draft_cost)
        self.decode_cost = float(decode_cost)
        self.confidence_scale = float(confidence_scale)
        self.certificate = certificate
        self.accept_all = accept_all
        self.repetition_penalty = float(repetition_penalty)
        self.repetition_window = repetition_window
        self.sampling_temperature = float(sampling_temperature)
        self.sampling_top_k = sampling_top_k
        self.sampling_seed = sampling_seed
        self.capacity, self.context, self.config = target.capacity, target.context, target.config
        self.stats = dict(rounds=0, request_rounds=0, proposed=0, accepted=0, emitted=0)
        self._adaptive_emitted = {}
        self._adaptive_window_choice = {}
        self._adaptive_skips = {}
        self._adaptive_disabled = {}
        self._sampling_rngs = {}

    def admit(self):
        slot = self.target.admit()
        try:
            self.proposer.admit(slot)
        except BaseException:
            self.target.release(slot)
            raise
        self._adaptive_emitted[slot] = None
        self._adaptive_window_choice.pop(slot, None)
        self._adaptive_skips[slot] = 0
        self._adaptive_disabled[slot] = False
        self._sampling_rngs[slot] = np.random.default_rng(
            self.sampling_seed + int(slot)
        )
        return slot

    def set_sampling_seed(self, seed):
        if type(seed) is not int:
            raise ValueError("sampling seed must be an integer")
        self.sampling_seed = seed
        for slot in self._sampling_rngs:
            self._sampling_rngs[slot] = np.random.default_rng(
                seed + int(slot)
            )

    def release(self, slot):
        self.target.release(slot)
        self.proposer.release(slot)
        self._adaptive_emitted.pop(slot, None)
        self._adaptive_window_choice.pop(slot, None)
        self._adaptive_skips.pop(slot, None)
        self._adaptive_disabled.pop(slot, None)
        self._sampling_rngs.pop(slot, None)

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

    def _adaptive_window(self, scores, limit, *, allow_skip=True):
        """Choose the verifier shape with the best expected tokens per cost."""
        max_window = min(self.window, int(limit) + 1, len(scores))
        windows = [
            value for value in self.verify_windows if 2 <= value <= max_window
        ]
        if not windows:
            return 0
        best_window, best_rate = 0, -1.0
        for window in windows:
            expected = 1.0
            for score in scores[1:window]:
                probability = math.exp(
                    max(-700.0, float(score) * self.confidence_scale)
                )
                expected += min(1.0, probability)
            cost = self.verify_costs.get(window, float(window)) + self.draft_cost
            rate = expected / cost if cost > 0 else float("inf")
            if rate > best_rate:
                best_window, best_rate = window, rate
        if allow_skip and self.decode_cost > 0:
            skip_cost = self.draft_cost + self.decode_cost
            if skip_cost > 0 and 1.0 / skip_cost > best_rate:
                return 0
        return best_window

    def _skip_proposal(self, request):
        """Skip drafting when recent accepted work cannot pay for a new proposal."""
        if not self.adaptive or self.decode_cost <= 0:
            return False
        slot = request.slot
        if self._adaptive_disabled.get(slot, False):
            return True
        expected = self._adaptive_emitted.get(slot)
        window = self._adaptive_window_choice.get(slot)
        if expected is None or window is None:
            return False
        if expected < 1.5:
            self._adaptive_disabled[slot] = True
            self._adaptive_skips[slot] = 0
            return True
        verify = self.verify_costs.get(window, float(window))
        if expected * self.decode_cost >= 0.8 * (self.draft_cost + verify):
            return False
        skips = self._adaptive_skips.get(slot, 0) + 1
        self._adaptive_skips[slot] = skips
        return skips % 8 != 0

    def _note_speculative(self, slot, window, emitted):
        previous = self._adaptive_emitted.get(slot)
        self._adaptive_emitted[slot] = (
            float(emitted)
            if previous is None
            else 0.9 * previous + 0.1 * float(emitted)
        )
        self._adaptive_window_choice[slot] = int(window)
        self._adaptive_skips[slot] = 0

    def _write_sampler_history(self, requests, *, chunk, phase):
        options = getattr(self.target, "program", {}).get("model_options", {})
        if not options.get("sampler"):
            return
        window = int(options.get("sampler_history", 64))
        frame = self.target.batches.select(len(requests), chunk, phase=phase)
        history = np.full((len(requests), window), -1, dtype=np.int32)
        for row, request in enumerate(requests):
            tail = request.output[-window:]
            history[row, : len(tail)] = tail
        frame.write("history", history)

    def _decode_skip(self, requests, limits, *, repair=True):
        """Run one ordinary target step when speculation is not worthwhile."""
        slots = [request.slot for request in requests]
        positions = [int(self.target.positions[slot]) for slot in slots]
        phase = (
            self.target.decode_phase(slots)
            if hasattr(self.target, "decode_phase")
            else None
        )
        self._write_sampler_history(requests, chunk=1, phase=phase)
        tokens = [
            int(token)
            for token in self.target.decode(
                slots, [request.output[-1] for request in requests]
            )
        ]
        outputs = [[token] for token in tokens]
        if repair:
            repair_fn = getattr(self.proposer, "repair_decode", None)
            if repair_fn is None:
                raise ValueError("proposer cannot repair a target-only decode step")
            repair_fn(requests, outputs, positions, target=self.target)
        if len(requests) == 1:
            slot = slots[0]
            previous = self._adaptive_emitted.get(slot)
            if previous is not None and not self._adaptive_disabled.get(slot, False):
                self._adaptive_emitted[slot] = 0.9 * previous + 0.1
        self.stats["rounds"] += 1
        self.stats["request_rounds"] += len(slots)
        self.stats["emitted"] += len(slots)
        return outputs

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
        tree_ready = (
            not self.capture
            and self.replay is None
            and getattr(self.proposer, "propose_tree", None) is not None
            and (
                self.accept_all
                or getattr(self.proposer, "repair_tree", None) is not None
            )
            and (
                (
                    self.adaptive
                    and any(
                        record["phase"] == "verify_tree" for record in records
                    )
                )
                or any(
                    record["phase"] == "verify_tree"
                    and record["chunk"] == self.window
                    for record in records
                )
            )
        )
        if tree_ready:
            window = self.window
        elif records and requests:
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
        if (
            not self.capture
            and self.replay is None
            and getattr(self.proposer, "propose_tree", None) is not None
            and (
                self.accept_all
                or getattr(self.proposer, "repair_tree", None) is not None
            )
            and (
                self.accept_all
                or all(limit >= window for limit in limits)
                or getattr(self.proposer, "tree_partial", False)
            )
            and (
                (
                    self.adaptive
                    and any(
                        record["phase"] == "verify_tree" for record in records
                    )
                )
                or any(
                    record["phase"] == "verify_tree" and record["chunk"] == window
                    for record in records
                )
            )
        ):
            if (
                self.adaptive
                and not self.accept_all
                and len(requests) == 1
                and self._skip_proposal(requests[0])
            ):
                return self._decode_skip(
                    requests,
                    limits,
                    repair=not self._adaptive_disabled.get(requests[0].slot, False),
                )
            return self._decode_tree(requests, limits, window=window)
        if self.accept_all:
            raise ValueError("accept-all mode requires a tree proposer")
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

    def _sampling_active(self):
        return self.sampling_temperature > 0 and (
            self.sampling_temperature != 1.0 or self.sampling_top_k > 0
        )

    def _sample_tree_path(self, request, token_row, score_row, paths):
        """Sample one complete root-to-leaf path from the proposed tree."""
        rng = self._sampling_rngs.get(request.slot)
        if rng is None:
            rng = np.random.default_rng(self.sampling_seed + int(request.slot))
            self._sampling_rngs[request.slot] = rng
        seen = {
            int(token) for token in request.output[-self.repetition_window:]
        }
        penalty = math.log(self.repetition_penalty)
        indices = list(paths)
        scores = []
        for index in indices:
            repeated = 0
            path_seen = set(seen)
            for node in paths[index]:
                token = int(token_row[node])
                if token in path_seen:
                    repeated += 1
                path_seen.add(token)
            scores.append(float(score_row[index]) - penalty * repeated)
        scaled = [score / self.sampling_temperature for score in scores]
        keep = list(range(len(indices)))
        if 0 < self.sampling_top_k < len(keep):
            keep = sorted(
                keep,
                key=lambda index: (-scaled[index], indices[index]),
            )[: self.sampling_top_k]
        peak = max(scaled[index] for index in keep)
        weights = [
            math.exp(max(-700.0, scaled[index] - peak)) for index in keep
        ]
        total = sum(weights)
        if not math.isfinite(total) or total <= 0:
            chosen = keep[0]
        else:
            draw = float(rng.random()) * total
            cumulative = 0.0
            chosen = keep[-1]
            for index, weight in zip(keep, weights):
                cumulative += weight
                if draw <= cumulative:
                    chosen = index
                    break
        return paths[indices[chosen]]

    def _accept_all_tree(self, requests, limits, proposals, window):
        """Lossy mode: accept the best proposed tree path without verification."""
        if len(proposals) != len(requests):
            raise ValueError("tree proposer returned an incomplete batch")
        sequences, outputs = [], []
        for request, proposal, limit in zip(requests, proposals, limits):
            if len(proposal) != 3:
                raise ValueError("invalid tree proposal")
            token_row, parent_row, score_row = proposal
            width = min(
                window,
                len(token_row),
                len(parent_row),
                len(score_row),
            )
            if width < 2:
                raise ValueError("accept-all requires at least one proposed token")
            depths = [0] * width
            for node in range(1, width):
                parent = int(parent_row[node])
                if not 0 <= parent < node:
                    raise ValueError("tree parents must precede their children")
                depths[node] = depths[parent] + 1
            target_depth = min(window - 1, int(limit), width - 1)
            if target_depth < 1:
                raise ValueError("accept-all requires a positive proposal length")
            candidates = [
                node for node in range(1, width) if depths[node] == target_depth
            ]
            if not candidates:
                deepest = max(depths[1:], default=0)
                if deepest < 1:
                    raise ValueError("accept-all tree has no proposed path")
                target_depth = deepest
                candidates = [
                    node for node in range(1, width) if depths[node] == deepest
                ]
            paths = {}
            for candidate in candidates:
                path = []
                node = candidate
                while node > 0:
                    path.append(node)
                    node = int(parent_row[node])
                path.reverse()
                paths[candidate] = path
            if self._sampling_active():
                path = self._sample_tree_path(
                    request, token_row, score_row, paths
                )
                node = path[-1]
            elif self.repetition_penalty == 1.0:
                node = max(
                    candidates,
                    key=lambda index: (float(score_row[index]), -index),
                )
                path = paths[node]
            else:
                seen = {
                    int(token)
                    for token in request.output[-self.repetition_window:]
                }
                penalty = math.log(self.repetition_penalty)

                def adjusted(index):
                    path = paths[index]
                    repeated = 0
                    path_seen = set(seen)
                    for node in path:
                        token = int(token_row[node])
                        if token in path_seen:
                            repeated += 1
                        path_seen.add(token)
                    return float(score_row[index]) - penalty * repeated

                node = max(
                    candidates,
                    key=lambda index: (
                        adjusted(index),
                        float(score_row[index]),
                        -index,
                    ),
                )
                path = paths[node]
            if len(path) != target_depth:
                raise ValueError("accepted tree path has an invalid depth")
            accepted = [int(token_row[index]) for index in path]
            outputs.append(accepted)
            # The final accepted token remains the next round's unconsumed anchor.
            sequences.append([int(request.output[-1]), *accepted[:-1]])
        if any(not sequence for sequence in sequences):
            raise ValueError("accept-all needs a target anchor")
        self.prefill_batch(
            requests,
            sequences,
            max(len(sequence) for sequence in sequences),
        )
        self.stats["rounds"] += 1
        self.stats["request_rounds"] += len(requests)
        self.stats["proposed"] += sum(len(output) for output in outputs)
        self.stats["accepted"] += sum(len(output) for output in outputs)
        self.stats["emitted"] += sum(len(output) for output in outputs)
        if len(requests) == 1:
            self._note_speculative(requests[0].slot, window, len(outputs[0]))
        return outputs

    def _decode_tree(self, requests, limits, *, window):
        """Verify one DFlash2 candidate tree per request and commit its best path."""
        slots = [request.slot for request in requests]
        proposals = self.proposer.propose_tree(
            requests, [limit - 1 for limit in limits], target=self.target
        )
        if len(proposals) != len(requests):
            raise ValueError("tree proposer returned an incomplete batch")
        if self.adaptive and len(requests) == 1:
            window = self._adaptive_window(
                proposals[0][2], limits[0], allow_skip=not self.accept_all
            )
            if window == 0:
                if not self.accept_all:
                    return self._decode_skip(requests, limits)
                window = min(self.window, len(proposals[0][2]))
        if self.accept_all:
            return self._accept_all_tree(requests, limits, proposals, window)
        tokens, parents, scores = [], [], []
        for row in proposals:
            if len(row) != 3:
                raise ValueError("invalid tree proposal")
            token_row, parent_row, score_row = row
            if (
                len(token_row) < window
                or len(parent_row) < window
                or len(score_row) < window
            ):
                raise ValueError("tree proposal does not match the verify window")
            tokens.append([int(token) for token in token_row[:window]])
            parents.append([int(parent) for parent in parent_row[:window]])
            scores.append([float(score) for score in score_row[:window]])
        tree_parents = np.asarray(parents, dtype="int32")
        tree_state = getattr(self.proposer, "_tree_parents", None)
        if tree_state is not None:
            for request, parent_row in zip(requests, parents):
                tree_state[request.slot] = np.asarray(parent_row, dtype="int32")
        positions = [int(self.target.positions[slot]) for slot in slots]
        self._write_sampler_history(requests, chunk=window, phase="verify_tree")
        if self.certificate:
            accepted_nodes, counts, outputs = self.target.verify_tree(
                slots,
                tokens,
                tree_parents,
                chunk=window,
                certificate=True,
                limits=limits,
            )
            committed = False
            try:
                if len(outputs) != len(requests):
                    raise ValueError("tree verifier returned an incomplete batch")
                counts = self.target.commit_tree(slots, accepted_nodes)
                committed = True
                if list(counts) != [len(output) for output in outputs]:
                    raise ValueError("tree commit length differs from accepted path")
                self.proposer.repair_tree(
                    requests,
                    accepted_nodes,
                    outputs,
                    positions,
                    target=self.target,
                    chunk=window,
                )
            except BaseException:
                if not committed:
                    self.target.discard(slots)
                raise
        else:
            predictions = self.target.verify_tree(
                slots, tokens, tree_parents, chunk=window
            )
            committed = False
            try:
                if len(predictions) != len(requests):
                    raise ValueError("tree verifier returned an incomplete batch")
                accepted_nodes, outputs = [], []
                for row, (token_row, parent_row, score_row, predicted) in enumerate(
                    zip(tokens, parents, scores, predictions)
                ):
                    if len(predicted) != window:
                        raise ValueError("tree verifier returned an incomplete path")
                    children = [[] for _ in range(window)]
                    for node in range(1, window):
                        parent = parent_row[node]
                        if not 0 <= parent < node:
                            raise ValueError("tree parents must precede their children")
                        children[parent].append(node)
                    node = 0
                    emitted = []
                    while True:
                        target_token = int(predicted[node])
                        matches = [
                            child
                            for child in children[node]
                            if token_row[child] == target_token
                        ]
                        if not matches:
                            emitted.append(target_token)
                            break
                        child = max(matches, key=lambda index: (score_row[index], -index))
                        emitted.append(int(token_row[child]))
                        if len(emitted) >= limits[row]:
                            node = int(parent_row[child])
                            break
                        node = child
                    if len(emitted) > limits[row]:
                        raise ValueError("tree verification exceeded the request budget")
                    accepted_nodes.append(node)
                    outputs.append(emitted)
                counts = self.target.commit_tree(slots, accepted_nodes)
                committed = True
                if list(counts) != [len(output) for output in outputs]:
                    raise ValueError("tree commit length differs from accepted path")
                self.proposer.repair_tree(
                    requests,
                    accepted_nodes,
                    outputs,
                    positions,
                    target=self.target,
                    chunk=window,
                )
            except BaseException:
                if not committed:
                    self.target.discard(slots)
                raise
        self.stats["rounds"] += 1
        self.stats["request_rounds"] += len(slots)
        self.stats["proposed"] += sum(len(row) - 1 for row in tokens)
        self.stats["accepted"] += int(sum(count - 1 for count in counts))
        self.stats["emitted"] += int(sum(counts))
        if len(requests) == 1:
            self._note_speculative(slots[0], window, counts[0])
        return outputs

    def close(self):
        for replay in self.rounds.values():
            replay.close()
        self.rounds.clear()
        if self.replay is not None:
            self.replay.close()
        self.proposer.close()
        self.target.close()
