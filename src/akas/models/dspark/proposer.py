# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""A block draft consumes target features through ordinary compiled token phases."""

import math
import numpy as np

from akas.generation.sampling import probabilities


# DSPARK-EXPERIMENTAL
class _DraftDistribution:
    """A sampled draft probability with lazy access to its full distribution."""

    # DSPARK-EXPERIMENTAL
    def __init__(self, frame, index, row, token, probability, top_k, temperature):
        self.frame, self.index, self.row = frame, index, row
        self.token, self.sampled_probability = token, probability
        self.top_k, self.temperature = top_k, temperature
        self._distribution = None

    # DSPARK-EXPERIMENTAL
    def probability(self, token):
        if self._distribution is not None:
            return float(self._distribution[token])
        if token != self.token:
            return float(self.distribution()[token])
        return self.sampled_probability

    # DSPARK-EXPERIMENTAL
    def distribution(self):
        if self._distribution is None:
            logits = (
                self.frame.feature(f"draft_logits.{self.index}")
                .to_numpy()
                .reshape(self.frame.rows, -1)[self.row]
            )
            self._distribution = probabilities(
                logits, self.temperature, top_k=self.top_k
            )
        return self._distribution


# DSPARK-EXPERIMENTAL
def _read_features(frame, names):
    """Read related feature buffers with one device synchronization when possible."""
    buffers = [frame.feature(name) for name in names]
    if not buffers:
        return []
    download = getattr(getattr(buffers[0], "device", None), "download_many", None)
    if download is not None:
        return download(buffers)
    return [buffer.to_numpy() for buffer in buffers]


# DSPARK-EXPERIMENTAL
def load(
    target,
    *,
    checkpoint,
    bundle,
    graphs=True,
    confidence_threshold=0.0,
    temperature=0.0,
    seed=None,
    checkpoint_sha256=None,
    program_sha256=None,
):
    """Open a paired draft from deployment data, checking supplied identities."""
    from pathlib import Path
    from akas.benchmarking.provenance import digest as checksum
    from akas.checkpoints.gguf import GGUF
    from akas.models.dspark.inkling import InklingDSparkDraft
    from akas.models.dspark.model import DSparkDraft

    if (
        checkpoint_sha256 is not None
        and checksum(Path(checkpoint)) != checkpoint_sha256
    ):
        raise ValueError("draft checkpoint bytes have changed")
    if (
        program_sha256 is not None
        and checksum(Path(bundle) / "program.json") != program_sha256
    ):
        raise ValueError("draft program manifest has changed")
    sidecar = GGUF(checkpoint)
    draft_type = (
        InklingDSparkDraft if "joint_proj.weight" in sidecar.tensors else DSparkDraft
    )
    draft = draft_type(
        checkpoint,
        bundle,
        target.device,
        graphs=graphs,
        checkpoint_options=dict(target=target),
    )
    try:
        return DSparkProposer(
            target,
            draft,
            confidence_threshold=confidence_threshold,
            temperature=temperature,
            seed=seed,
        )
    except BaseException:
        draft.close()
        raise


# DSPARK-EXPERIMENTAL
class DSparkProposer:
    """Own the draft executor; the common decoder owns verification and acceptance.

    Target features are copied between device matrices one chunk at a time. The
    draft shares target embedding/head allocations and must close before target.
    Proposal KV is temporary: accepted target features replace it after commit.
    """

    stream_prefill = True

    # DSPARK-EXPERIMENTAL
    def __init__(
        self, target, draft, *, confidence_threshold=0.0, temperature=0.0, seed=None
    ):
        if (
            target.device is not draft.device
            or target.capacity != draft.capacity
            or target.context != draft.context
            or getattr(draft.checkpoint, "target", None) is not target
        ):
            raise ValueError("DSpark requires a paired target and draft device session")
        if (
            not math.isfinite(confidence_threshold)
            or not 0 <= confidence_threshold <= 1
        ):
            raise ValueError("draft confidence threshold must be between zero and one")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("draft temperature must be finite and nonnegative")
        self.target, self.draft = target, draft
        self.config = draft.config
        self.confidence_threshold = confidence_threshold
        self.temperature = float(temperature)
        self._rng = np.random.default_rng(seed)
        self.last_distributions = None
        options = getattr(draft, "program", {}).get("model_options", {})
        self.sampling_top_k = int(options.get("sampling_top_k", 0))
        self.greedy_proposal = bool(options.get("greedy_proposal", False))
        self.emit_confidence = bool(options.get("emit_confidence", True))
        if self.greedy_proposal and temperature > 0:
            raise ValueError("greedy DSpark program cannot sample at temperature > 0")
        if confidence_threshold > 0 and not self.emit_confidence:
            raise ValueError("DSpark program was compiled without confidence outputs")
        self.layers = tuple(f"layer.{i}" for i in self.config.target_layers)
        required = set(self.layers)
        if any(
            not required <= record.get("features", {}).keys()
            for record in target.batches.records
            if record["phase"] in ("decode", "prefill", "prefill_state", "verify")
        ):
            raise ValueError(
                "target program does not expose all DSpark hidden features"
            )
        contexts = {
            (record["rows"], record["chunk"])
            for record in draft.batches.records
            if record["phase"] == "context"
        }
        if any(
            (record["rows"], record["chunk"]) not in contexts
            for record in target.batches.records
            if record["phase"] in ("decode", "prefill", "prefill_state", "verify")
        ):
            raise ValueError(
                "draft needs a matching context geometry for every target phase"
            )
        self._views = {}
        self._anchor_indices = {}
        self.closed = False

    # DSPARK-EXPERIMENTAL
    def set_sampling(self, temperature, seed=None):
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("draft temperature must be finite and nonnegative")
        if temperature > 0 and getattr(self, "greedy_proposal", False):
            raise ValueError("greedy DSpark program cannot sample at temperature > 0")
        self.temperature = float(temperature)
        self._rng = np.random.default_rng(seed)

    def admit(self, slot):
        self.draft.admit_at(slot)

    def release(self, slot):
        self.draft.release(slot)

    def _matrix(self, buffer, shape):
        key = (id(buffer), shape)
        if key not in self._views:
            self._views[key] = buffer.view(shape)
        return self._views[key]

    # DSPARK-EXPERIMENTAL
    def _prefix(self, buffer, shape):
        key = ("prefix", id(buffer), shape)
        if key not in self._views:
            self._views[key] = buffer.prefix(shape)
        return self._views[key]

    def _check_target(self, target):
        if self.closed or target is not self.target:
            raise ValueError("DSpark proposer is closed or belongs to another target")

    # DSPARK-EXPERIMENTAL
    def _context(self, requests, sequences, teacher, starts, *, full_context=False):
        slots = [request.slot for request in requests]
        if tuple(slots) != teacher.slots:
            raise ValueError(
                "target hidden features belong to a different request batch"
            )
        if not np.array_equal(self.draft.positions[slots], starts):
            raise ValueError("draft context is not aligned with the target prefix")
        needed = max(map(len, sequences))
        geometry = teacher.chunk
        if not full_context and teacher.rows == 1:
            choices = sorted(
                record["chunk"]
                for record in self.draft.batches.records
                if record["phase"] == "context"
                and record["rows"] == teacher.rows
                and needed <= record["chunk"] <= teacher.chunk
            )
            if choices:
                geometry = choices[0]
        frame = self.draft.batches.select(teacher.rows, geometry, phase="context")
        if frame.rows != teacher.rows:
            raise ValueError(
                "target and draft feature rows must have matching geometry"
            )
        count, width = teacher.rows * geometry, self.config.width
        destination = self._matrix(
            frame.feature("hidden_input"), (count, self.config.feature_width)
        )
        sources = [
            self._matrix(teacher.feature(name), (teacher.rows * teacher.chunk, width))
            for name in self.layers
        ]
        staged = None
        if geometry != teacher.chunk:
            # Batch-one repair accepts a prefix of the verification window.
            # Prefix views avoid a host round-trip when the provider has them.
            try:
                sources = [self._prefix(source, (count, width)) for source in sources]
            except (BufferError, NotImplementedError):
                staged = np.concatenate(
                    [
                        source.to_numpy().reshape(teacher.rows * teacher.chunk, width)[
                            :count
                        ]
                        for source in sources
                    ],
                    axis=1,
                )
        if staged is not None:
            from akas.memory.transfer import write

            write(frame.forward.device, destination, staged)
        else:
            # Copies are ordered on the same device queue as both model forwards.
            for index, source in enumerate(sources):
                destination.copy_columns_from(source, offset=index * width)
        self.draft.run_batch(
            slots, sequences, chunk=geometry, phase="context", read=False
        )

    def prefill(self, requests, sequences, predictions, *, target, chunk):
        self._check_target(target)
        teacher = target.last_frame
        if teacher.chunk != chunk:
            raise ValueError("draft must consume the actual target prefill geometry")
        slots = [request.slot for request in requests]
        starts = target.positions[slots] - np.array(
            list(map(len, sequences)), dtype="int32"
        )
        self._context(requests, sequences, teacher, starts)
        for request, sequence in zip(requests, sequences):
            actual = (len(sequence) - 1) % chunk + 1
            self._anchor_indices[request.slot] = actual - 1

    def _inkling_features(self, requests, target):
        """Read the accepted target anchor rows for the next draft round."""
        teacher = target.last_frame
        width = self.config.width
        single = teacher.rows == 1
        arrays = []
        for name in self.layers:
            source = teacher.feature(name)
            if single:
                local = self._anchor_indices[requests[0].slot]
                source = source.prefix((local + 1, width))
            arrays.append(
                source.to_numpy().reshape(-1, width)
                if single
                else source.to_numpy().reshape(teacher.rows * teacher.chunk, width)
            )
        values = []
        for row, request in enumerate(requests):
            local = self._anchor_indices[request.slot]
            index = row * teacher.chunk + local
            if local < 0 or index >= arrays[0].shape[0]:
                raise ValueError("Inkling DSpark anchor is outside the target frame")
            values.append(
                np.concatenate([layer[local if single else index] for layer in arrays])
            )
        return np.stack(values).reshape(-1)

    # DSPARK-EXPERIMENTAL
    def propose(self, requests, limits, *, target):
        self._check_target(target)
        if len(requests) != len(limits) or any(
            type(limit) is not int or not 0 <= limit <= self.config.block_size
            for limit in limits
        ):
            raise ValueError("DSpark proposal exceeds its trained block geometry")
        if not requests or not max(limits):
            self.last_distributions = (
                [[] for _ in requests] if self.temperature > 0 else None
            )
            return [[] for _ in requests]
        slots = [request.slot for request in requests]
        if not np.array_equal(self.draft.positions[slots], target.positions[slots]):
            raise ValueError("draft context is not aligned with the target prefix")
        frame = self.draft.batches.select_window(
            len(requests), max(limits), phase="proposal", limit=self.config.block_size
        )
        anchors = [int(request.output[-1]) for request in requests]
        sequences = [
            [anchor, *([self.config.mask_token] * (max(1, limit) - 1))]
            for anchor, limit in zip(anchors, limits)
        ]
        self.draft._validate_batch(slots, sequences, frame.chunk)
        frame.prepare(slots, sequences, self.draft.positions)
        values = np.zeros(frame.rows, dtype="int32")
        values[: len(anchors)] = anchors
        if getattr(self.config, "variant", None) == "inkling":
            from akas.memory.transfer import write_many

            features = self._inkling_features(requests, target)
            write_many(
                frame.forward.device,
                (
                    (frame.buffers[frame.features["anchor_input"]], values),
                    (frame.buffers[frame.features["target_features"]], features),
                ),
            )
        else:
            frame.write(frame.features["anchor_input"], values)
        for index in range(frame.chunk):
            if f"uniform.{index}" not in frame.features:
                continue
            frame.write(
                frame.features[f"uniform.{index}"],
                self._rng.random(frame.rows, dtype=np.float32),
            )
            frame.write(
                frame.features[f"temperature.{index}"],
                np.full(frame.rows, self.temperature, dtype=np.float32),
            )
        frame.forward.run()
        self.draft.last_frame = frame
        read_names = ["tokens"]
        confidence_is_tokens = (
            "tokens" in frame.features
            and frame.features.get("confidence") == frame.features["tokens"]
        )
        if self.confidence_threshold > 0 and not confidence_is_tokens:
            read_names.append("confidence")
        packed_probabilities = (
            "draft_probabilities_all"
            if "draft_probabilities_all" in frame.features
            else None
        )
        packed_logits = (
            "draft_logits_all" if "draft_logits_all" in frame.features else None
        )
        if self.temperature > 0:
            if packed_probabilities is not None:
                read_names.append(packed_probabilities)
            elif packed_logits is not None:
                read_names.append(packed_logits)
        arrays = dict(zip(read_names, _read_features(frame, read_names)))
        tokens = arrays["tokens"].reshape(frame.rows, frame.chunk)
        if self.confidence_threshold > 0:
            confidence = (
                tokens
                if confidence_is_tokens
                else arrays["confidence"].reshape(frame.rows, frame.chunk)
            )
            if not np.all(np.isfinite(confidence[: len(slots)])):
                raise ValueError("draft produced nonfinite confidence")
        else:
            confidence = None
        proposals = []
        inkling = getattr(self.config, "variant", None) == "inkling"
        positions = []
        for row, limit in enumerate(limits):
            count = 0
            if inkling:
                # Inkling DSpark is bonus-anchor: slot 0 is the target's next
                # logit, while slots 1..block-1 are the actual draft tokens.
                if confidence is None:
                    count = min(limit, frame.chunk - 1)
                else:
                    while (
                        count < limit
                        and count + 1 < frame.chunk
                        and confidence[row, count + 1] >= self.confidence_threshold
                    ):
                        count += 1
                positions.append(tuple(range(1, 1 + count)))
            else:
                if confidence is None:
                    count = min(limit, frame.chunk)
                else:
                    while (
                        count < limit
                        and confidence[row, count] >= self.confidence_threshold
                    ):
                        count += 1
                positions.append(tuple(range(count)))
        self.last_distributions = None if self.temperature == 0 else []
        if self.temperature > 0:
            if packed_probabilities is not None:
                probability_values = arrays[packed_probabilities].reshape(
                    frame.rows, frame.chunk
                )
                logits = None
            else:
                probability_values = None
                needed = sorted({index for indexes in positions for index in indexes})
                if packed_logits is not None:
                    values = arrays[packed_logits].reshape(frame.rows, frame.chunk, -1)
                    logits = {index: values[:, index, :] for index in needed}
                else:
                    names = [f"draft_logits.{index}" for index in needed]
                    values = _read_features(frame, names)
                    logits = {
                        index: value.reshape(frame.rows, -1)
                        for index, value in zip(needed, values)
                    }
        for row, indexes in enumerate(positions):
            row_tokens = tokens[row, list(indexes)].astype(int).tolist()
            proposals.append(row_tokens)
            if self.temperature > 0:
                if probability_values is not None:
                    self.last_distributions.append(
                        [
                            _DraftDistribution(
                                frame,
                                index,
                                row,
                                row_tokens[offset],
                                float(probability_values[row, index]),
                                self.sampling_top_k,
                                self.temperature,
                            )
                            for offset, index in enumerate(indexes)
                        ]
                    )
                else:
                    self.last_distributions.append(
                        [
                            probabilities(logits[index][row], self.temperature)
                            for index in indexes
                        ]
                    )
        # Proposal writes speculative KV but does not advance logical positions.
        return proposals

    # DSPARK-EXPERIMENTAL
    def repair(self, requests, outputs, positions, *, target, chunk):
        self._check_target(target)
        teacher = target.batches.select(len(requests), chunk, phase="verify")
        self._context(
            requests,
            outputs,
            teacher,
            positions,
            full_context=len(requests) > 1,
        )
        for request, output in zip(requests, outputs):
            if not output:
                raise ValueError("Inkling DSpark repair needs an accepted token")
            self._anchor_indices[request.slot] = len(output) - 1

    def cache_state(self, slot):
        import json

        from akas.cache.checkpoint import StateLayout
        from akas.cache.transfer import export_slot

        layout = StateLayout.from_executor(self.draft)
        state = {
            f"state:{name}": data
            for name, data in export_slot(self.draft, layout, slot).items()
        }
        state["layout"] = json.dumps(layout.manifest(), separators=(",", ":")).encode()
        state["position"] = np.asarray(
            [self.draft.positions[slot]], dtype=np.int64
        ).tobytes()
        state["anchor"] = np.asarray(
            [self._anchor_indices.get(slot, -1)], dtype=np.int64
        ).tobytes()
        return state

    def restore_cache_state(self, slot, state):
        import json

        from akas.cache.checkpoint import StateLayout
        from akas.cache.transfer import restore_slot

        layout = StateLayout.from_manifest(json.loads(state["layout"]))
        if StateLayout.from_executor(self.draft).digest() != layout.digest():
            raise ValueError("DSpark draft state layout mismatch")
        payload = {
            name[len("state:") :]: data
            for name, data in state.items()
            if name.startswith("state:")
        }
        restore_slot(self.draft, layout, slot, payload)
        self.draft.positions[slot] = int(
            np.frombuffer(state["position"], dtype=np.int64)[0]
        )
        self._anchor_indices[slot] = int(
            np.frombuffer(state["anchor"], dtype=np.int64)[0]
        )

    def close(self):
        if self.closed:
            return
        for view in reversed(tuple(self._views.values())):
            view.release()
        self._views.clear()
        self.draft.close()
        self.closed = True
