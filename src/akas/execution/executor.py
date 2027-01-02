"""One request lifecycle and batch interface over numerical forward bindings."""

from akas.execution.workspace import DeviceOwner
from akas.execution.state import StatePool

import numpy as np

from akas.models.contracts import Capabilities


class Executor(DeviceOwner):
    """Own request slots; bindings supply state resets and forward execution.

    A slot identifies persistent state. Bindings may execute it alone, at its
    original row, or through a row-to-slot mapping. Admission, validation and
    release do not depend on that choice.
    """

    capabilities = Capabilities(native_batch=True)
    prefill_group_size = 32
    supports_layer_streaming = True

    def __init__(
        self, *, capacity, context, device=None, batches=None, reset=None,
        communicator=None, parallelism=None,
    ):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.context = context
        self.batches = batches
        self.communicator = communicator
        self.parallelism = parallelism
        if batches is not None:
            batches.owner = self
        self._reset_state = reset
        super().__init__(device)
        self.state = StatePool(capacity)
        self.positions = self.state.positions
        self.occupied = self.state.occupied
        self.pending = self.state.pending
        self.journals = {}

    @classmethod
    def from_program(
        cls, checkpoint, directory, device, *, graphs=True,
        communicator=None, parallelism=None,
    ):
        from dataclasses import asdict
        from akas.artifacts.read import read_program
        from akas.execution.batch import BatchBank
        from akas.execution.workspace import release

        program = read_program(directory)
        from tensor.runtime.cuda_target import matches_device

        compatible = (
            matches_device(program["target"], device.info["arch"])
            if program["provider"] == "cuda"
            else program["target"] == device.info["arch"]
        )
        if program["provider"] != device.info["provider"] or not compatible:
            raise ValueError("program requires a different compilation target")
        import json

        if program["config"] != json.loads(json.dumps(asdict(checkpoint.config))):
            raise ValueError("program belongs to a different checkpoint configuration")
        upload_options = dict(program["upload_options"])
        shard_options = upload_options.pop("weight_shards", None)
        if shard_options:
            import inspect

            parameters = inspect.signature(checkpoint.upload).parameters.values()
            if not any(
                parameter.name == "weight_shards" for parameter in parameters
            ):
                raise ValueError(
                    "checkpoint does not support sharded weight upload"
                )
            upload_options["weight_shards"] = shard_options
        weights = checkpoint.upload(device, **upload_options)
        bank = None
        try:
            bank = BatchBank(
                directory,
                device,
                program["phases"],
                weights,
                graphs=graphs,
                reset=program.get("reset"),
                state_arena=program.get("model_options", {}).get("weight_arena", False),
                scratch_arena=program.get("scratch_arena", False),
                communicator=communicator,
                parallelism=parallelism,
            )
            executor = cls(
                capacity=program["max_requests"],
                context=program["max_context"],
                device=device,
                batches=bank,
                reset=bank.reset,
                communicator=communicator,
                parallelism=parallelism,
            )
            executor.checkpoint, executor.config = checkpoint, checkpoint.config
            from pathlib import Path

            executor.bundle, executor.program = Path(directory), program
            executor.weights = weights
            executor.decode_phases = program.get("decode_phases")
            executor.prefill_phases = program.get("prefill_phases")
            return executor
        except BaseException:
            if bank is not None:
                bank.close()
            release(buffers=weights.values())
            raise

    def _slot(self, slot):
        self.state.check(slot)

    def admit(self):
        self._check()
        free = self.state.free_slots()
        if not free:
            raise ValueError("request capacity exhausted")
        return self.admit_at(int(free[0]))

    def admit_at(self, slot):
        self._check()
        return self.state.reserve(slot, reset=self._admit_slot)

    def has_free_slot(self):
        self._check()
        return bool(self.state.free_slots())

    def retain(self, slot):
        """Keep a completed slot's state as a GPU-resident cache entry."""
        self._check()
        self._slot(slot)
        return self.state.retain(slot)

    def reclaim(self, slot, generation):
        """Reuse a retained slot without touching its preserved state."""
        self._check()
        return self.state.reclaim(slot, generation)

    def discard_retained(self, slot, generation):
        """Evict a retained GPU slot and reset its state."""
        self._check()
        self.state.discard_retained(slot, generation, release=self._release_slot)

    def export_state(self, slot, layout):
        """Read one committed slot into raw per-buffer storage bytes."""
        self._check()
        self._slot(slot)
        if slot in self.pending:
            raise ValueError("cannot export uncommitted verification state")
        if layout.packed_position not in (None, self.positions[slot]):
            raise ValueError("checkpoint extent differs from live position")
        self._materialize([slot])
        from akas.cache.transfer import export_slot

        return export_slot(self, layout, slot)

    def restore_state(self, slot, checkpoint, *, blocks=None):
        """Install a checkpoint into a freshly admitted slot."""
        self._check()
        self._slot(slot)
        if slot in self.pending:
            raise ValueError("cannot restore over uncommitted verification state")
        from akas.cache.checkpoint import StateLayout
        from akas.cache.transfer import restore_slot

        layout = StateLayout.from_executor(self)
        if layout.digest() != checkpoint.manifest["layout"]["digest"]:
            raise ValueError("checkpoint state layout differs from this executor")
        restore_slot(
            self,
            checkpoint.transfer_layout(layout),
            slot,
            checkpoint.payload,
            blocks=blocks,
        )
        if blocks is None or "positions" in blocks:
            self.positions[slot] = checkpoint.position
        self._synchronize()

    def release(self, slot):
        self._check()
        self.state.free(slot, release=self._release_slot)

    def run_batch(
        self, slots, sequences, *, chunk=1, phase=None, read=True, streams=None
    ):
        self._check()
        slots, sequences = self._validate_batch(slots, sequences, chunk)
        if streams:
            return self._execute_batch(
                slots, sequences, chunk, phase=phase, read=read, streams=streams
            )
        return self._execute_batch(slots, sequences, chunk, phase=phase, read=read)

    def _validate_batch(self, slots, sequences, chunk):
        slots, sequences = list(slots), [list(s) for s in sequences]
        if type(chunk) is not int or chunk < 1:
            raise ValueError("chunk must be a positive integer")
        if not slots or len(slots) != len(sequences):
            raise ValueError("invalid execution batch")
        for slot in slots:
            self._slot(slot)
            if slot in self.pending:
                raise ValueError("request has an uncommitted verification")
        if len(set(slots)) != len(slots):
            raise ValueError("duplicate request in one batch")
        for slot, sequence in zip(slots, sequences):
            if not 1 <= len(sequence) <= chunk:
                raise ValueError("invalid chunk length")
            if any(
                type(t) is not int or not 0 <= t < self.config.vocab for t in sequence
            ):
                raise ValueError("invalid token ID")
            if self.positions[slot] + len(sequence) > self.context:
                raise ValueError("context exhausted")
        return slots, sequences

    def decode(self, slots, tokens):
        self._check()
        slots, sequences = self._validate_batch(slots, [[t] for t in tokens], 1)
        count = self._phase_rows(1)
        result = []
        for start in range(0, len(slots), count):
            result.extend(
                self.run_batch(
                    slots[start : start + count], sequences[start : start + count]
                )
            )
        return result

    def _phase_rows(self, chunk, phase=None):
        records = getattr(self.batches, "records", ())
        if phase is None:
            phase = "decode" if chunk == 1 else "prefill"
        rows = [
            row["rows"]
            for row in records
            if row["phase"] == phase and row["chunk"] == chunk
        ]
        if not rows:
            return (
                self.capacity
                if chunk == 1
                else min(self.prefill_group_size, self.capacity)
            )
        if chunk > 1:
            bounded = [r for r in rows if r <= self.prefill_group_size]
            if bounded:
                return max(bounded)
        return max(rows)

    def prefill_geometry(self, requested=None):
        records = getattr(self.batches, "records", ())
        config = getattr(self, "prefill_phases", None) or {}
        phases = {
            "decode",
            "prefill",
            *(config.get(name) for name in ("short", "long") if config.get(name)),
        }
        if requested is None:
            requested = max(
                (row["chunk"] for row in records if row.get("dynamic_prefill")),
                default=32,
            )
        chunks = {row["chunk"] for row in records if row["phase"] in phases}
        if not chunks:
            return requested
        return min(
            (chunk for chunk in chunks if chunk >= requested), default=max(chunks)
        )

    def prefill_phase(self, prompts):
        config = getattr(self, "prefill_phases", None)
        if not config:
            return None
        threshold = config.get("threshold", 0)
        if any(len(prompt) >= threshold for prompt in prompts):
            return config.get("long")
        return config.get("short")

    def decode_steps(self, slots, tokens, steps, *, read=True):
        """Replay greedy steps with one control upload and optional final readback.

        This fixed request group is useful for throughput measurement. Request
        scheduling and EOS decisions still use decode(), one step at a time.
        """
        self._check()
        if type(steps) is not int or steps < 1:
            raise ValueError("decode steps must be positive")
        if tokens is None:
            slots = list(slots)
            if not slots or len(set(slots)) != len(slots):
                raise ValueError("invalid execution batch")
            for slot in slots:
                self._slot(slot)
                if slot in self.pending:
                    raise ValueError("request has an uncommitted verification")
            sequences = None
        else:
            slots, sequences = self._validate_batch(
                slots, [[token] for token in tokens], 1
            )
        if any(self.positions[slot] + steps > self.context for slot in slots):
            raise ValueError("context exhausted")
        self._materialize(slots)
        frame = self.batch(len(slots), 1, phase=self.decode_phase(slots))
        if not getattr(frame, "feedback", False):
            raise ValueError("compiled decode phase has no device token feedback")
        if tokens is None:
            if (
                getattr(frame, "slots", None) != tuple(slots)
                or not np.array_equal(
                    getattr(frame, "expected_positions", None), self.positions[slots]
                )
                or not np.array_equal(
                    getattr(frame, "expected_generations", None),
                    self.state.generations[slots],
                )
            ):
                raise ValueError(
                    "device feedback does not match the current request state"
                )
        else:
            frame.prepare(slots, sequences, self.positions)
        for _ in range(steps):
            frame.forward.run()
        self.last_frame = frame
        self.positions[slots] += steps
        frame.expected_positions = self.positions[slots].copy()
        frame.expected_generations = self.state.generations[slots].copy()
        if read:
            return (
                frame.buffers[frame.prediction]
                .to_numpy()[: len(slots)]
                .astype(int)
                .tolist()
            )
        return None

    def decode_phase(self, slots):
        """Select a context-specialized token phase when the program declares one."""
        config = getattr(self, "decode_phases", None)
        if not config:
            return None
        threshold = config.get("threshold", 0)
        if any(self.positions[slot] >= threshold for slot in slots):
            return config.get("long", "decode_long")
        return config.get("short", "decode")

    def batch(self, count, chunk=1, *, verify=False, phase=None):
        self._check()
        if (
            self.batches is None
            or type(count) is not int
            or not 1 <= count <= self.capacity
        ):
            raise ValueError("invalid execution batch size")
        return self.batches.select(
            count, chunk, phase="verify" if verify else phase
        )

    def prefill_batch(self, requests, sequences, chunk, *, on_chunk=None):
        self.last_restore = None
        # Scheduler turns contain slices. Select a context-specialized phase
        # using the same full prompt lengths as a single prefill() invocation.
        options = {}
        if getattr(self, "prefill_phases", None):
            options["full_prompts"] = [
                getattr(request, "prompt", sequence)
                for request, sequence in zip(requests, sequences, strict=True)
            ]
        streams = {}
        for request in requests:
            pending = getattr(request, "cache_stream", None)
            if pending is not None:
                streams[request.slot] = pending
        if streams:
            result = self.prefill(
                [r.slot for r in requests],
                sequences,
                chunk=self.prefill_geometry(chunk),
                on_chunk=on_chunk,
                streams=streams,
                **options,
            )
            for request in requests:
                request.cache_stream = None
            return result
        return self.prefill(
            [r.slot for r in requests],
            sequences,
            chunk=self.prefill_geometry(chunk),
            on_chunk=on_chunk,
            **options,
        )

    def _prefill_groups(
        self,
        slots,
        sequences,
        chunk,
        *,
        check=None,
        on_chunk=None,
        streams=None,
        start=False,
        phase=None,
    ):
        self._check()
        slots, sequences = self._validate_batch(slots, sequences, chunk)
        result = []
        group_size = self._phase_rows(chunk, phase)
        if (
            phase is None
            and start
            and any(
                row["phase"] == "prefill_start"
                and row["chunk"] == chunk
                and row["rows"] >= len(slots)
                for row in getattr(self.batches, "records", ())
            )
        ):
            phase = "prefill_start"
        for start_row in range(0, len(slots), group_size):
            if check is not None:
                check()
            stop = start_row + group_size
            result.extend(
                self.run_batch(
                    slots[start_row:stop],
                    sequences[start_row:stop],
                    chunk=chunk,
                    phase=phase,
                    streams=streams,
                )
            )
            if on_chunk is not None:
                on_chunk(
                    slots[start_row:stop], sequences[start_row:stop], self.last_frame
                )
        return result

    def prefill(
        self,
        slots,
        prompts,
        *,
        chunk=None,
        check=None,
        on_chunk=None,
        streams=None,
        full_prompts=None,
    ):
        """Execute chunks and consume exposed features before their workspace is reused.

        on_chunk receives slots, token sequences and the actual compiled frame,
        including intermediate chunks whose vocabulary projection was removed.
        """
        self._check()
        slots, prompts = list(slots), [list(p) for p in prompts]
        if chunk is None:
            chunk = self.prefill_geometry()
        if (
            type(chunk) is not int
            or chunk < 1
            or not slots
            or len(slots) != len(prompts)
        ):
            raise ValueError("invalid prefill batch")
        # Validate the whole input before executing any prefix.
        for slot in slots:
            self._slot(slot)
        if len(set(slots)) != len(slots) or any(
            slot in self.pending
            or not prompt
            or self.positions[slot] + len(prompt) > self.context
            or any(type(t) is not int or not 0 <= t < self.config.vocab for t in prompt)
            for slot, prompt in zip(slots, prompts)
        ):
            raise ValueError("invalid prefill sequence")
        budget = self.prefill_geometry(chunk)
        config = getattr(self, "prefill_phases", None) or {}
        selected_phase = self.prefill_phase(
            prompts if full_prompts is None else full_prompts
        )
        state_name = (
            config.get(
                "long_state" if selected_phase == config.get("long") else "short_state",
                "prefill_state",
            )
            if config
            else "prefill_state"
        )
        phases = {selected_phase} if selected_phase else {"decode", "prefill"}
        qualified = {
            row["chunk"]
            for row in getattr(self.batches, "records", ())
            if row["phase"] in phases and row["chunk"] <= budget
        }
        if not qualified and selected_phase:
            raise ValueError("no qualified geometry for selected prefill phase")
        qualified = qualified or {budget}
        dynamic = any(
            row.get("dynamic_prefill") for row in getattr(self.batches, "records", ())
        )
        predicted = [None] * len(slots)
        self.last_prefill_chunk, self.last_prefill_frame = None, None
        streams = {} if streams is None else streams
        begin = 0
        while begin < max(map(len, prompts)):
            if check is not None:
                check()
            remaining = max(len(prompt) - begin for prompt in prompts)
            wanted = min(budget, remaining)
            chunk = min(
                (value for value in qualified if value >= wanted),
                default=max(qualified),
            )
            active = [i for i, prompt in enumerate(prompts) if begin < len(prompt)]
            state_only = [
                row
                for row in getattr(self.batches, "records", ())
                if row["phase"] == state_name and row["chunk"] == chunk
            ]
            intermediate = (
                [i for i in active if begin + chunk < len(prompts[i])]
                if state_only
                else []
            )
            if intermediate:
                state_rows = [row["rows"] for row in state_only]
                bounded = [r for r in state_rows if r <= self.prefill_group_size]
                group_size = max(bounded) if bounded else max(state_rows)
                for start in range(0, len(intermediate), group_size):
                    indexes = intermediate[start : start + group_size]
                    self._execute_batch(
                        [slots[i] for i in indexes],
                        [prompts[i][begin : begin + chunk] for i in indexes],
                        chunk,
                        phase=state_name,
                        read=False,
                        streams=streams,
                    )
                    if on_chunk is not None:
                        on_chunk(
                            [slots[i] for i in indexes],
                            [prompts[i][begin : begin + chunk] for i in indexes],
                            self.last_frame,
                        )
                    if check is not None:
                        check()
            # A short request should not pay for a long neighbour's launch.
            # Intermediate requests still advance in lockstep by a full chunk.
            groups = {}
            for i in active:
                if i in intermediate:
                    continue
                size = chunk
                if dynamic:
                    wanted = min(chunk, len(prompts[i]) - begin)
                    size = min(value for value in qualified if value >= wanted)
                groups.setdefault(size, []).append(i)
            for size, final in groups.items():
                result = self._prefill_groups(
                    [slots[i] for i in final],
                    [prompts[i][begin : begin + size] for i in final],
                    size,
                    check=check,
                    on_chunk=on_chunk,
                    streams=streams,
                    start=(
                        begin == 0 and all(self.positions[slots[i]] == 0 for i in final)
                    ),
                    phase=selected_phase,
                )
                for index, token in zip(final, result):
                    predicted[index] = token
                self.last_prefill_chunk = size
                self.last_prefill_frame = getattr(self, "last_frame", None)
            begin += chunk
        if check is not None:
            check()
        return predicted

    def verify(self, slots, sequences, *, chunk):
        return self._verify(slots, sequences, chunk=chunk, phase="verify")

    def verify_tree(self, slots, sequences, parents, *, chunk, certificate=False, limits=None):
        """Verify a root-plus-tree block with ancestor-masked attention."""
        parents = self._validated_parents(slots, sequences, parents, chunk)
        return self._verify(
            slots, sequences, chunk=chunk, phase="verify_tree",
            tree_parents=parents, certificate=certificate, limits=limits,
        )

    @staticmethod
    def _validated_parents(slots, sequences, parents, chunk):
        import numpy as np

        if not isinstance(parents, np.ndarray):
            parents = np.asarray(parents, dtype="int32")
        if parents.ndim != 2 or parents.shape[1] != chunk:
            raise ValueError("tree parent geometry differs from verification chunk")
        if len(slots) != len(sequences) or len(slots) != len(parents):
            raise ValueError("tree verification requires one parent row per request")
        if np.any(parents[:, 0] != -1) or np.any(parents[:, 1:] < 0):
            raise ValueError("tree root must be -1 and every other node needs a parent")
        if any(
            int(parents[row, node]) >= node
            for row in range(len(parents))
            for node in range(1, chunk)
        ):
            raise ValueError("tree parents must precede their children")
        return parents

    def advance_tree(self, slots, sequences, parents, accepted_nodes, *, chunk):
        """Advance through an existing tree graph without reading predictions."""
        slots = tuple(slots)
        accepted_nodes = tuple(accepted_nodes)
        parents = self._validated_parents(slots, sequences, parents, chunk)
        if not slots or len(slots) != len(accepted_nodes):
            raise ValueError("tree advance requires one accepted node per request")
        self._verify(
            slots,
            sequences,
            chunk=chunk,
            phase="verify_tree",
            tree_parents=parents,
            read=False,
        )
        try:
            return self.commit_tree(slots, accepted_nodes)
        except BaseException:
            self.discard(slots)
            raise

    def _verify(
        self, slots, sequences, *, chunk, phase, tree_parents=None,
        certificate=False, limits=None, read=True,
    ):
        self._check()
        slots, sequences = self._validate_batch(slots, sequences, chunk)
        self._materialize(slots)
        frame = self.batches.select(len(slots), chunk, phase=phase)
        if not read and "certificate_limit" in getattr(frame, "inputs", {}):
            raise ValueError("forced tree advance requires a non-certificate program")
        if getattr(frame, "verification", None) is not None:
            raise ValueError("verification workspace already has pending requests")
        if frame.commit_forward is None:
            raise ValueError("program has no verification commit phase")
        frame.prepare(slots, sequences, self.positions)
        if tree_parents is not None:
            from akas.memory.transfer import write

            if "tree_parent" not in frame.inputs:
                raise ValueError("verification phase has no tree parent input")
            padded = np.full((frame.rows, chunk), -1, dtype="int32")
            padded[: len(slots)] = tree_parents
            write(
                self.device,
                frame.forward.buffers[frame.inputs["tree_parent"]],
                padded.reshape(-1),
            )
        if certificate:
            from akas.memory.transfer import write

            if "certificate_limit" not in frame.inputs:
                raise ValueError("verification phase has no certificate input")
            values = np.zeros(frame.rows, dtype="int32")
            requested = (
                [len(sequence) for sequence in sequences]
                if limits is None
                else limits
            )
            if len(requested) != len(slots):
                raise ValueError("certificate limits must match verification rows")
            values[: len(slots)] = requested
            write(
                self.device,
                frame.forward.buffers[frame.inputs["certificate_limit"]],
                values,
            )
        frame.forward.run()
        if not read:
            result = None
        elif certificate:
            accepted = (
                frame.forward.buffers["certificate_accepted"]
                .to_numpy()
                .reshape(frame.rows)
            )
            counts = (
                frame.forward.buffers["certificate_count"]
                .to_numpy()
                .reshape(frame.rows)
            )
            emitted = (
                frame.forward.buffers["certificate_emitted"]
                .to_numpy()
                .reshape(frame.rows, chunk)
            )
            result = [
                accepted[: len(slots)].tolist(),
                counts[: len(slots)].tolist(),
                [
                    emitted[row, : int(counts[row])].tolist()
                    for row in range(len(slots))
                ],
            ]
        else:
            predictions = (
                frame.forward.buffers[frame.prediction]
                .to_numpy()
                .reshape(frame.rows, chunk)
            )
            result = [
                predictions[row, : len(sequence)].tolist()
                for row, sequence in enumerate(sequences)
            ]
        frame.verification = (tuple(slots), tuple(map(len, sequences)))
        frame.tree_parents = (
            None
            if tree_parents is None
            else np.asarray(tree_parents, dtype="int32").copy()
        )
        for slot in slots:
            self.pending[slot] = frame
        return result

    def commit(self, slots, accepted):
        self._check()
        slots, accepted = tuple(slots), tuple(accepted)
        if not slots or len(slots) != len(accepted) or slots[0] not in self.pending:
            raise ValueError("no matching pending verification")
        frame = self.pending[slots[0]]
        expected, lengths = frame.verification
        if slots != expected or any(
            self.pending.get(slot) is not frame for slot in slots
        ):
            raise ValueError("commit must cover its complete verification batch")
        if any(
            type(count) is not int or not 0 <= count <= length
            for count, length in zip(accepted, lengths)
        ):
            raise ValueError("invalid accepted prefix")
        from akas.memory.transfer import write

        values = np.zeros(frame.rows, dtype="int32")
        values[: len(accepted)] = accepted
        write(self.device, frame.forward.buffers[frame.inputs["lengths"]], values)
        frame.commit_forward.run()
        for slot, count in zip(slots, accepted):
            self.positions[slot] += count
            del self.pending[slot]
        frame.verification = None

    def commit_tree(self, slots, accepted_nodes):
        """Commit the accepted root-to-node paths of a tree verification."""
        self._check()
        slots, accepted_nodes = tuple(slots), tuple(accepted_nodes)
        if (
            not slots
            or len(slots) != len(accepted_nodes)
            or slots[0] not in self.pending
        ):
            raise ValueError("no matching pending tree verification")
        frame = self.pending[slots[0]]
        expected, lengths = frame.verification
        parents = getattr(frame, "tree_parents", None)
        if (
            parents is None
            or slots != expected
            or any(self.pending.get(slot) is not frame for slot in slots)
        ):
            raise ValueError("commit must cover its complete tree batch")
        if any(
            type(node) is not int or not 0 <= node < frame.chunk or node >= lengths[row]
            for row, node in enumerate(accepted_nodes)
        ):
            raise ValueError("invalid accepted tree node")
        counts = []
        for row, node in enumerate(accepted_nodes):
            depth = 0
            cursor = node
            while cursor > 0:
                depth += 1
                cursor = int(parents[row, cursor])
                if cursor < 0:
                    raise ValueError("accepted tree node is not rooted")
            counts.append(depth + 1)
        from akas.memory.transfer import write

        values = np.zeros(frame.rows, dtype="int32")
        values[: len(counts)] = counts
        write(self.device, frame.forward.buffers[frame.inputs["lengths"]], values)
        nodes = np.zeros(frame.rows, dtype="int32")
        nodes[: len(accepted_nodes)] = accepted_nodes
        write(
            self.device,
            frame.forward.buffers[frame.inputs["tree_accepted"]],
            nodes,
        )
        frame.commit_forward.run()
        for slot, count in zip(slots, counts):
            self.positions[slot] += count
            del self.pending[slot]
        frame.verification = None
        frame.tree_parents = None
        return counts

    def discard(self, slots):
        self._check()
        slots = tuple(slots)
        if not slots or slots[0] not in self.pending:
            raise ValueError("no matching pending verification")
        frame = self.pending[slots[0]]
        if frame.verification[0] != slots:
            raise ValueError("discard must cover its complete verification batch")
        for slot in slots:
            del self.pending[slot]
        frame.verification = None

    def generate(
        self, prompt, *, max_tokens=128, chat=True, tokenizer=None, sampling="device"
    ):
        from akas.generation.greedy import generate_scheduled

        tokenizer = self.checkpoint.tokenizer if tokenizer is None else tokenizer
        return generate_scheduled(
            self,
            prompt,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            chat=chat,
            sampling=sampling,
        )

    def _admit_slot(self, slot):
        if self._reset_state is None:
            raise NotImplementedError
        self._reset_state(slot)

    def _release_slot(self, slot):
        if self._reset_state is None:
            raise NotImplementedError
        program = getattr(self, "program", None) or {}
        if program.get("model_options", {}).get("kv_dtype") == "sealkv":
            # Older reset graphs clear flags and scales but leave code rows
            # beyond a shorter next occupant's prefix intact.
            from akas.cache.transfer import clear_sealed_codes

            clear_sealed_codes(self, slot, int(self.positions[slot]))
        self._reset_state(slot)
        for journal in self.journals.values():
            journal.dirty[slot] = False

    def _execute_streaming(self, frame, slots, sequences, streams):
        from akas.cache.transfer import LayerRestorePlan

        plan = LayerRestorePlan(self, slots, streams, map(len, sequences))
        try:
            return frame.run(
                slots,
                sequences,
                self.positions,
                runner=plan.run,
            )
        finally:
            plan.close()

    def _run_streaming_forward(self, frame, streams):
        from akas.cache.transfer import LayerRestorePlan

        plan = LayerRestorePlan(self, frame.slots, streams, frame.lengths)
        try:
            plan.run(frame.forward)
        finally:
            plan.close()

    def _execute_batch(
        self, slots, sequences, chunk, *, phase=None, read=True, streams=None
    ):
        if self.batches is None:
            raise NotImplementedError
        self._materialize(slots)
        if phase is None and chunk == 1:
            phase = self.decode_phase(slots)
        frame = self.batches.select(len(slots), chunk, phase=phase)
        active = (
            {slot: streams[slot] for slot in slots if slot in streams}
            if streams
            else {}
        )
        if active:
            for slot in active:
                streams.pop(slot, None)
            if read:
                result = self._execute_streaming(frame, slots, sequences, active)
            else:
                frame.prepare(slots, sequences, self.positions)
                self._run_streaming_forward(frame, active)
                result = None
            self.last_frame = frame
            for slot, sequence in zip(slots, sequences):
                self.positions[slot] += len(sequence)
            return result
        if read:
            result = frame.run(slots, sequences, self.positions)
        else:
            frame.prepare(slots, sequences, self.positions)
            frame.forward.run()
            result = None
        self.last_frame = frame
        for slot, sequence in zip(slots, sequences):
            self.positions[slot] += len(sequence)
        return result

    def _close_resources(self):
        if self.batches is None:
            raise NotImplementedError
        for journal in self.journals.values():
            journal.close()
        self.journals.clear()
        self.batches.close()
        from akas.execution.workspace import release

        release(buffers=getattr(self, "weights", {}).values())

    def _materialize(self, slots, *, window=None):
        windows = {}
        for (rows, journal_window), journal in self.journals.items():
            if window is None or journal_window != window:
                windows.setdefault(journal_window, []).append((rows, journal))
        for candidates in windows.values():
            dirty = [slot for slot in slots if candidates[0][1].dirty[slot]]
            if not dirty:
                continue
            fit = [pair for pair in candidates if pair[0] >= len(dirty)]
            _, journal = min(fit) if fit else max(candidates)
            journal.materialize(dirty)

    def close(self):
        if self.closed:
            return
        self._check()
        self._close_resources()
        self.state.clear()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
