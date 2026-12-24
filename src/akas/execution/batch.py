"""Request-row inputs for any compiled token phase."""

import numpy as np
from akas.memory.transfer import write, write_many
from akas.profiling import timed


class Batch:
    def __init__(
        self,
        forward,
        *,
        rows,
        chunk,
        inputs,
        prediction,
        owner=None,
        phase=None,
        features=None,
    ):
        if type(rows) is not int or rows < 1 or type(chunk) is not int or chunk < 1:
            raise ValueError("batch geometry must contain positive integers")
        self.forward, self.rows, self.chunk = forward, rows, chunk
        self.inputs, self.prediction = dict(inputs), prediction
        self.owner, self.phase = owner, phase
        self.features = dict(features or {})
        self.commit_forward = None
        if set(self.inputs) - {
            "tokens",
            "mapping",
            "positions",
            "lengths",
            "head_positions",
            "head_active",
            "tree_parent",
            "tree_accepted",
            "certificate_limit",
            "history",
        }:
            raise ValueError("unknown request input field")
        if "tokens" not in self.inputs or "lengths" not in self.inputs:
            raise ValueError("token phases require token and length bindings")

    def attach_commit(self, forward):
        self.commit_forward = forward

    def prepare(self, slots, sequences, positions):
        if (
            not slots
            or len(slots) != len(sequences)
            or len(slots) > self.rows
            or len(set(slots)) != len(slots)
        ):
            raise ValueError("invalid request-row batch")
        if any(not 1 <= len(sequence) <= self.chunk for sequence in sequences):
            raise ValueError("invalid request chunk length")
        tokens = np.zeros((self.rows, self.chunk), dtype="int32")
        mapping = np.full(self.rows, -1, dtype="int32")
        starts = np.zeros(self.rows, dtype="int32")
        lengths = np.zeros(self.rows, dtype="int32")
        for row, (slot, sequence) in enumerate(zip(slots, sequences)):
            if type(slot) is not int or not 0 <= slot < len(positions):
                raise ValueError("request mapping is outside state pool")
            mapping[row], starts[row], lengths[row] = (
                slot,
                positions[slot],
                len(sequence),
            )
            tokens[row, : len(sequence)] = sequence
        fields = dict(
            tokens=tokens.reshape(-1),
            mapping=mapping,
            positions=starts,
            lengths=lengths,
            head_positions=starts + np.maximum(lengths - 1, 0),
            head_active=(lengths != 0).astype("int32"),
        )
        updates = []
        for field, name in self.inputs.items():
            if field not in fields:
                continue
            buffer = self.forward.buffers[name]
            values = fields[field]
            if self.chunk > 1 and buffer.shape == (self.rows * self.chunk,):
                if field == "head_positions":
                    values = (starts[:, None] + np.arange(self.chunk)[None, :]).reshape(
                        -1
                    )
                elif field == "head_active":
                    values = (
                        (np.arange(self.chunk)[None, :] < lengths[:, None])
                        .astype("int32")
                        .reshape(-1)
                    )
            updates.append((buffer, values))
        write_many(self.forward.device, updates)
        self.slots, self.lengths = tuple(slots), lengths[: len(slots)].copy()
        self._feedback_state = None

    @property
    def buffers(self):
        return self.forward.buffers

    @property
    def kernels(self):
        return self.forward.kernels

    @property
    def calls(self):
        return [(entry[0], entry[1]) for entry in self.forward.plan]

    @property
    def commit_calls(self):
        if self.commit_forward is None:
            return []
        return [(entry[0], entry[1]) for entry in self.commit_forward.plan]

    @property
    def graph(self):
        return self.forward.graph

    def write(self, name, values):
        self._feedback_state = None
        write(self.forward.device, self.buffers[name], values)

    def feature(self, name):
        return self.buffers[self.features[name]]

    def commit(self, accepted):
        if self.owner is None:
            raise ValueError("batch has no request owner")
        self.owner.commit(self.slots, accepted)

    def discard(self):
        if self.owner is None:
            raise ValueError("batch has no request owner")
        self.owner.discard(self.slots)

    def run(self, slots, sequences, positions=None, *, runner=None):
        if positions is None:
            if self.owner is None:
                raise ValueError("batch has no request owner")
            if self.phase == "verify":
                return self.owner.verify(slots, sequences, chunk=self.chunk)
            return self.owner.run_batch(
                slots, sequences, chunk=self.chunk, phase=self.phase
            )
        use_feedback = bool(
            getattr(self, "feedback", False)
            and self.chunk == 1
            and slots
            and len(slots) == len(sequences)
            and all(len(s) == 1 for s in sequences)
        )
        state_gens = (
            None
            if not use_feedback or self.owner is None
            else tuple(int(self.owner.state.generations[s]) for s in slots)
        )
        cur_state = (
            (
                tuple(slots),
                tuple(int(positions[s]) for s in slots),
                tuple(int(s[0]) for s in sequences),
                state_gens,
            )
            if use_feedback
            else None
        )
        if not use_feedback or getattr(self, "_feedback_state", None) != cur_state:
            self.prepare(slots, sequences, positions)
        if runner is None:
            self.forward.run()
        else:
            runner(self.forward)
        values = self.forward.buffers[self.prediction].to_numpy()[: len(slots)]
        if values.dtype == np.int32:
            result = [int(value) for value in values]
        else:
            result = values.tolist()
        if use_feedback:
            self._feedback_state = (
                tuple(slots),
                tuple(int(positions[s]) + 1 for s in slots),
                tuple(result),
                state_gens,
            )
        else:
            self._feedback_state = None
        return result


class BatchBank:
    """Select compiled phase geometries while sharing weights and request state."""

    def __init__(
        self,
        directory,
        device,
        records,
        weights,
        *,
        graphs=True,
        reset=None,
        state_arena=False,
        scratch_arena=False,
        communicator=None,
        parallelism=None,
    ):
        self.directory, self.device = directory, device
        self.owner = None
        self.records, self.weights = tuple(records), dict(weights)
        self.graphs, self.frames, self.states = graphs, {}, {}
        self.communicator = communicator
        self.parallelism = parallelism
        self.reset_record, self.reset_forward = reset, None
        self.owned_controls = []
        self.owned_states = []
        self.kernel_cache = (
            {} if getattr(device, "info", {}).get("provider") == "cuda" else None
        )
        self.scratch_pool = None
        self.state_arena_enabled, self.state_arena = state_arena, None
        self.state_sizes = {}
        if not self.records:
            raise ValueError("program needs at least one phase geometry")
        identities = [(row["phase"], row["rows"], row["chunk"]) for row in self.records]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate compiled phase geometry")
        if self.kernel_cache is not None:
            import json
            from math import prod
            from akas.artifacts.read import artifact_path
            from akas.execution.workspace import ArenaScratchPool, ScratchPool
            from akas.graph import Graph
            from tensor.runtime.dtypes import dtype

            capacities = []
            scratch_graphs = []
            for row in self.records:
                manifest = json.loads(artifact_path(directory, row).read_text())
                buffers = {b["name"]: b for b in manifest["forward"]["buffers"]}
                for name, spec in buffers.items():
                    if spec["role"] == "state" and spec.get("alias_of") is None:
                        size = prod(spec["shape"]) * dtype(spec["dtype"]).itemsize
                        self.state_sizes[name] = max(
                            size, self.state_sizes.get(name, 0)
                        )
                if scratch_arena:
                    scratch_graphs.append(Graph.from_metadata(manifest["forward"]))
                    continue
                groups = manifest.get(
                    "allocations",
                    [
                        [n]
                        for n, b in buffers.items()
                        if b["role"] == "scratch" and b.get("alias_of") is None
                    ],
                )
                sizes = sorted(
                    (
                        max(
                            prod(buffers[n]["shape"])
                            * dtype(buffers[n]["dtype"]).itemsize
                            for n in group
                        )
                        for group in groups
                    ),
                    reverse=True,
                )
                capacities.extend([0] * max(0, len(sizes) - len(capacities)))
                for slot, size in enumerate(sizes):
                    capacities[slot] = max(capacities[slot], size)
            self.scratch_pool = (
                ArenaScratchPool(device, scratch_graphs)
                if scratch_arena
                else ScratchPool(device, capacities)
            )

    def load_states(self):
        """Materialize each distinct persistent state layout once."""
        import json
        from pathlib import Path

        for record in self.records:
            key = (record["phase"], record["rows"], record["chunk"])
            if key in self.frames:
                continue
            try:
                manifest = json.loads(
                    (Path(self.directory) / record["path"]).read_text()
                )
                declared = manifest.get("forward", {}).get("buffers", ())
                values = (
                    declared.values() if isinstance(declared, dict) else declared
                )
                needed = {
                    spec["name"]
                    for spec in values
                    if spec.get("role") == "state"
                    and spec.get("alias_of") is None
                }
            except (OSError, ValueError, KeyError):
                needed = None
            if needed is not None and needed <= self.states.keys():
                continue
            self._load(record)
        return self.states

    def select(self, count, chunk, *, phase=None):
        phase = ("decode" if chunk == 1 else "prefill") if phase is None else phase
        choices = [
            row
            for row in self.records
            if row["phase"] == phase and row["rows"] >= count and row["chunk"] == chunk
        ]
        if not choices:
            raise ValueError("program has no qualified phase geometry for this batch")
        record = min(choices, key=lambda row: row["rows"])
        key = (record["phase"], record["rows"], record["chunk"])
        if key not in self.frames:
            self.frames[key] = self._load(record)
        return self.frames[key]

    def select_window(self, count, tokens, *, phase="verify", limit=None, chunks=None):
        """Use the smallest qualified window that fits the live token budget."""
        if type(count) is not int or count < 1 or type(tokens) is not int or tokens < 1:
            raise ValueError("invalid window request")
        choices = [
            row
            for row in self.records
            if row["phase"] == phase
            and row["rows"] >= count
            and row["chunk"] >= tokens
            and (limit is None or row["chunk"] <= limit)
            and (chunks is None or row["chunk"] in chunks)
        ]
        if not choices:
            raise ValueError("program has no qualified window for this batch")
        record = min(choices, key=lambda row: (row["chunk"], row["rows"]))
        return self.select(count, record["chunk"], phase=phase)

    @timed("load_phase")
    def _load(self, record):
        import json
        from pathlib import Path
        from akas.graph import Graph
        from akas.execution.forward import Forward

        root = Path(self.directory).resolve()
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("phase path escapes program")
        manifest = json.loads(path.read_text())
        graph = Graph.from_metadata(manifest["forward"])
        supplied = {
            name: value for name, value in self.weights.items() if name in graph.buffers
        }
        supplied.update(
            (name, value)
            for name, value in self.states.items()
            if name in graph.buffers
        )
        controls, forward = [], None
        try:
            if self.state_arena_enabled:
                from akas.memory.arena import UploadArena

                if self.state_arena is None:
                    self.state_arena = UploadArena(
                        self.device, self.state_sizes.values()
                    )
                for name, spec in graph.buffers.items():
                    if (
                        spec.role == "state"
                        and spec.alias_of is None
                        and name not in supplied
                    ):
                        value = self.state_arena.empty(
                            spec.shape, spec.dtype, zero=True
                        )
                        self.owned_states.append(value)
                        self.states[name] = supplied[name] = value
            for name, spec in graph.buffers.items():
                if spec.role in ("input", "output") and spec.alias_of is None:
                    host = np.zeros(
                        spec.shape,
                        dtype="float32" if spec.dtype == "bfloat16" else spec.dtype,
                    )
                    value = (
                        self.device.from_numpy(host, dtype=spec.dtype)
                        if spec.dtype == "bfloat16"
                        else self.device.from_numpy(host)
                    )
                    controls.append(value)
                    supplied[name] = value
            forward = Forward(
                root,
                self.device,
                supplied,
                filename=record["path"],
                graphs=self.graphs,
                scratch_pool=self.scratch_pool,
                kernel_cache=self.kernel_cache,
                communicator=self.communicator,
                parallelism=self.parallelism,
            )
            frame = Batch(
                forward,
                rows=record["rows"],
                chunk=record["chunk"],
                inputs=record["inputs"],
                prediction=record["prediction"],
                owner=self.owner,
                phase=record["phase"],
                features=record.get("features"),
            )
            frame.feedback = record.get("feedback", False)
            if record.get("commit") is not None:
                import json
                from akas.graph import Graph

                commit_manifest = json.loads(
                    (root / record["commit"]["path"]).read_text()
                )
                commit_graph = Graph.from_metadata(commit_manifest["forward"])
                frame.attach_commit(
                    Forward(
                        root,
                        self.device,
                        {name: forward.buffers[name] for name in commit_graph.buffers},
                        filename=record["commit"]["path"],
                        graphs=self.graphs,
                        communicator=self.communicator,
                        parallelism=self.parallelism,
                    )
                )
            self._adopt_states(forward)
            self.owned_controls.extend(controls)
            return frame
        except BaseException:
            if forward is not None:
                forward.close()
            for value in reversed(controls):
                value.release()
            raise

    def _adopt_states(self, forward):
        states = {
            name: forward.buffers[name]
            for name, spec in forward.definition.buffers.items()
            if spec.role == "state" and spec.alias_of is None
        }
        owned_ids = {id(value) for value in states.values()}
        self.owned_states.extend(
            value for value in forward.workspace.owned if id(value) in owned_ids
        )
        forward.workspace.owned[:] = [
            value for value in forward.workspace.owned if id(value) not in owned_ids
        ]
        self.states.update(states)

    def reset(self, slot):
        from pathlib import Path
        import json
        from akas.graph import Graph
        from akas.execution.forward import Forward

        if self.reset_record is None:
            # A stateless model, or a cache masked by logical positions, can
            # declare no reset work. Slot bookkeeping still belongs to Executor.
            return
        if self.reset_forward is None:
            manifest = json.loads(
                (Path(self.directory) / self.reset_record["path"]).read_text()
            )
            graph = Graph.from_metadata(manifest["forward"])
            supplied = {
                name: value
                for name, value in self.states.items()
                if name in graph.buffers
            }
            mapping = self.device.from_numpy(np.zeros((1,), dtype="int32"))
            supplied[self.reset_record["mapping"]] = mapping
            try:
                self.reset_forward = Forward(
                    self.directory,
                    self.device,
                    supplied,
                    filename=self.reset_record["path"],
                    graphs=self.graphs,
                    communicator=self.communicator,
                    parallelism=self.parallelism,
                )
            except BaseException:
                mapping.release()
                raise
            self.owned_controls.append(mapping)
            self._adopt_states(self.reset_forward)
        write(
            self.device,
            self.reset_forward.buffers[self.reset_record["mapping"]],
            np.array([slot], dtype="int32"),
        )
        self.reset_forward.run()

    def close(self):
        for frame in reversed(tuple(self.frames.values())):
            if frame.commit_forward is not None:
                frame.commit_forward.close()
            frame.forward.close()
        if self.reset_forward is not None:
            self.reset_forward.close()
            self.reset_forward = None
        if self.kernel_cache is not None:
            from akas.execution.workspace import release

            release(kernels=self.kernel_cache.values())
            self.kernel_cache.clear()
        if self.scratch_pool is not None:
            self.scratch_pool.close()
        for value in reversed((*self.owned_controls, *self.owned_states)):
            value.release()
        if self.state_arena is not None:
            self.state_arena.close()
        self.frames.clear()
        self.owned_controls.clear()
        self.owned_states.clear()
        self.states.clear()
