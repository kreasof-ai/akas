"""Proposal heads share acceptance and protected-prefix commit semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from akas.generation.speculative.decoding import SpeculativeDecoder


class Target:
    def __init__(self):
        self.capacity, self.context = 4, 32
        self.config = SimpleNamespace(vocab=100)
        self.positions = np.zeros(4, dtype="int32")
        self.pending = None

    def verify(self, slots, sequences, *, chunk):
        assert self.pending is None
        self.pending = slots
        return [[(token + 1) % 100 for token in sequence] for sequence in sequences]

    def commit(self, slots, counts):
        assert self.pending == slots
        self.positions[slots] += counts
        self.pending = None

    def discard(self, slots):
        assert self.pending == slots
        self.pending = None


class FixtureHead:
    def __init__(self, proposals):
        self.proposals = proposals
        self.repairs = []

    def propose(self, requests, limits, *, target):
        return [proposal[:limit] for proposal, limit in zip(self.proposals, limits)]

    def repair(self, requests, outputs, positions, *, target, chunk):
        self.repairs.append((outputs, positions))


def requests():
    return [SimpleNamespace(slot=3, output=[3], limit=12),
            SimpleNamespace(slot=1, output=[8], limit=12)]


def test_generic_head_acceptance_and_mismatch_share_one_commit_flow():
    target = Target()
    head = FixtureHead([[4, 5, 6], [9, 55, 56]])
    decoder = SpeculativeDecoder(target, head)
    result = decoder.decode_many(requests())
    assert result == [[4, 5, 6, 7], [9, 10]]
    np.testing.assert_array_equal(target.positions, [0, 2, 0, 4])
    assert head.repairs == [(result, [0, 0])]
    assert target.pending is None
    assert decoder.stats == dict(rounds=1, request_rounds=2, proposed=6, accepted=4, emitted=6)


def test_request_limits_bound_proposals_and_bonus_tokens():
    target = Target()
    head = FixtureHead([[4, 5, 6], [9, 10, 11]])
    decoder = SpeculativeDecoder(target, head)
    batch = requests()
    batch[0].limit = 2
    batch[1].limit = 3
    assert decoder.decode_many(batch) == [[4], [9, 10]]
    np.testing.assert_array_equal(target.positions, [0, 2, 0, 1])


def test_incomplete_verification_discards_pending_state():
    target = Target()
    verify = target.verify
    target.verify = lambda *args, **kwargs: verify(*args, **kwargs)[:1]
    decoder = SpeculativeDecoder(target, FixtureHead([[4], [9]]))
    with pytest.raises(ValueError, match="incomplete batch"):
        decoder.decode_many(requests())
    assert target.pending is None
    np.testing.assert_array_equal(target.positions, 0)


@pytest.mark.parametrize("proposals,expected", [([[], []], 1), ([[4], [9]], 2)])
def test_filtered_proposals_use_smallest_qualified_verifier(proposals, expected):
    target = Target()
    records = [dict(phase="verify", rows=4, chunk=chunk) for chunk in (1, 2, 4)]
    selected, verified, repaired = [], [], []

    def select(count, tokens, *, limit, chunks=None):
        choices = [r["chunk"] for r in records if r["chunk"] >= tokens
                   and r["chunk"] <= limit and (chunks is None or r["chunk"] in chunks)]
        value = min(choices)
        selected.append(value)
        return SimpleNamespace(chunk=value)

    target.batches = SimpleNamespace(records=records, select_window=select)
    original = target.verify
    def verify(*args, **kwargs):
        verified.append(kwargs["chunk"])
        return original(*args, **kwargs)
    target.verify = verify
    head = FixtureHead(proposals)
    head.repair = lambda *args, **kwargs: repaired.append(kwargs["chunk"])
    result = SpeculativeDecoder(target, head, window=4).decode_many(requests())
    assert selected == [4, expected]
    assert verified == repaired == [expected]
    assert result == ([[4], [9]] if expected == 1 else [[4, 5], [9, 10]])


def test_filtered_verification_keeps_shared_head_geometry_constraints():
    target = Target()
    records = [dict(phase="verify", rows=4, chunk=chunk) for chunk in (1, 2, 4)]
    records.append(dict(phase="proposal", rows=4, chunk=4))
    target.batches = SimpleNamespace(records=records)
    def select(count, tokens, *, limit, chunks):
        assert chunks == {4}
        return SimpleNamespace(chunk=4)
    target.batches.select_window = select
    original = target.verify
    def verify(*args, **kwargs):
        assert kwargs["chunk"] == 4
        return original(*args, **kwargs)
    target.verify = verify
    head = FixtureHead([[], []])
    head.phase = "proposal"
    assert SpeculativeDecoder(target, head).decode_many(requests()) == [[4], [9]]


class AcceptAllTarget:
    capacity, context = 2, 32

    def __init__(self):
        self.config = SimpleNamespace(vocab=100)
        self.positions = np.zeros(2, dtype=np.int32)
        self.batches = SimpleNamespace(
            records=[dict(phase="verify_tree", rows=1, chunk=w) for w in (2, 4, 8, 16)]
        )
        self.prefills = []
        self.advances = []

    def prefill_batch(self, requests, sequences, chunk, *, on_chunk=None):
        self.prefills.append((list(requests), [list(sequence) for sequence in sequences], chunk))
        if on_chunk is not None:
            on_chunk(
                [request.slot for request in requests],
                sequences,
                SimpleNamespace(chunk=max(map(len, sequences))),
            )
        for request, sequence in zip(requests, sequences):
            self.positions[request.slot] += len(sequence)
        return [0 for _ in requests]

    def advance_tree(self, slots, sequences, parents, accepted_nodes, *, chunk):
        self.advances.append(
            ([list(sequence) for sequence in sequences],
             np.asarray(parents).copy(), list(accepted_nodes), chunk)
        )
        counts = []
        for row, (slot, node) in enumerate(zip(slots, accepted_nodes)):
            depth = 0
            cursor = int(node)
            while cursor > 0:
                depth += 1
                cursor = int(parents[row, cursor])
            count = depth + 1
            self.positions[slot] += count
            counts.append(count)
        return counts

    def close(self):
        pass


def test_history_uses_compact_columns_only_for_tree_verification():
    writes = {}
    frame = SimpleNamespace(write=lambda name, data: writes.update({name: data.tolist()}))
    target = SimpleNamespace(
        program={"model_options": dict(sampler=True, sampler_history=3, verify_vocab_ids=[0, 7, 4])},
        batches=SimpleNamespace(select=lambda *args, **kwargs: frame),
    )
    decoder = SimpleNamespace(target=target)
    requests = [SimpleNamespace(output=[9, 4, 8, 7]), SimpleNamespace(output=[0])]
    for phase, expected in (("verify_tree", [2, -1, 1]), ("decode", [4, 8, 7])):
        SpeculativeDecoder._write_sampler_history(decoder, requests, chunk=1, phase=phase)
        assert writes["history"] == [expected, [0, -1, -1]]


class AcceptAllProposer:
    stream_prefill = True

    def __init__(self, proposal):
        self.proposal = proposal
        self.prefills = []
        self.repairs = []

    def admit(self, slot):
        pass

    def release(self, slot):
        pass

    def close(self):
        pass

    def prefill(self, requests, sequences, predictions, *, target, chunk):
        self.prefills.append([list(sequence) for sequence in sequences])

    def propose(self, requests, limits, *, target, sampling=None):
        self.sampling = sampling
        return [self.proposal[0][1:1 + limit] for limit in limits]

    def repair_tree(self, requests, accepted_nodes, outputs, positions, *, target, chunk, linear):
        assert linear
        self.repairs.append(
            (list(accepted_nodes), [list(output) for output in outputs],
             list(positions), chunk)
        )


def accept_all_proposal():
    tokens = [5, 7, 9, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    parents = [-1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    scores = [0.0, -0.01, -0.02, -0.03, 0.0, 0.0, 0.0, 0.0,
              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return tokens, parents, scores


def test_accept_all_uses_tree_scores_before_emitting_linear_tokens():
    target = AcceptAllTarget()
    proposer = AcceptAllProposer(accept_all_proposal())
    proposer.gpu_tree = True
    def propose(requests, limits, *, target, choose_width):
        width = choose_width([0, -0.01, -100, -100], limits[0], allow_skip=False)
        return [[7, 9, 11][:width-1]]
    proposer.propose = propose
    decoder = SpeculativeDecoder(
        target, proposer, window=4, adaptive=True, verify_windows=(2, 4),
        verify_costs={2: 5, 4: 6}, draft_cost=1, decode_cost=0, accept_all=True,
    )
    assert decoder.decode_many([SimpleNamespace(slot=0, output=[5], limit=32)]) == [[7]]
    assert target.advances[0][-1] == 2


def test_accept_all_uses_adaptive_proposal_without_verification():
    target = AcceptAllTarget()
    proposer = AcceptAllProposer(accept_all_proposal())
    decoder = SpeculativeDecoder(
        target,
        proposer,
        window=16,
        adaptive=True,
        verify_windows=(4,),
        verify_costs={4: 100.0},
        draft_cost=1.0,
        decode_cost=1.0,
        accept_all=True,
    )
    request = SimpleNamespace(slot=0, output=[5], limit=32)
    assert decoder.decode_many([request]) == [[7, 9, 11]]
    assert target.prefills == []
    sequences, parents, accepted_nodes, chunk = target.advances[0]
    assert sequences[0][:3] == [5, 7, 9]
    assert parents[0][:4].tolist() == [-1, 0, 1, 2]
    assert accepted_nodes == [2]
    assert chunk == 4
    assert proposer.prefills == []
    assert proposer.repairs[0][0] == [2]
    assert proposer.repairs[0][1] == [[7, 9, 11]]
    assert proposer.repairs[0][2] == [0]
    assert target.positions[0] == 3
    request.output.extend([7, 9, 11])
    assert target.positions[0] == len(request.output) - 1
    assert decoder.stats == dict(
        rounds=1, request_rounds=1, proposed=3, accepted=3, emitted=3
    )
    decoder.close()


def test_accept_all_short_request_budget_never_falls_back_to_target_decode():
    target = AcceptAllTarget()
    proposer = AcceptAllProposer(accept_all_proposal())
    decoder = SpeculativeDecoder(
        target,
        proposer,
        window=16,
        adaptive=True,
        verify_windows=(4,),
        verify_costs={4: 100.0},
        draft_cost=1.0,
        decode_cost=1.0,
        accept_all=True,
    )
    request = SimpleNamespace(slot=0, output=[5], limit=3)
    assert decoder.decode_many([request]) == [[7, 9]]
    sequences, _parents, accepted_nodes, chunk = target.advances[0]
    assert sequences[0][:2] == [5, 7]
    assert accepted_nodes == [1]
    assert chunk == 4
    assert target.positions[0] == 2
    assert proposer.repairs[0][1] == [[7, 9]]
    decoder.close()


def test_accept_all_adapts_width_without_rejecting_draft_tokens():
    target = AcceptAllTarget()
    tokens = list(range(5, 21))
    proposer = AcceptAllProposer((tokens, None, [0.0] * 16))
    decoder = SpeculativeDecoder(
        target, proposer, window=16, accept_all=True, adaptive=True,
        verify_windows=(2, 4, 8, 16), verify_costs={2: 2, 4: 3, 8: 4, 16: 6},
        decode_cost=0.01,
    )
    request = SimpleNamespace(slot=0, output=[5], limit=64)
    for length, width in ((15, 16), (4, 4), (6, 8), (1, 2)):
        proposer.proposal = (tokens[:length + 1],)
        output = decoder.decode_many([request])[0]
        assert output == tokens[1:length + 1]
        assert target.advances[-1][-1] == width
        request.output.extend(output)


@pytest.mark.parametrize("width", [16, 8, 4, 2])
def test_accept_all_emits_entire_linear_draft(width):
    target = AcceptAllTarget()
    draft = [6, 6, *range(7, 20)]
    decoder = SpeculativeDecoder(
        target, AcceptAllProposer(([5, *draft],)), window=width, accept_all=True,
        sampling_temperature=0.1, sampling_top_k=50, repetition_penalty=1.1,
    )
    request = SimpleNamespace(slot=0, output=[5], limit=64)
    for _ in range(2):
        output = decoder.decode_many([request])[0]
        assert output == draft[:width - 1]
        assert decoder.proposer.sampling == (0.1, 50, 1.1, 64, 0)
        assert target.advances[-1][0] == [[request.output[-1], *output[:-1]]]
        request.output.extend(output)
        assert target.positions[0] == len(request.output) - 1


def test_accept_all_rejects_capture_and_verified_repetition_penalty():
    with pytest.raises(ValueError, match="captured or replayed"):
        SpeculativeDecoder(
            AcceptAllTarget(), AcceptAllProposer(accept_all_proposal()),
            capture=True, accept_all=True,
        )
    with pytest.raises(ValueError, match="requires lossy accept-all"):
        SpeculativeDecoder(
            AcceptAllTarget(), AcceptAllProposer(accept_all_proposal()),
            repetition_penalty=1.1,
        )
    with pytest.raises(ValueError, match="requires linear proposals"):
        decoder = SpeculativeDecoder(Target(), FixtureHead([[4]]), accept_all=True)
        decoder.decode_many([SimpleNamespace(slot=0, output=[3], limit=12)])


def test_captured_round_materializes_incompatible_windows_and_preserves_same_window_journals(monkeypatch):
    from akas.execution import replay as replay_module
    from akas.execution.executor import Executor
    from akas.execution.replay import CapturedRound

    monkeypatch.setattr(replay_module, "write", lambda device, buffer, values: None)

    executor = Executor(capacity=4, context=32, batches=SimpleNamespace(records=[]), reset=lambda slot: None)
    slots = [executor.admit() for _ in range(3)]
    assert slots == [0, 1, 2]

    materialized = []

    class FakeJournal:
        def __init__(self, rows, window, dirty):
            self.frame = SimpleNamespace(rows=rows, chunk=window)
            self.dirty = dirty

        def materialize(self, target_slots):
            target_slots = [slot for slot in target_slots if self.dirty[slot]]
            if not target_slots:
                return
            materialized.append((self.frame.rows, self.frame.chunk, tuple(target_slots)))
            self.dirty[target_slots] = False

    dirty_w4 = np.zeros(executor.capacity, dtype=bool)
    dirty_w2 = np.zeros(executor.capacity, dtype=bool)
    executor.journals[(1, 4)] = FakeJournal(1, 4, dirty_w4)
    executor.journals[(2, 4)] = FakeJournal(2, 4, dirty_w4)
    executor.journals[(2, 2)] = FakeJournal(2, 2, dirty_w2)

    proposer = SimpleNamespace(
        positions=np.zeros(executor.capacity, dtype="int32"),
        cached={0: 10, 1: 20, 2: 30},
    )
    engine = SimpleNamespace(
        target=executor,
        proposer=proposer,
        stats=dict(rounds=0, request_rounds=0, proposed=0, accepted=0, emitted=0),
    )

    def make_round(rows, window, accepted_counts):
        round_obj = object.__new__(CapturedRound)
        round_obj.engine = engine
        round_obj.device = None
        round_obj.rows = rows
        round_obj.window = window
        round_obj.verifier = SimpleNamespace(verification=None)
        round_obj.journal = executor.journals[(rows, window)]
        round_obj.control = None
        result = np.zeros((rows, window + 2), dtype="int32")
        for r, count in enumerate(accepted_counts):
            result[r, 0] = count
            result[r, 1 : count + 1] = np.arange(100 + r * 10, 100 + r * 10 + count)
            result[r, -1] = 900 + r
        round_obj.result = SimpleNamespace(to_numpy=lambda: result.copy())
        round_obj.graph = SimpleNamespace(launch=lambda: None)
        return round_obj

    req0 = SimpleNamespace(slot=0, output=[1], limit=16)
    req1 = SimpleNamespace(slot=1, output=[2], limit=16)

    # Round 1 (rows=2, window=4): both requests accept >1 tokens and mark shared w4 dirty flags.
    make_round(2, 4, [3, 2]).run([req0, req1])
    assert materialized == []
    assert list(dirty_w4[:2]) == [True, True]

    # Round 2 (rows=1, window=4): same window at different row count does not materialize w4.
    make_round(1, 4, [2]).run([req0])
    assert materialized == []
    assert list(dirty_w4[:2]) == [True, True]

    # Round 3 (rows=2, window=2): transition 4 -> 2 for [req0] materializes only slot 0 using 1-row w4 journal.
    make_round(2, 2, [2]).run([req0])
    assert materialized == [(1, 4, (0,))]
    assert list(dirty_w4[:2]) == [False, True]
    assert list(dirty_w2[:2]) == [True, False]

    # Round 4 (rows=2, window=4): transition 2 -> 4 for reordered [req1, req0] materializes slot 0 from w2,
    # while preserving slot 1's deferred w4 state without host materialization.
    make_round(2, 4, [1, 3]).run([req1, req0])
    assert materialized == [(1, 4, (0,)), (2, 2, (0,))]
    assert list(dirty_w2[:2]) == [False, False]
    assert list(dirty_w4[:2]) == [True, False]
