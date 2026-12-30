"""DFlash2 draft metadata, graph contracts and HIP kernel selection."""

from types import SimpleNamespace
import os

import numpy as np
import pytest

from akas.checkpoints.gguf import GGUFError
from akas.models.dflash2.config import DFlash2Config
from akas.models.dflash2.weights import (
    DFlash2DraftCheckpoint,
    logical_shape,
    tensor_shapes,
)


@pytest.fixture
def paired(monkeypatch):
    import akas.models.dflash2.weights as weights

    target_config = SimpleNamespace(
        width=512,
        vocab=256,
        layers=("full_attention",) * 24,
        max_context=1024,
    )
    metadata = {
        "general.architecture": "dflash",
        "dflash.target_layers": [3, 7, 11, 19, 23],
        "dflash.embedding_length": 512,
        "dflash.feed_forward_length": 1024,
        "dflash.attention.head_count": 4,
        "dflash.attention.head_count_kv": 2,
        "dflash.block_count": 5,
        "dflash.context_length": 2048,
        "dflash.block_size": 16,
        "dflash.attention.layer_norm_rms_epsilon": 1e-5,
        "dflash.rope.freq_base": 10000.0,
        "dflash.conv_kernel_size": 2,
        "dflash.conv_group_size": 16,
        "dflash.selector_rank": 64,
        "dflash.selector_top_k": 16,
        "tokenizer.ggml.mask_token_id": 7,
    }
    config = DFlash2Config(
        512,
        1024,
        4,
        2,
        5,
        256,
        1e-5,
        10000.0,
        1024,
        16,
        2,
        16,
        64,
        16,
        7,
        (2, 6, 10, 18, 22),
    )
    tensors = {
        name: SimpleNamespace(
            shape=(1, 1, *shape),
            type=0 if len(shape) == 1 or name.endswith("_base") else 2,
        )
        for name, shape in tensor_shapes(config).items()
    }
    target_embedding = SimpleNamespace(shape=(1, 1, 256, 512), type=14)
    gguf = SimpleNamespace(metadata=metadata, tensors=tensors)
    target = SimpleNamespace(
        config=target_config,
        gguf=SimpleNamespace(tensors={"token_embd.weight": target_embedding}),
        tokenizer=None,
    )
    monkeypatch.setattr(weights, "GGUF", lambda _: gguf)
    return target, gguf


def test_dflash2_reader_uses_target_layer_order_and_trained_geometry(paired):
    target, gguf = paired
    checkpoint = DFlash2DraftCheckpoint("sidecar.gguf", target=target)
    assert checkpoint.config.target_layers == (2, 6, 10, 18, 22)
    assert checkpoint.config.feature_width == 2560
    assert checkpoint.config.block_size == 16
    assert checkpoint.config.draft_tokens == 15
    assert checkpoint.config.max_context == 1024
    assert logical_shape(gguf.tensors["fc.weight"].shape) == (512, 2560)
    assert checkpoint.shared == {
        "embedding": "token_embd.weight",
        "head": "token_embd.weight",
    }


def test_dflash2_reader_rejects_dspark_sidecar_without_selector(paired):
    target, gguf = paired
    del gguf.tensors["selector_hidden.weight"]
    with pytest.raises(GGUFError, match="selector"):
        DFlash2DraftCheckpoint("sidecar.gguf", target=target)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dflash.target_layers", [0]),
        ("dflash.target_layers", [3, 3]),
        ("dflash.embedding_length", 1024),
        ("dflash.conv_group_size", 24),
        ("dflash.selector_top_k", 0),
        ("tokenizer.ggml.mask_token_id", 256),
    ],
)
def test_dflash2_reader_rejects_incompatible_contract(paired, field, value):
    target, gguf = paired
    gguf.metadata[field] = value
    with pytest.raises(GGUFError):
        DFlash2DraftCheckpoint("sidecar.gguf", target=target)


def test_dflash2_proposal_graph_has_selector_and_block_conv(paired):
    from akas.models.dflash2 import DFlash2Draft

    target, _ = paired
    checkpoint = DFlash2DraftCheckpoint("sidecar.gguf", target=target)
    graph = DFlash2Draft.compose(
        checkpoint,
        rows=1,
        chunk=16,
        max_requests=1,
        max_context=1024,
        provider="webgpu",
        phase="proposal",
    ).graph
    kinds = [call.kind for call in graph.calls]
    assert kinds[-1] == "dflash_path_lattice"
    assert kinds.count("dflash_dynamic_conv") == 20
    assert "dflash_topk" in kinds
    assert graph.request["prediction"] == "draft_tokens"
    assert graph.request["features"] == {
        "anchor_input": "anchor",
        "tokens": "draft_tokens",
        "candidates": "candidates",
        "candidate_unary": "candidate_unary",
        "candidate_mass": "candidate_mass",
        "lattice": "lattice",
        "tree_packed": "tree_packed",
    }
    assert not any(kind == "advance" for kind in kinds)


def test_dflash2_context_extension_requires_explicit_full_attention(paired):
    from akas.models.dflash2 import DFlash2Draft

    target, gguf = paired
    target.config = SimpleNamespace(**{**vars(target.config), "max_context": 262144})
    gguf.metadata["dflash.context_length"] = 128000
    checkpoint = DFlash2DraftCheckpoint("sidecar.gguf", target=target)
    options = dict(rows=1, chunk=16, max_requests=1, max_context=131072,
                   provider="hip", phase="proposal")
    with pytest.raises(ValueError, match="capacity"):
        DFlash2Draft.compose(checkpoint, **options)
    options["allow_context_extension"] = True
    with pytest.raises(ValueError, match="full attention"):
        DFlash2Draft.compose(checkpoint, attention_window=1024, **options)
    graph = DFlash2Draft.compose(checkpoint, **options).graph
    assert checkpoint.config.max_context == 128000
    assert sum(call.kind == "cache_write" for call in graph.calls) == 5
    assert all(call.parameters.get("window", 0) == 0 for call in graph.calls)
    for call in graph.calls:
        if call.kind == "cache_write":
            assert call.parameters["capacity"] == 131072
    split = DFlash2Draft.compose(checkpoint, full_attention_splits=16, **options).graph
    attention = [call for call in split.calls if call.kind == "window_attention"]
    assert len(attention) == 5
    for call in attention:
        assert call.parameters["window"] == 0
        assert call.parameters["capacity"] == 131072
        assert call.parameters["splits"] == 16
    assert sum(call.kind == "window_merge" for call in split.calls) == 5
    options["max_context"] += 1
    with pytest.raises(ValueError, match="capacity"):
        DFlash2Draft.compose(checkpoint, **options)


def test_dflash2_windowed_proposal_uses_window_attention(paired):
    from akas.models.dflash2 import DFlash2Draft

    target, _ = paired
    checkpoint = DFlash2DraftCheckpoint("sidecar.gguf", target=target)
    graph = DFlash2Draft.compose(
        checkpoint,
        rows=1,
        chunk=16,
        max_requests=1,
        max_context=1024,
        provider="webgpu",
        phase="proposal",
        attention_window=128,
    ).graph
    kinds = [call.kind for call in graph.calls]
    assert "window_attention" in kinds
    assert "window_merge" in kinds
    assert "attention" not in kinds
    parameters = next(
        call.parameters for call in graph.calls if call.kind == "window_attention"
    )
    assert parameters["window"] == 128


def test_dflash2_context_graph_advances_and_exposes_target_input(paired):
    from akas.models.dflash2 import DFlash2Draft

    target, _ = paired
    checkpoint = DFlash2DraftCheckpoint("sidecar.gguf", target=target)
    graph = DFlash2Draft.compose(
        checkpoint,
        rows=1,
        chunk=32,
        max_requests=1,
        max_context=1024,
        provider="webgpu",
        phase="context",
    ).graph
    assert graph.request["features"] == {"hidden_input": "target_hidden"}
    assert [call.kind for call in graph.calls].count("advance") == 1


def test_dflash2_hip_plan_uses_multirow_q4_and_hip_only_primitives(paired):
    from akas.compilation.compile import plan
    from akas.models.dflash2 import DFlash2Draft

    target, _ = paired
    checkpoint = DFlash2DraftCheckpoint("sidecar.gguf", target=target)
    graph = DFlash2Draft.compose(
        checkpoint,
        rows=1,
        chunk=16,
        max_requests=1,
        max_context=1024,
        provider="hip",
        phase="proposal",
    ).graph
    bundle = plan(graph, provider="hip", target="gfx1031")
    selected = {
        kernel.kind: kernel.schedule.get("implementation")
        for kernel in bundle.kernels
        if kernel.kind.startswith("dflash_")
    }
    assert selected == {
        "dflash_dynamic_conv": "dflash.hip.dynamic_conv",
        "dflash_topk": "dflash.hip.topk",
        "dflash_path_lattice": "dflash.hip.path_lattice",
        "dflash_lattice": "dflash.hip.lattice",
        "dflash_tree_lattice": "dflash.hip.tree_lattice",
    }
    linear = next(
        kernel
        for kernel in bundle.kernels
        if kernel.kind == "linear" and kernel.parameters["r"] == 16
    )
    assert linear.schedule["implementation"] in {
        "linear.hip.q4_i8_interleaved",
        "linear.hip.q4_i8_bias_corrected",
    }


def test_lfm3_verify_graph_uses_multirow_q4_on_hip(tmp_path):
    from akas.compilation.compile import plan
    from akas.models.lfm3 import LFM3, LFM3Checkpoint
    from support.lfm3 import gguf_fixture

    checkpoint = LFM3Checkpoint(
        gguf_fixture(tmp_path / "model.gguf", width=256, head_dim=64, max_context=128),
        tokenizer=False,
    )
    composition = LFM3.compose(
        checkpoint,
        rows=1,
        chunk=16,
        max_requests=1,
        max_context=128,
        provider="webgpu",
        phase="verify",
        auxiliary_layers=(0,),
        prefill_chunk=32,
        exact_multirow=True,
    )
    assert composition.graph.request["features"]["layer.0"] == "blk.0.output"
    assert [call.kind for call in composition.commit.calls].count(
        "conv_commit_prefix"
    ) == 2
    bundle = plan(composition.graph, provider="hip", target="gfx1031")
    linear = next(
        kernel
        for kernel in bundle.kernels
        if kernel.kind == "linear" and kernel.parameters["r"] == 16
    )
    assert linear.schedule["implementation"] == "linear.hip.shfl_gemv_rows"


def test_lfm3_tree_verify_graph_has_ancestor_ops_and_path_commit(tmp_path):
    from akas.compilation.compile import plan
    from akas.execution.batch import Batch
    from akas.models.lfm3 import LFM3, LFM3Checkpoint
    from support.lfm3 import gguf_fixture

    checkpoint = LFM3Checkpoint(
        gguf_fixture(tmp_path / "model.gguf", width=256, head_dim=64, max_context=128),
        tokenizer=False,
    )
    composition = LFM3.compose(
        checkpoint,
        rows=1,
        chunk=16,
        max_requests=1,
        max_context=128,
        provider="webgpu",
        phase="verify_tree",
        tree_verify=True,
        auxiliary_layers=(0,),
        prefill_chunk=32,
        exact_multirow=True,
    )
    assert composition.graph.request["inputs"]["tree_parent"] == "tree_parent"
    assert composition.graph.request["inputs"]["tree_accepted"] == "tree_accepted"
    assert "tree_accepted" in composition.graph.buffers
    Batch(
        None,
        rows=1,
        chunk=16,
        inputs={
            "tokens": "tokens",
            "lengths": "active",
            "tree_parent": "tree_parent",
            "tree_accepted": "tree_accepted",
        },
        prediction="sampled",
    )
    kinds = [call.kind for call in composition.graph.calls]
    assert "dflash_tree_attention" in kinds
    assert "dflash_conv_verify_tree" in kinds
    assert "dflash_tree_positions" in kinds
    commit_kinds = [call.kind for call in composition.commit.calls]
    assert "dflash_cache_commit_tree" in commit_kinds
    assert "dflash_conv_commit_tree" in commit_kinds
    assert commit_kinds[-1] == "advance"
    bundle = plan(composition.graph, provider="hip", target="gfx1031")
    assert any(
        kernel.kind == "dflash_tree_attention"
        and kernel.schedule["implementation"] == "dflash.hip.tree_attention"
        for kernel in bundle.kernels
    )
    commit_bundle = plan(composition.commit, provider="hip", target="gfx1031")
    assert any(
        kernel.kind == "dflash_cache_commit_tree" for kernel in commit_bundle.kernels
    )


def test_dflash2_proposer_emits_selected_chain_without_advancing_positions(paired):
    import numpy as np

    from akas.models.dflash2 import DFlash2Proposer

    target, _ = paired
    target.device = object()
    target.capacity, target.context = 1, 1024
    target.positions = np.zeros(1, dtype="int32")
    target.layers = target.config.layers
    features = {f"layer.{i}": f"layer.{i}" for i in (2, 6, 10, 18, 22)}
    target.batches = SimpleNamespace(
        records=[
            dict(phase=phase, rows=1, chunk=chunk, features=features)
            for phase, chunk in (("decode", 1), ("prefill", 16), ("verify", 16))
        ]
    )
    config = SimpleNamespace(
        target_layers=(2, 6, 10, 18, 22),
        width=512,
        feature_width=2560,
        block_size=16,
        draft_tokens=15,
        mask_token=7,
    )
    proposal_tokens = np.arange(16, dtype=np.int32).reshape(1, 16)
    proposal = SimpleNamespace(
        rows=1,
        chunk=16,
        features={"anchor_input": "anchor", "tokens": "tokens"},
        prepare=lambda *args: None,
        write=lambda *args: None,
        forward=SimpleNamespace(run=lambda: None),
        feature=lambda name: SimpleNamespace(to_numpy=lambda: proposal_tokens.copy()),
    )
    draft = SimpleNamespace(
        device=target.device,
        capacity=1,
        context=1024,
        config=config,
        checkpoint=SimpleNamespace(target=target),
        positions=np.zeros(1, dtype="int32"),
        batches=SimpleNamespace(
            records=[
                dict(phase="context", rows=1, chunk=1),
                dict(phase="context", rows=1, chunk=16),
            ],
            select=lambda *args, **kwargs: proposal,
        ),
        _validate_batch=lambda *args: None,
        close=lambda: None,
    )
    proposer = DFlash2Proposer(target, draft)
    assert proposer.stream_prefill
    request = SimpleNamespace(slot=0, output=[3])
    assert proposer.propose([request], [15], target=target) == [list(range(1, 16))]
    assert proposer.propose([request], [0], target=target) == [[]]
    np.testing.assert_array_equal(draft.positions, [0])
    proposer.close()
    proposer.close()


def test_speculative_decoder_accepts_best_root_to_leaf_tree_path():
    from akas.generation.speculative.decoding import SpeculativeDecoder

    class Target:
        capacity, context = 4, 32

        def __init__(self):
            self.config = SimpleNamespace(vocab=100)
            self.positions = np.zeros(4, dtype=np.int32)
            self.batches = SimpleNamespace(
                records=[dict(phase="verify_tree", rows=1, chunk=16)]
            )
            self.committed = None

        def verify_tree(self, slots, sequences, parents, *, chunk):
            assert sequences[0][0] == 5
            assert parents[0][0] == -1
            predicted = np.zeros((1, chunk), dtype=np.int32)
            predicted[0, 0] = 7
            predicted[0, 1] = 9
            predicted[0, 2] = 4
            return predicted.tolist()

        def commit_tree(self, slots, accepted):
            self.committed = list(accepted)
            counts = [3]
            self.positions[list(slots)] += counts
            return counts

        def discard(self, slots):
            raise AssertionError("tree verification should not discard")

    class Proposer:
        def __init__(self):
            self.repaired = None

        def propose_tree(self, requests, limits, *, target):
            tokens = [5] + [1] * 15
            tokens[1], tokens[2] = 7, 9
            parents = [-1] + [0] * 15
            parents[2] = 1
            scores = [0.0] * 16
            scores[1], scores[2] = 1.0, 2.0
            return [(tokens, parents, scores)]

        def repair_tree(self, requests, accepted, outputs, positions, *, target, chunk):
            self.repaired = (list(accepted), list(outputs), list(positions), chunk)

    target = Target()
    proposer = Proposer()
    decoder = SpeculativeDecoder(target, proposer, window=16)
    request = SimpleNamespace(slot=0, output=[5], limit=32)
    assert decoder.decode_many([request]) == [[7, 9, 4]]
    assert target.committed == [2]
    assert target.positions[0] == 3
    assert proposer.repaired == ([2], [[7, 9, 4]], [0], 16)
    assert decoder.stats == dict(
        rounds=1, request_rounds=1, proposed=15, accepted=2, emitted=3
    )


def test_speculative_decoder_skips_draft_after_sustained_low_acceptance():
    from akas.generation.speculative.decoding import SpeculativeDecoder

    class Target:
        capacity, context = 1, 4096

        def __init__(self):
            self.config = SimpleNamespace(vocab=100)
            self.positions = np.zeros(1, dtype="int32")
            self.batches = SimpleNamespace(
                records=[dict(phase="verify_tree", rows=1, chunk=16)]
            )

        def admit(self):
            return 0

        def release(self, slot):
            pass

        def decode(self, slots, tokens):
            return [7]

        def close(self):
            pass

    class Proposer:
        def __init__(self):
            self.propose_calls = 0
            self.repair_calls = 0

        def admit(self, slot):
            pass

        def release(self, slot):
            pass

        def close(self):
            pass

        def propose_tree(self, requests, limits, *, target):
            self.propose_calls += 1
            raise AssertionError("low-acceptance skip must not draft")

        def repair_tree(self, *args, **kwargs):
            pass

        def repair_decode(self, *args, **kwargs):
            self.repair_calls += 1

    target = Target()
    proposer = Proposer()
    decoder = SpeculativeDecoder(
        target,
        proposer,
        window=16,
        adaptive=True,
        verify_windows=(4, 8),
        verify_costs={4: 10.0, 8: 20.0},
        draft_cost=5.0,
        decode_cost=5.0,
    )
    request = SimpleNamespace(slot=decoder.admit(), output=[5], limit=100)
    decoder._adaptive_emitted[0] = 1.0
    decoder._adaptive_window_choice[0] = 4
    assert decoder.decode_many([request]) == [[7]]
    assert proposer.propose_calls == 0
    assert proposer.repair_calls == 0
    assert decoder._adaptive_disabled[0]
    assert decoder.stats == dict(
        rounds=1, request_rounds=1, proposed=0, accepted=0, emitted=1
    )
    decoder.close()


def test_sampled_path_stops_at_leaf_and_keeps_off_tree_draw():
    from akas.models.dflash2 import DFlash2Proposer

    length = DFlash2Proposer._path_length
    nodes, parents = [5, 7, 9, 11], [-1, 0, 0, 1]
    assert length(nodes, parents, [5, 9, 11, 7], 4, 3) == 1
    assert length(nodes, parents, [5, 7, 11, 9], 4, 3) == 2
    assert length(nodes, parents, [5, 7, 99, 9], 4, 3) == 2
    assert length(nodes, parents, [5, 99, 11, 9], 4, 3) == 1
    assert length(nodes, parents, [5, 7, 11, 9], 4, 1) == 1


def test_dflash2_proposer_builds_best_first_tree_from_lattice(paired):
    import numpy as np

    from akas.models.dflash2 import DFlash2Proposer

    target, _ = paired
    target.device = object()
    target.capacity, target.context = 1, 1024
    target.positions = np.zeros(1, dtype="int32")
    target.layers = target.config.layers
    features = {f"layer.{i}": f"layer.{i}" for i in (2, 6, 10, 18, 22)}
    target.batches = SimpleNamespace(
        records=[
            dict(phase=phase, rows=1, chunk=chunk, features=features)
            for phase, chunk in (("decode", 1), ("prefill", 16), ("verify", 16))
        ]
    )
    config = SimpleNamespace(
        target_layers=(2, 6, 10, 18, 22),
        width=512,
        feature_width=2560,
        block_size=16,
        draft_tokens=15,
        mask_token=7,
        selector_top_k=16,
    )
    candidates = np.arange(16 * 16, dtype=np.int32).reshape(1, 16, 16) + 100
    lattice = np.full((1, 15, 16, 16), -50.0, dtype=np.float32)
    lattice[0, 0, 0, 1] = 0.0
    lattice[0, 1, 1, 2] = 0.0
    lattice[0, 2, 2, 3] = -1.0

    def feature(name):
        values = {
            "candidates": candidates,
            "lattice": lattice,
        }[name]
        return SimpleNamespace(to_numpy=lambda: values.copy())

    proposal = SimpleNamespace(
        rows=1,
        chunk=16,
        features={"anchor_input": "anchor", "tokens": "tokens"},
        prepare=lambda *args: None,
        write=lambda *args: None,
        forward=SimpleNamespace(run=lambda: None),
        feature=feature,
    )
    draft = SimpleNamespace(
        device=target.device,
        capacity=1,
        context=1024,
        config=config,
        checkpoint=SimpleNamespace(target=target),
        positions=np.zeros(1, dtype="int32"),
        batches=SimpleNamespace(
            records=[
                dict(phase="context", rows=1, chunk=1),
                dict(phase="context", rows=1, chunk=16),
            ],
            select=lambda *args, **kwargs: proposal,
        ),
        _validate_batch=lambda *args: None,
        close=lambda: None,
    )
    proposer = DFlash2Proposer(target, draft)
    request = SimpleNamespace(slot=0, output=[3])
    tokens, parents, scores = proposer.propose_tree([request], [15], target=target)[0]
    assert tokens[1] == int(candidates[0, 1, 1])
    assert tokens[2] == int(candidates[0, 2, 2])
    assert tokens[3] == int(candidates[0, 3, 3])
    assert parents[:4] == [-1, 0, 1, 2]
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(0.0)
    assert scores[3] == pytest.approx(-1.0)
    proposer.close()


def test_dflash2_tree_repair_gathers_accepted_feature_paths(paired):
    import numpy as np

    from akas.models.dflash2 import DFlash2Proposer

    target, _ = paired
    target.device = object()
    target.capacity, target.context = 1, 1024
    target.positions = np.zeros(1, dtype="int32")
    target.layers = target.config.layers
    features = {f"layer.{i}": f"layer.{i}" for i in (2, 6, 10, 18, 22)}
    target.batches = SimpleNamespace(
        records=[
            dict(phase=phase, rows=1, chunk=chunk, features=features)
            for phase, chunk in (("decode", 1), ("prefill", 16), ("verify", 16))
        ]
    )
    config = SimpleNamespace(
        target_layers=(2, 6, 10, 18, 22),
        width=512,
        feature_width=2560,
        block_size=16,
        draft_tokens=15,
        mask_token=7,
        selector_top_k=16,
    )
    teacher_values = {
        name: np.arange(16 * 512, dtype=np.float32).reshape(1, 16, 512) + index * 10000
        for index, name in enumerate(features)
    }
    teacher = SimpleNamespace(
        rows=1,
        feature=lambda name: SimpleNamespace(
            to_numpy=lambda: teacher_values[name].copy()
        ),
    )
    target.batches.select = lambda *args, **kwargs: teacher
    written = {}
    context = SimpleNamespace(
        rows=1,
        feature=lambda name: "hidden_input",
        features={"hidden_input": "hidden_input"},
        write=lambda name, values: written.update({name: values.copy()}),
    )
    runs = []
    draft = SimpleNamespace(
        device=target.device,
        capacity=1,
        context=1024,
        config=config,
        checkpoint=SimpleNamespace(target=target),
        positions=np.zeros(1, dtype="int32"),
        batches=SimpleNamespace(
            records=[
                dict(phase="context", rows=1, chunk=1),
                dict(phase="context", rows=1, chunk=16),
            ],
            select=lambda *args, **kwargs: context,
        ),
        run_batch=lambda slots, sequences, **kwargs: runs.append(
            (list(slots), [list(row) for row in sequences], kwargs)
        ),
        _validate_batch=lambda *args: None,
        close=lambda: None,
    )
    proposer = DFlash2Proposer(target, draft)
    proposer._tree_parents[0] = np.array([-1, 0, 1, 2] + [0] * 12, dtype=np.int32)
    request = SimpleNamespace(slot=0, output=[5])
    proposer.repair_tree(
        [request],
        [2],
        [[7, 9, 4]],
        [0],
        target=target,
        chunk=16,
    )
    compact = written["hidden_input"].reshape(16, 2560)
    for layer, name in enumerate(proposer.layers):
        source = teacher_values[name][0, :3]
        np.testing.assert_array_equal(
            compact[:3, layer * 512 : (layer + 1) * 512], source
        )
    assert runs[0][1] == [[7, 9, 4]]
    assert runs[0][2]["phase"] == "context"


HIP = pytest.mark.skipif(
    os.environ.get("TENSOR_HIP") != "1" or not os.environ.get("TENSOR_HIPCC"),
    reason="set TENSOR_HIP=1 and TENSOR_HIPCC for native AMD HIP validation",
)


@HIP
def test_hip_multirow_q4_matches_independent_reference(tmp_path):
    import tensor as tx
    from tensor.artifacts.format import read_artifact

    from akas.compilation.selection import source
    from akas.ops.linear.validation import validation

    parameters = dict(
        r=16, k=2048, o=130, type=2, ggml=True, exact_rows=True, optimized=True
    )
    entry = tmp_path / "linear_rows.py"
    artifact = tmp_path / "linear_rows.tbin"
    entry.write_text(
        source(
            "linear",
            parameters,
            contract="reference",
            provider="hip",
            target="gfx1031",
        ).render()
    )
    tx.build(entry, artifact, provider="hip", target="gfx1031")
    manifest, _ = read_artifact(artifact)
    case = validation("linear", parameters, manifest["arguments"])
    single = tmp_path / "single.py"
    single.write_text(
        source(
            "linear",
            dict(parameters, r=1, exact_rows=False),
            contract="reference",
            provider="hip",
            target="gfx1031",
        ).render()
    )
    tx.build(single, single.with_suffix(".tbin"), provider="hip", target="gfx1031")
    with tx.Device(provider="hip") as device:
        buffers = {
            name: device.from_numpy(value) for name, value in case.arguments.items()
        }
        kernel = device.load(artifact)
        try:
            kernel.launch(*[buffers[row["name"]] for row in manifest["arguments"]])
            device.synchronize()
            actual = buffers["out"].to_numpy().copy()
            decode = device.load(single.with_suffix(".tbin"))
            reference = []
            try:
                for row in case.arguments["x"].reshape(16, -1):
                    x = device.from_numpy(row)
                    out = device.from_numpy(np.zeros(parameters["o"], dtype=np.float32))
                    try:
                        decode.launch(x, buffers["w"], out)
                        reference.append(out.to_numpy().copy())
                    finally:
                        x.release()
                        out.release()
            finally:
                decode.release()
            np.testing.assert_array_equal(
                actual.ravel().view(np.uint32),
                np.concatenate(reference).view(np.uint32),
            )
        finally:
            for buffer in buffers.values():
                buffer.release()
            kernel.release()
    np.testing.assert_allclose(
        actual, case.expected["out"], rtol=case.rtol, atol=case.atol
    )


@pytest.mark.parametrize("depth", [2048, 7680])
@pytest.mark.parametrize("layout", ["raw", "planar", 8, 16])
def test_hip_q4_i8_rows_lower_to_packed_integer_dots(depth, layout):
    pytest.importorskip("tensor.compiler.hip.lowering")
    from tensor.compiler.hip.lowering import hip_source, lower_hip_kernel
    from akas.compilation.selection import source

    p = dict(
        r=16,
        k=depth,
        o=130,
        type=2,
        ggml=True,
        signed_q8_input=True,
        output_dtype="float16",
    )
    p["weight_layout"] = layout
    if layout == "planar":
        p["q8_stripe"] = 8
    if isinstance(layout, int):
        p.update(o=128, weight_layout="planar", q4_interleave=layout, q8_stripe=1)
    namespace = {}
    exec(
        source(
            "linear", p, contract="reference", provider="hip", target="gfx1031"
        ).render(),
        namespace,
    )
    body = hip_source(lower_hip_kernel(namespace["tensor_export"]()["kernel"]))[
        1
    ].split('extern "C"')[-1]
    assert "__builtin_amdgcn_sdot4" in body and "half_t" in body
    if isinstance(layout, int):
        assert "__syncthreads" in body
    else:
        assert "__builtin_amdgcn_mov_dpp" in body
    assert "float " not in body and "float32" not in body


@pytest.mark.parametrize(
    "changes",
    [dict(q8_stripe=2), dict(o=130), dict(exact_rows=True), dict(weight_layout="raw")],
)
def test_invalid_hip_q4_i8_layout_has_no_floating_input_fallback(changes):
    from akas.kernels.registry import candidates

    p = dict(
        r=16,
        k=2048,
        o=128,
        type=2,
        ggml=True,
        signed_q8_input=True,
        output_dtype="float16",
        weight_layout="planar",
        q4_interleave=8,
        q8_stripe=1,
    )
    assert not candidates(
        "linear", p | changes, contract="reference", provider="hip", target="gfx1031"
    )


def test_hip_multirow_q4_hoists_weight_decode_out_of_the_row_loops():
    pytest.importorskip("tensor.compiler.hip.lowering")
    from tensor.compiler.hip.lowering import hip_source, lower_hip_kernel

    from akas.compilation.selection import source

    def body(parameters):
        namespace = {}
        code = source(
            "linear",
            parameters,
            contract="reference",
            provider="hip",
            target="gfx1031",
        ).render()
        exec(code, namespace)
        kernel = namespace["tensor_export"]()["kernel"]
        text = hip_source(lower_hip_kernel(kernel))[1]
        return text[text.index('extern "C"') :]

    one = body(dict(r=1, k=2048, o=64, type=2, ggml=True))
    many = body(dict(r=16, k=2048, o=64, type=2, ggml=True, exact_rows=True))
    assert many.count("w0 = w[") == one.count("w0 = w[")
    assert many.index("w0 = w[") < many.index("for (int row_group")
    assert "for (int row_1 = 0; row_1 < 4; ++row_1)" in many


@HIP
@pytest.mark.parametrize(
    "kind,parameters",
    [
        (
            "dflash_dynamic_conv",
            dict(rows=2, chunk=16, width=64, kernel=2, group=16, side=1),
        ),
        ("dflash_topk", dict(rows=16, vocab=1024, k=16)),
        ("dflash_topk", dict(rows=16, vocab=128000, k=16)),
        ("dflash_topk", dict(rows=2, vocab=8193, k=16)),
        ("dflash_path", dict(rows=1, chunk=16, k=16, rank=64)),
        ("dflash_lattice", dict(rows=1, chunk=16, k=16, rank=64)),
        (
            "dflash_ze_lattice",
            dict(rows=2, chunk=8, k=8, beta=0.25, seed=0),
        ),
        (
            "dflash_certificate",
            dict(rows=2, chunk=8, vocab=257, mode="mze", seed=0, top_k=64, top_p=0.95),
        ),
        (
            "dflash_certificate",
            dict(rows=2, chunk=8, vocab=257, mode="ze", seed=0, top_k=64, top_p=0.95),
        ),
        (
            "dflash_conv_verify_tree",
            dict(r=1, c=64, length=7, chunk=16),
        ),
        (
            "dflash_conv_commit_tree",
            dict(r=1, c=64, length=7, chunk=16),
        ),
        (
            "dflash_tree_attention",
            dict(
                rows=1,
                chunk=16,
                h=4,
                kh=2,
                d=128,
                capacity=128,
                window=0,
                tile_k=32,
            ),
        ),
        (
            "dflash_tree_attention",
            dict(
                rows=1,
                chunk=16,
                h=4,
                kh=2,
                d=128,
                capacity=128,
                window=32,
                tile_k=64,
            ),
        ),
        (
            "dflash_cache_commit_tree",
            dict(rows=1, chunk=16, kh=2, capacity=64, d=64),
        ),
        (
            "dflash_tree_positions",
            dict(rows=1, chunk=16),
        ),
        (
            "dflash_sampler",
            dict(
                rows=1, chunk=16, vocab=1024, window=64,
                temperature=0.1, penalty=1.1, tree=True,
            ),
        ),
        (
            "dflash_gumbel",
            dict(rows=16, k=50, seed=0, temperature=0.1),
        ),
        (
            "dflash_gumbel_stateful",
            dict(rows=1, k=50, seed=0, temperature=0.1, window=64),
        ),
    ],
)
def test_hip_dflash_primitives_match_independent_reference(tmp_path, kind, parameters):
    import tensor as tx
    from tensor.artifacts.format import read_artifact

    from akas.compilation.selection import source
    from akas.ops.dflash.validation import VALIDATIONS

    entry = tmp_path / f"{kind}.py"
    artifact = tmp_path / f"{kind}.tbin"
    entry.write_text(
        source(
            kind,
            parameters,
            contract="reference",
            provider="hip",
            target="gfx1031",
        ).render()
    )
    tx.build(entry, artifact, provider="hip", target="gfx1031")
    manifest, _ = read_artifact(artifact)
    case = VALIDATIONS[kind](kind, parameters, manifest["arguments"])
    with tx.Device(provider="hip") as device:
        buffers = {
            name: device.from_numpy(value) for name, value in case.arguments.items()
        }
        kernel = device.load(artifact)
        try:
            kernel.launch(*[buffers[row["name"]] for row in manifest["arguments"]])
            device.synchronize()
            actual = {name: buffers[name].to_numpy().copy() for name in case.expected}
        finally:
            for buffer in buffers.values():
                buffer.release()
            kernel.release()
    for name, expected in case.expected.items():
        if np.issubdtype(expected.dtype, np.integer):
            np.testing.assert_array_equal(
                actual[name].reshape(expected.shape), expected
            )
            continue
        np.testing.assert_allclose(
            actual[name].reshape(expected.shape),
            expected,
            rtol=case.rtol,
            atol=case.atol,
            err_msg=f"{kind}:{name}",
        )


def test_dflash2_hip_primitives_lower_without_a_hip_toolchain():
    pytest.importorskip("tensor.compiler.hip.lowering")
    from tensor.compiler.hip.lowering import hip_source, lower_hip_kernel

    from akas.compilation.selection import source

    cases = (
        (
            "dflash_dynamic_conv",
            dict(rows=1, chunk=16, width=2048, kernel=2, group=16, side=1),
        ),
        ("dflash_topk", dict(rows=16, vocab=128000, k=16)),
        ("dflash_path", dict(rows=1, chunk=16, k=16, rank=256)),
        ("dflash_lattice", dict(rows=1, chunk=16, k=16, rank=256)),
        (
            "dflash_ze_lattice",
            dict(rows=1, chunk=16, k=16, beta=0.25, seed=0),
        ),
        (
            "dflash_certificate",
            dict(
                rows=1,
                chunk=16,
                vocab=128000,
                mode="ze",
                seed=0,
                top_k=64,
                top_p=0.95,
            ),
        ),
        (
            "dflash_certificate",
            dict(
                rows=1,
                chunk=16,
                vocab=128000,
                mode="mze",
                seed=0,
                top_k=64,
                top_p=0.95,
            ),
        ),
        (
            "dflash_conv_verify_tree",
            dict(r=1, c=64, length=7, chunk=16),
        ),
        (
            "dflash_conv_commit_tree",
            dict(r=1, c=64, length=7, chunk=16),
        ),
        (
            "dflash_tree_attention",
            dict(rows=1, chunk=16, h=4, kh=2, d=128, capacity=128, window=0),
        ),
        (
            "dflash_tree_positions",
            dict(rows=1, chunk=16),
        ),
        (
            "dflash_cache_commit_tree",
            dict(rows=1, chunk=16, kh=2, capacity=128, d=128),
        ),
    )
    for kind, parameters in cases:
        namespace = {}
        code = source(
            kind,
            parameters,
            contract="reference",
            provider="hip",
            target="gfx1031",
        ).render()
        exec(code, namespace)
        kernel = namespace["tensor_export"]()["kernel"]
        text = hip_source(lower_hip_kernel(kernel))[1]
        assert 'extern "C" __global__' in text
