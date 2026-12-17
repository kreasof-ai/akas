# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Draft metadata, exact target feature order and borrowed weight lifetimes."""

from types import SimpleNamespace
import pytest
from akas.checkpoints.gguf import GGUFError
from akas.graph import Graph
from akas.models.dspark.config import DSparkDraftConfig
from akas.models.dspark.weights import DSparkDraftCheckpoint, tensor_shapes


@pytest.fixture
def paired(monkeypatch):
    import akas.models.dspark.weights as weights

    target_config = SimpleNamespace(
        width=64, vocab=16, layers=("conv", "attention"), max_context=1024
    )
    metadata = {
        "general.architecture": "dflash",
        "dflash.sample_from_anchor": True,
        "dflash.target_layers": [1],
        "dflash.embedding_length": 64,
        "dflash.feed_forward_length": 32,
        "dflash.attention.head_count": 1,
        "dflash.attention.head_count_kv": 1,
        "dflash.block_count": 1,
        "dflash.context_length": 2048,
        "dflash.block_size": 3,
        "dflash.attention.layer_norm_rms_epsilon": 1e-5,
        "dflash.rope.freq_base": 10000.0,
        "tokenizer.ggml.mask_token_id": 7,
        "tokenizer.ggml.tokens": list(map(str, range(16))),
    }
    gguf = SimpleNamespace(
        metadata=metadata, tensors={"markov_w1.weight": SimpleNamespace(shape=(16, 4))}
    )
    config = DSparkDraftConfig.from_gguf(gguf, target_config)
    gguf.tensors = {
        n: SimpleNamespace(shape=s, type=0 if len(s) == 1 else 1)
        for n, s in tensor_shapes(config).items()
    }
    target = SimpleNamespace(
        config=target_config,
        gguf=SimpleNamespace(
            tensors={"token_embd.weight": SimpleNamespace(shape=(16, 64), type=1)}
        ),
        tokenizer=None,
    )
    monkeypatch.setattr(weights, "GGUF", lambda _: gguf)
    return target, gguf


def test_dspark_reader_preserves_metadata_feature_order_and_target_limits(paired):
    target, gguf = paired
    gguf.metadata["dflash.target_layers"] = [2, 1]
    config = DSparkDraftConfig.from_gguf(gguf, target.config)
    assert config.target_layers == (1, 0)
    assert config.feature_width == 128 and config.max_context == 1024
    assert config.mask_token == 7 and config.markov_rank == 4


@pytest.mark.parametrize(
    "field,value",
    [
        ("dflash.target_layers", [0]),
        ("dflash.target_layers", [3]),
        ("dflash.target_layers", [1, 1]),
        ("dflash.sample_from_anchor", False),
        ("dflash.embedding_length", 128),
        ("dflash.attention.head_count", 0),
        ("tokenizer.ggml.mask_token_id", 16),
        ("dflash.rope.freq_base", float("nan")),
    ],
)
def test_dspark_reader_rejects_incompatible_sidecar_contract(paired, field, value):
    target, gguf = paired
    gguf.metadata[field] = value
    with pytest.raises(GGUFError):
        DSparkDraftCheckpoint("sidecar.gguf", target=target)


def test_dspark_reader_keeps_shared_tied_head_as_one_borrowed_buffer(paired):
    target, _ = paired
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=target)
    weights = checkpoint.graph_weights(Graph(contract="reference"), provider="cuda")
    assert weights["embedding"] is weights["head"]
    assert len([n for n in weights.buffers if n.startswith("target.")]) == 1
    assert weights["fc.weight"].dtype == "float16"
    assert weights["fc.weight"].shape == (64 * 64,)
    assert weights.parameters("head") == dict(ggml=True, type=1)
    with pytest.raises(ValueError, match="loaded target executor"):
        checkpoint.upload(object())


# DSPARK-EXPERIMENTAL
@pytest.mark.parametrize("provider", ["cuda", "webgpu"])
@pytest.mark.parametrize("phase", ["context", "proposal"])
def test_dspark_composition_preserves_rotary_matrix_and_phase_contracts(
    paired, provider, phase
):
    from akas.models.dspark import DSparkDraft

    target, _ = paired
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=target)
    graph = DSparkDraft.compose(
        checkpoint,
        rows=2,
        chunk=3,
        max_requests=4,
        max_context=32,
        phase=phase,
        provider=provider,
    ).graph
    for call in graph.calls:
        if call.kind in ("rope", "rope_interleaved"):
            source, destination, _ = map(graph.buffers.__getitem__, call.arguments)
            assert source.shape == (6 * call.parameters["h"] * 64,)
            assert destination.shape == (6, call.parameters["h"] * 64)
    if phase == "context":
        assert graph.request["features"].keys() == {"hidden_input"}
        assert [call.kind for call in graph.calls].count("advance") == 1
    else:
        assert graph.request["features"].keys() == {
            "tokens",
            "confidence",
            "logits",
            "anchor_input",
            *(f"draft_logits.{index}" for index in range(3)),
            *(f"draft_probability.{index}" for index in range(3)),
            "draft_probabilities_all",
            *(f"uniform.{index}" for index in range(3)),
            *(f"temperature.{index}" for index in range(3)),
        }
        assert all(call.kind != "advance" for call in graph.calls)
        assert graph.buffers[graph.request["features"]["confidence"]].shape == (6,)


def test_dspark_reader_rejects_missing_or_quantized_draft_norm(paired):
    target, gguf = paired
    gguf.tensors["output_norm.weight"].type = 1
    with pytest.raises(GGUFError, match="native floating"):
        DSparkDraftCheckpoint("sidecar.gguf", target=target)
    del gguf.tensors["output_norm.weight"]
    with pytest.raises(GGUFError, match="missing"):
        DSparkDraftCheckpoint("sidecar.gguf", target=target)


# DSPARK-EXPERIMENTAL
@pytest.mark.parametrize("provider", ["cuda", "webgpu"])
def test_dspark_q8_matrix_uses_the_shared_codec_and_retains_float_norms(
    paired, provider
):
    target, gguf = paired
    name = "blk.0.ffn_gate.weight"
    gguf.tensors[name].type = 8
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=target)
    weights = checkpoint.graph_weights(Graph(contract="reference"), provider=provider)
    assert weights.parameters(name) == dict(ggml=True, type=8)
    assert weights[name].dtype == ("uint8" if provider == "cuda" else "uint32")
    assert weights["output_norm.weight"].dtype == "float32"


def test_dspark_rejects_q8_rows_without_complete_blocks(paired):
    target, gguf = paired
    gguf.tensors["markov_w1.weight"].type = 8  # This small fixture has a rank of four.
    with pytest.raises(GGUFError, match="row encoding"):
        DSparkDraftCheckpoint("sidecar.gguf", target=target)


# DSPARK-EXPERIMENTAL
def test_dspark_q4_k_m_matrix_types_use_shared_codec(paired, monkeypatch):
    import akas.models.dspark.weights as weights

    target, gguf = paired
    gguf.tensors["blk.0.ffn_gate.weight"].type = 12
    gguf.tensors["blk.0.ffn_down.weight"].type = 14
    monkeypatch.setattr(
        weights, "weight_storage", lambda kind, width, **kwargs: (1, "uint32")
    )
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=target)
    assert checkpoint.graph_weights(
        Graph(contract="reference"), provider="webgpu"
    ).parameters("blk.0.ffn_gate.weight") == dict(ggml=True, type=12)


# DSPARK-EXPERIMENTAL
def test_dspark_anchor_first_defaults_when_metadata_is_absent(paired):
    target, gguf = paired
    del gguf.metadata["dflash.sample_from_anchor"]
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=target)
    assert checkpoint.config.block_size == 3


class Buffer:
    def __init__(self, device, *, fail=False):
        self.device = device
        self.shape = (1024,)
        self.released = False
        self.children = []
        self.fail = fail

    def view(self, shape):
        if self.fail:
            raise RuntimeError("view failure")
        value = Buffer(self.device)
        self.children.append(value)
        return value

    def release(self):
        self.released = True


def test_dspark_upload_releases_borrowed_views_without_freeing_target(
    paired, monkeypatch
):
    import akas.models.dspark.weights as module

    target, gguf = paired
    device = object()
    base = Buffer(device)
    executor = SimpleNamespace(checkpoint=target, weights={"token_embd.weight": base})
    own = {"draft-weight": Buffer(device)}
    calls = []

    def upload(actual_device, actual_checkpoint):
        calls.append((actual_device, actual_checkpoint))
        return own

    monkeypatch.setattr(module, "upload_packed", upload)
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=executor)
    result = checkpoint.upload(device)
    assert calls == [(device, gguf)] and len(base.children) == 1
    assert result["target.token_embd.weight"] is base.children[0]
    for buffer in result.values():
        buffer.release()
    assert (
        own["draft-weight"].released and base.children[0].released and not base.released
    )


def test_dspark_upload_failure_releases_new_buffers_and_prior_views(
    paired, monkeypatch
):
    import akas.models.dspark.weights as module

    target, _ = paired
    device = object()
    target.gguf.tensors["output.weight"] = SimpleNamespace(shape=(16, 64), type=1)
    head, embedding = Buffer(device), Buffer(device, fail=True)
    executor = SimpleNamespace(
        checkpoint=target,
        weights={"token_embd.weight": embedding, "output.weight": head},
    )
    own = Buffer(device)
    monkeypatch.setattr(module, "upload_packed", lambda *_: {"weight": own})
    checkpoint = DSparkDraftCheckpoint("sidecar.gguf", target=executor)
    with pytest.raises(RuntimeError, match="view failure"):
        checkpoint.upload(device)
    assert own.released and head.children[0].released
    assert not head.released and not embedding.released
