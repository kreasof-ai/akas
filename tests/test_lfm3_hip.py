"""Independent LFM3 HIP equation and state-reuse qualification."""
import os

import numpy as np
import pytest

from akas.models.lfm3 import LFM3, LFM3Checkpoint
from support.lfm3 import gguf_fixture, oracle


HIP = pytest.mark.skipif(
    os.environ.get("TENSOR_HIP") != "1" or not os.environ.get("TENSOR_HIPCC"),
    reason="set TENSOR_HIP=1 and TENSOR_HIPCC for native AMD HIP validation",
)


@HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("chunk", [32, 64])
def test_hip_model_matches_independent_equations(tmp_path, head_dim, chunk):
    from akas.benchmarking.state import RecurrentSnapshot
    from akas.compilation import compile_checkpoint
    from akas.tensor.device import hip_device

    path = gguf_fixture(
        tmp_path / "model.gguf",
        width=4 * head_dim,
        head_dim=head_dim,
        max_context=128,
    )
    checkpoint = LFM3Checkpoint(path, tokenizer=False)
    bundle = tmp_path / "program"
    with hip_device() as device:
        compile_checkpoint(
            LFM3,
            path,
            bundle,
            checkpoint_options={"tokenizer": False},
            geometries=[(2, 1), (2, chunk)],
            max_requests=4,
            max_context=128,
            model_options={
                "prefill_chunk": chunk,
                "activation_quantization": "mixed",
                "fused_sandwich": True,
                "q4_layout": "raw",
                "decode_splits": 32,
                "sliding_splits": 4,
                "ring_power_of_two": True,
                "fused_rotary_norm": True,
                "fused_attention_gate": True,
                "cooperative_decode_attention": True,
            },
            provider="hip",
            device=device,
            search=False,
        )
        rng = np.random.default_rng(18)
        seqs = [rng.integers(0, 64, n).tolist() for n in (81, 67)]

        def compare(actual, seq):
            expected = oracle(checkpoint, seq)
            assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.01
            assert np.max(np.abs(actual - expected)) / np.max(np.abs(expected)) < 0.01
            assert actual.argmax() == expected.argmax()

        with LFM3(
            path, bundle, device, checkpoint_options={"tokenizer": False}, graphs=True
        ) as model:
            slots = [model.admit_at(3), model.admit_at(1)]
            predictions = model.prefill(slots, seqs, chunk=chunk)
            actual = (
                model.batches.select(2, chunk)
                .feature("logits")
                .to_numpy()
                .reshape(2, 64)
            )
            for row, seq in enumerate(seqs):
                compare(actual[row], seq)
            saved = RecurrentSnapshot.capture(model)
            model.decode(slots[::-1], predictions[::-1])
            actual = (
                model.batches.select(2, 1).feature("logits").to_numpy().reshape(2, 64)
            )
            for row, index in enumerate((1, 0)):
                compare(actual[row], seqs[index] + [predictions[index]])
            saved.restore(model)
            model.decode(slots[::-1], predictions[::-1])
            replay = (
                model.batches.select(2, 1).feature("logits").to_numpy().reshape(2, 64)
            )
            np.testing.assert_array_equal(replay, actual)
            model.release(slots[0])
            reused = model.admit_at(3)
            model.prefill([reused, slots[1]], [[3, 5, 7], [9]], chunk=chunk)
            actual = (
                model.batches.select(2, chunk)
                .feature("logits")
                .to_numpy()
                .reshape(2, 64)
            )
            compare(actual[0], [3, 5, 7])