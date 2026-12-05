"""Check dense INT8 rounding against the independent Qwen4 reference."""

from importlib.util import find_spec
import json
from pathlib import Path

import numpy as np
import torch

from qwen4_reference import Qwen4Checkpoint, eager_logits, probe_prompts


class ChannelLinear(torch.nn.Module):
    """Symmetric per-output-channel INT8 weights and optional per-row INT8 input."""

    def __init__(self, module, *, quantize_input):
        super().__init__()
        weight = module.weight.float()
        scale = weight.abs().amax(dim=-1).clamp_min(1e-12) / 127
        self.scale = scale
        self.weight = torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.quantize_input = quantize_input

    def forward(self, x):
        activation = x.float()
        if self.quantize_input:
            scale = activation.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127
            activation = torch.round(activation / scale).clamp(-127, 127)
        else:
            scale = 1
        return ((activation @ self.weight.float().T) * self.scale * scale).to(x.dtype)


def replace_large_dense(model, *, quantize_input):
    sizes = []
    for name, module in tuple(model.named_modules()):
        if (
            isinstance(module, torch.nn.Linear)
            and module.in_features >= 256
            and module.out_features >= 512
            and module.bias is None
        ):
            parent, _, attribute = name.rpartition(".")
            sizes.append((name, module.weight.numel()))
            owner = model.get_submodule(parent) if parent else model
            setattr(owner, attribute, ChannelLinear(module, quantize_input=quantize_input))
    return sizes


class BlockLinear(torch.nn.Module):
    """Simulate weight-only INT8 with independent scales along the reduction."""

    def __init__(self, module, block):
        super().__init__()
        weight = module.weight.float()
        panels = weight.reshape(weight.shape[0], -1, block)
        self.scale = panels.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127
        self.weight = torch.round(panels / self.scale).clamp(-127, 127).to(torch.int8)

    def forward(self, x):
        decoded = (self.weight.float() * self.scale).flatten(1)
        return (x.float() @ decoded.T).to(x.dtype)


def block_int8_variants(model, variant):
    chosen = []
    for name, module in tuple(model.named_modules()):
        if not isinstance(module, torch.nn.Linear) or module.bias is not None:
            continue
        if module.in_features < 256 or module.in_features % 128 or module.out_features < 256:
            continue
        if variant == "head" and name != "lm_head":
            continue
        if variant == "gdn-head" and name != "lm_head" and ".linear_attn." not in name:
            continue
        parent, _, field = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, field, BlockLinear(module, 128))
        chosen.append((name, module.weight.numel()))
    return chosen


def record(checkpoint_path, history, reference_id, *, block_trials=False):
    from tempfile import TemporaryDirectory

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    checkpoint = Qwen4Checkpoint(checkpoint_path, tokenizer=False)
    prompts = probe_prompts(checkpoint)
    folder = Path(history) / "runs" / reference_id
    original = json.loads((folder / "run.json").read_text())
    checksum = next(row["sha256"] for row in original["artifacts"] if row["path"] == "logits.npz")
    if original["status"] != "passed" or original["metadata"]["prompts"] != prompts or checksum != digest(folder / "logits.npz"):
        raise ValueError("reference probe does not match")
    details = dict(protocol="qwen4-dense-int8-precision", reference_run=reference_id, checks=[],
                   block_k=128 if block_trials else None)
    run = Recorder(history, details, kind="diagnostic", dependency_sources={
        "transformers": Path(find_spec("transformers").origin).parent,
    })
    run.artifact(__file__, "dense-probe.py")
    run.artifact(Path(__file__).with_name("qwen4_reference.py"), "reference.py")
    status = "failed"
    try:
        with TemporaryDirectory() as directory, np.load(folder / "logits.npz") as trusted:
            variants = ("head", "gdn-head", "dense") if block_trials else ("w8", "a8w8")
            for mode in variants:
                sizes = []

                def transform(model):
                    if block_trials:
                        sizes.extend(block_int8_variants(model, mode))
                    else:
                        sizes.extend(replace_large_dense(model, quantize_input=(mode == "a8w8")))

                trial = eager_logits(checkpoint, prompts, "cpu", transform=transform)
                for name, values in trial.items():
                    expected = trusted[name]
                    for step, (actual, wanted) in enumerate(zip(values, expected, strict=True)):
                        difference = actual.astype("float64") - wanted
                        row = dict(
                            mode=mode,
                            prompt=name,
                            step=step,
                            actual=int(actual.argmax()),
                            expected=int(wanted.argmax()),
                            rms=float(np.sqrt(np.mean(difference**2))),
                            weights=sum(count for _, count in sizes),
                            projections=len(sizes),
                        )
                        # A second-step comparison requires the same preceding token.
                        if step and int(values[0].argmax()) != int(expected[0].argmax()):
                            row["rms"] = None
                            row["compares_same_prefix"] = False
                        details["checks"].append(row)
                        print("DENSE INT8", row, flush=True)
                        source = Path(directory) / f"{mode}-{name}-{step}.npz"
                        np.savez_compressed(source, actual=actual, expected=wanted)
                        run.artifact(source, source.name)
        status = "passed" if all(row["actual"] == row["expected"] for row in details["checks"]) else "failed"
    finally:
        run.update({"metadata": details, "results": []}, final=True, status=status)
        print("INT8 REFERENCE RUN", run.id, status, flush=True)
