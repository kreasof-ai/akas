"""Independent Qwen4 text probe using Hugging Face layers and FP64 experts."""

from functools import lru_cache
from importlib.util import find_spec
import json
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

from akas.checkpoints.safetensors import read_tensor
from akas.models.qwen4.weights import Qwen4Checkpoint


def raw_bf16(array):
    return torch.from_numpy(np.array(array, dtype="uint16", copy=True)).view(torch.bfloat16)


def load_checkpoint_tensor(checkpoint, key, device):
    info = checkpoint.tensors[key]
    array = read_tensor(info)
    value = raw_bf16(array) if info.dtype == "BF16" else torch.from_numpy(array.copy())
    return value.to(device)


class MappedNgramTable(torch.nn.Module):
    """Gather only codebook rows used by the probe; use the original HF hashes."""

    def __init__(self, checkpoint, prefix):
        super().__init__()
        self.register_buffer("weight", torch.empty((0,), device="meta"), persistent=False)
        self.scale = load_checkpoint_tensor(checkpoint, prefix + "weight_scale", "cpu")
        self.shards = tuple(
            checkpoint.tensors[f"{prefix}shard_{i}.weight"]
            for i in range(checkpoint.config.split_ngram_parts)
        )
        self.rows = self.shards[0].shape[0]

    @lru_cache(maxsize=128)
    def shard(self, index):
        info = self.shards[index]
        return np.memmap(
            info.shard, dtype="uint8", mode="r", offset=info.offset, shape=info.shape
        )

    def forward(self, ids):
        selected = ids.detach().cpu().numpy()
        flat = selected.reshape(-1)
        result = np.empty((flat.size, self.shards[0].shape[1]), dtype="uint8")
        shards, rows = np.divmod(flat, self.rows)
        for index in np.unique(shards):
            mask = shards == index
            result[mask] = self.shard(int(index))[rows[mask]]
        bits = torch.from_numpy(result)
        values = bits.view(torch.float8_e4m3fn).to(torch.bfloat16) * self.scale
        return values.reshape(*selected.shape, result.shape[-1]).to(ids.device)


class Fp64Experts(torch.nn.Module):
    """Reference dynamic FP8 activation scaling with FP64 matrix products."""

    def __init__(self, checkpoint, prefix):
        super().__init__()
        self.checkpoint, self.prefix = checkpoint, prefix

    def project(self, activation, expert, projection):
        key = f"{self.prefix}{expert}.{projection}.weight"
        checkpoint = self.checkpoint
        bits = torch.from_numpy(read_tensor(checkpoint.tensors[key]).copy()).to(activation.device)
        scales = load_checkpoint_tensor(checkpoint, key + "_scale_inv", activation.device)
        weights = bits.view(torch.float8_e4m3fn).to(torch.float64)
        scales = scales.to(torch.bfloat16).to(torch.float64)
        weights *= scales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        return (activation @ weights.T).to(torch.bfloat16)

    @staticmethod
    def encode(activation):
        shape = activation.shape
        blocks = activation.float().reshape(-1, 128)
        scale = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448
        encoded = (blocks / scale).to(torch.float8_e4m3fn)
        return (encoded.to(torch.float64) * scale.to(torch.float64)).reshape(shape)

    def forward(self, hidden, indices, routing):
        quantized = self.encode(hidden)
        contributions = torch.empty(
            (*indices.shape, hidden.shape[-1]), device=hidden.device, dtype=torch.float64
        )
        for expert in indices.unique().tolist():
            owners, ranks = torch.where(indices == expert)
            gate = self.project(quantized[owners], expert, "gate_proj")
            up = self.project(quantized[owners], expert, "up_proj")
            activated = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
            down = self.project(self.encode(activated), expert, "down_proj")
            contributions[owners, ranks] = down.double() * routing[owners, ranks, None]
        return contributions.sum(dim=1).to(hidden.dtype)


def build_reference(checkpoint, device):
    config = Qwen4MoeTextConfig(**json.loads(
        (checkpoint.directory / "config.json").read_text()
    )["text_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config).to(device)
    for index, layer in enumerate(model.model.layers):
        scope = f"model.language_model.layers.{index}."
        layer.mlp.experts = Fp64Experts(checkpoint, scope + "mlp.experts.")
        if hasattr(layer, "ple") and layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = MappedNgramTable(
                checkpoint, scope + "ple.ple_embedding.ngram_embedding."
            )
    state = {}
    for name, param in model.state_dict().items():
        key = "model.language_model." + name.removeprefix("model.") if name.startswith("model.") else name
        value = load_checkpoint_tensor(checkpoint, key, device)
        if tuple(value.shape) != tuple(param.shape):
            raise ValueError(f"checkpoint shape mismatch for {name}: {value.shape} vs {param.shape}")
        if name.endswith(("linear_attn.A_log", "linear_attn.norm.weight", "linear_attn.dt_bias")):
            value = value.float()
        state[name] = value
    model.load_state_dict(state, assign=True, strict=True)
    return model.eval()


def probe_prompts(checkpoint):
    from akas.text.tokenizer import Tokenizer

    config = json.loads((checkpoint.directory / "config.json").read_text())["text_config"]
    tokenizer = Tokenizer.from_pretrained(checkpoint.directory / "tokenizer-compat")
    return {
        "bos": [config["bos_token_id"]],
        "chat": tokenizer.encode(
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
            add_bos=False,
            parse_special=True,
        ),
    }


@torch.inference_mode()
def eager_logits(checkpoint, prompts, device, *, transform=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build_reference(checkpoint, device)
    if transform is not None:
        transform(model)
    reference = {}
    for name, prompt in prompts.items():
        ids = torch.tensor([prompt], device=device)
        initial = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        logits = initial.logits[0, -1].float().cpu().numpy()
        next_id = torch.tensor([[int(logits.argmax())]], device=device)
        continued = model(
            input_ids=next_id,
            cache=initial.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        reference[name] = logits, continued.logits[0, -1].float().cpu().numpy()
    return reference


def record_eager(checkpoint_path, output, device, *, canonical_prefill=False):
    from tempfile import TemporaryDirectory

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.workload import synthetic_prompts
    from akas.checkpoints.identity import checkpoint_digest
    from akas.optimization.context import workload

    checkpoint = Qwen4Checkpoint(checkpoint_path, tokenizer=False)
    if canonical_prefill:
        requested = workload("concurrent-prefill-v1")
        smallest = min(requested["batches"])
        prefix, = requested["prefix_tokens"]
        prompts = {"canonical-prefill": synthetic_prompts(checkpoint.config.vocab, smallest, prefix)[0]}
    else:
        prompts = probe_prompts(checkpoint)
    metadata = dict(
        protocol="qwen4-fp64-expert-reference",
        checkpoint_sha256=checkpoint_digest(checkpoint.directory),
        prompts=prompts,
        reference_device=device,
    )
    recorder = Recorder(
        output,
        metadata,
        kind="diagnostic",
        dependency_sources={"transformers": Path(find_spec("transformers").origin).parent},
    )
    recorder.artifact(__file__, "probe.py")
    status = "failed"
    try:
        print("REFERENCE PROMPT LENGTHS", {name: len(ids) for name, ids in prompts.items()}, flush=True)
        reference = eager_logits(checkpoint, prompts, device)
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "logits.npz"
            np.savez_compressed(source, **{name: np.stack(values) for name, values in reference.items()})
            recorder.artifact(source, "logits.npz")
        metadata["greedy"] = {name: [int(row.argmax()) for row in values] for name, values in reference.items()}
        print("REFERENCE GREEDY", metadata["greedy"], flush=True)
        status = "passed"
    finally:
        recorder.update({"metadata": metadata, "results": []}, final=True, status=status)
        print("EAGER REFERENCE RUN", recorder.id, flush=True)


def trace_eager(checkpoint, prompt):
    """Retain eager BOS layer boundaries and routing without changing arithmetic."""
    model = build_reference(checkpoint, "cpu")
    values = {}

    def save(name, value):
        values[name] = value.to(torch.int32 if name.endswith(".ids") else torch.float32).numpy().reshape(-1).copy()

    for index, layer in enumerate(model.model.layers):
        scope = f"layer.{index}"
        layer.attn_hyper_connection.register_forward_pre_hook(
            lambda _, inputs, key=scope: save(key + ".attn_residual_input", inputs[0])
        )
        layer.attn_hyper_connection.register_forward_hook(
            lambda _, _inputs, output, key=scope: save(key + ".attn_input", output[0])
        )
        attention = getattr(layer, "linear_attn", None) or layer.self_attn
        attention.register_forward_hook(
            lambda _, _inputs, output, key=scope: save(
                key + ".attn_output", output[0] if isinstance(output, tuple) else output
            )
        )
        layer.mlp_hyper_connection.register_forward_pre_hook(
            lambda _, inputs, key=scope: save(key + ".ffn_residual_input", inputs[0])
        )
        layer.mlp_hyper_connection.register_forward_hook(
            lambda _, _inputs, output, key=scope: save(key + ".ffn_input", output[0])
        )

        def router(_, _inputs, output, key=scope):
            _, weights, ids = output
            save(key + ".ids", ids)
            save(key + ".routing", weights)

        layer.mlp.gate.register_forward_hook(router)
        layer.mlp.register_forward_hook(
            lambda _, _inputs, output, key=scope: save(key + ".ffn_output", output)
        )
        layer.register_forward_hook(
            lambda _, _inputs, output, key=scope: save(key + ".output", output)
        )
    model.model.hyper_connection_mixer.register_forward_hook(
        lambda _, _inputs, output: save("hidden", output)
    )
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([prompt]), use_cache=True, logits_to_keep=1).logits
        save("logits", logits)
    return values


def trace_akas(model, slot, prompt):
    """Replay the measured C1 decode plan, copying values before scratch reuse."""
    from akas.tensor.executor import submit

    values = {}
    index, update = 0, "attn"
    frame = model.batch(1)
    frame.prepare([slot], [prompt], model.positions)

    def save(name, buffer):
        if name in values:
            raise ValueError(f"duplicate trace value {name}")
        values[name] = frame.buffers[buffer].to_numpy()[0].reshape(-1).copy()

    for call, entry in zip(frame.forward.definition.calls, frame.forward.plan, strict=True):
        submit(model.device, (entry,))
        kind = call.kind
        prefix = f"layer.{index}"
        if kind == "group_rms" and call.arguments[1].endswith("attn_hyper_connection.hc_norm.weight"):
            save(prefix + ".attn_residual_input", call.arguments[0])
        elif kind in ("hyper_mix", "hyper_project_mix") and index < len(model.config.layers):
            save(prefix + "." + update + "_input", "normal")
        elif kind == "bf16_linear" and call.arguments[-1] == "ffn":
            save(prefix + ".attn_output", "ffn")
        elif kind == "router":
            save(prefix + ".ids", "ids")
        elif kind == "round_bf16" and call.arguments[-1] == "router_weights_rounded":
            save(prefix + ".routing", "router_weights_rounded")
        elif kind == "moe_combine":
            save(prefix + ".ffn_output", "ffn")
        elif kind in ("hyper_update", "hyper_update_norm"):
            if update == "attn":
                save(prefix + ".ffn_residual_input", "hyper")
                update = "ffn"
            else:
                save(prefix + ".output", "hyper")
                index += 1
                update = "attn"
                if kind == "hyper_update_norm" and call.arguments[3].endswith(
                    "attn_hyper_connection.hc_norm.weight"
                ):
                    save(f"layer.{index}.attn_residual_input", "hyper")
    if index != len(model.config.layers):
        raise ValueError("BOS replay did not cover every layer")
    save("hidden", "normal")
    save("logits", "logits")
    return values


def record_bos_trace(checkpoint_path, output, *, bundle=None, oracle_id=None):
    from tempfile import TemporaryDirectory

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.checkpoints.identity import checkpoint_digest

    if bool(bundle) != bool(oracle_id):
        raise ValueError("AKAS trace requires both the measured bundle and the eager trace")
    checkpoint = Qwen4Checkpoint(checkpoint_path, tokenizer=False)
    prompt = probe_prompts(checkpoint)["bos"]
    details = dict(
        protocol="qwen4-bos-layer-trace",
        prompt=prompt,
        checkpoint_sha256=checkpoint_digest(checkpoint.directory),
        program_sha256=digest(Path(bundle) / "program.json") if bundle else None,
        oracle_run=oracle_id,
    )
    dependencies = {
        name: Path(find_spec(name).origin).parent
        for name in (("tensor", "transformers") if bundle else ("transformers",))
    }
    run = Recorder(output, details, kind="diagnostic", dependency_sources=dependencies)
    run.artifact(__file__, "probe.py")
    status = "failed"
    try:
        if bundle:
            import tensor
            from akas.models.qwen4 import Qwen4MoE

            oracle = Path("/data/qwen4-reference-history/runs") / oracle_id
            seal = json.loads((oracle / "run.json").read_text())
            artifact = next(row for row in seal["artifacts"] if row["path"] == "layers.npz")
            if (
                seal["status"] != "passed"
                or seal["metadata"]["prompt"] != prompt
                or seal["metadata"]["checkpoint_sha256"] != details["checkpoint_sha256"]
                or artifact["sha256"] != digest(oracle / "layers.npz")
            ):
                raise ValueError("eager trace does not match the BOS checkpoint and prompt")
            with tensor.Device() as device, Qwen4MoE(
                checkpoint_path, bundle, device, checkpoint_options={"tokenizer": False}
            ) as model:
                slot = model.capacity - 1
                model.admit_at(slot)
                model.prefill([slot], [prompt])
                captured = model.last_frame.feature("logits").to_numpy()[0].copy()
                model.release(slot)
                model.admit_at(slot)
                try:
                    values = trace_akas(model, slot, prompt)
                    np.testing.assert_array_equal(values["logits"], captured)
                finally:
                    model.release(slot)
            details["replay_bitwise"] = True
            details["checks"] = []
            with np.load(oracle / "layers.npz") as expected:
                missing = set(expected.files) - values.keys()
                extra = values.keys() - set(expected.files)
                if missing or extra:
                    raise ValueError(
                        f"trace boundaries differ: missing {sorted(missing)}, extra {sorted(extra)}"
                    )
                for name, actual in values.items():
                    reference = expected[name]
                    diff = actual.astype("float64") - reference
                    info = dict(name=name, exact=int(np.count_nonzero(diff == 0)), size=diff.size)
                    if name.endswith(".ids"):
                        info["common"] = len(set(actual) & set(reference))
                    else:
                        info.update(rms=float(np.sqrt(np.mean(diff**2))),
                                    max_abs=float(np.max(np.abs(diff))))
                    details["checks"].append(info)
                    if name.startswith(("layer.0.", "layer.1.")) or "." not in name:
                        print("BOS TRACE", info, flush=True)
        else:
            torch.set_num_threads(6)
            values = trace_eager(checkpoint, prompt)
        details["greedy"] = int(values["logits"].argmax())
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "layers.npz"
            np.savez_compressed(source, **values)
            run.artifact(source, source.name)
        status = "passed"
    finally:
        run.update({"metadata": details, "results": []}, final=True, status=status)
        print("BOS TRACE RUN", run.id, status, flush=True)


def record_hyper_rounding(checkpoint_path, output, oracle_id):
    """Isolate the hyper-connection rounding choices in the independent model."""
    from types import MethodType

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.checkpoints.identity import checkpoint_digest

    checkpoint = Qwen4Checkpoint(checkpoint_path, tokenizer=False)
    reference = Path(output) / "runs" / oracle_id
    seal = json.loads((reference / "run.json").read_text())
    artifact = next(row for row in seal["artifacts"] if row["path"] == "logits.npz")
    identity = checkpoint_digest(checkpoint.directory)
    expected_identity = seal["metadata"]["checkpoint_sha256"]
    if expected_identity.startswith("{"):
        expected_identity = json.loads(expected_identity)["sha256"]
    prompts = probe_prompts(checkpoint)
    if (seal["status"] != "passed" or expected_identity != identity or prompts != seal["metadata"]["prompts"]
            or artifact["sha256"] != digest(reference / "logits.npz")):
        raise ValueError("rounding comparison requires the matching short-probe oracle")
    metadata = dict(protocol="qwen4-hyper-rounding-eager", reference_run=oracle_id,
                    checkpoint_sha256=identity, checks=[])
    recorder = Recorder(
        output, metadata, kind="diagnostic",
        dependency_sources={"transformers": Path(find_spec("transformers").origin).parent},
    )
    recorder.artifact(__file__, "probe.py")

    def transform(model, *, fp32_residual):
        def forward(module, hyper):
            weights = module.hc_norm(hyper)
            low = torch.nn.functional.silu(module.input_mix_weight_down(weights) / module.hc_count)
            gate = torch.sigmoid(module.input_mix_weight_up(low).float())
            shape = (module.hc_count, module.hidden_size)
            mixed = (gate.unflatten(-1, shape) * weights.float().unflatten(-1, shape)).mean(-2)
            if module.block_inject_weight is None:
                return mixed.to(hyper.dtype)
            injection = module.block_inject_weight(weights) / module.hc_count
            if fp32_residual:
                injection = injection.float()
            return mixed.to(hyper.dtype), hyper, 2 * torch.sigmoid(injection)

        model.model.hyper_connection_mixer.forward = MethodType(forward, model.model.hyper_connection_mixer)
        for layer in model.model.layers:
            for module in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                module.forward = MethodType(forward, module)
            if fp32_residual:
                layer.mlp_hyper_connection.register_forward_pre_hook(
                    lambda _, values: (values[0].to(torch.bfloat16),)
                )
                layer.register_forward_hook(lambda _, _values, result: result.to(torch.bfloat16))

    status = "failed"
    try:
        torch.set_num_threads(6)
        with np.load(reference / "logits.npz") as expected:
            for residual in (False, True):
                def install(model):
                    transform(model, fp32_residual=residual)

                output_rows = eager_logits(checkpoint, prompts, "cpu", transform=install)
                for name, rows in output_rows.items():
                    actual = rows[0]
                    truth = expected[name][0]
                    difference = actual.astype("float64") - truth
                    row = dict(
                        prompt=name, fp32_mix=True, fp32_residual=residual, greedy=int(actual.argmax()),
                        expected=int(truth.argmax()), rms=float(np.sqrt(np.mean(difference**2))),
                        bos_margin=float(actual[3710] - actual[2]) if name == "bos" else None,
                    )
                    metadata["checks"].append(row)
                    print("HYPER ROUNDING", row, flush=True)
        status = "passed"
    finally:
        recorder.update(dict(metadata=metadata, results=[]), final=True, status=status)
        print("HYPER ROUNDING RUN", recorder.id, status, flush=True)


def compare(checkpoint_path, bundle, output, reference_id=None, canonical_reference_id=None):
    from tempfile import TemporaryDirectory

    import tensor

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.checkpoints.identity import checkpoint_digest
    from akas.models.qwen4 import Qwen4MoE

    checkpoint = Qwen4Checkpoint(checkpoint_path, tokenizer=False)
    prompts = probe_prompts(checkpoint)
    protocol = "qwen4-fp64-expert-probe"
    metadata = {
        "protocol": protocol,
        "program_sha256": digest(Path(bundle) / "program.json"),
        "checkpoint": str(checkpoint.directory),
        "checkpoint_sha256": checkpoint_digest(checkpoint.directory),
        "reference_id": reference_id,
        "canonical_reference_id": canonical_reference_id,
    }
    recorder = Recorder(
        output,
        metadata,
        kind="diagnostic",
        dependency_sources={
            "tensor": Path(find_spec("tensor").origin).parent,
            "transformers": Path(find_spec("transformers").origin).parent,
        },
    )
    recorder.artifact(__file__, "probe.py")
    checks = []
    slot_checks = []

    def read_reference(identity):
        directory = Path("/data/qwen4-reference-history/runs") / identity
        seal = json.loads((directory / "run.json").read_text())
        checksum = next(row["sha256"] for row in seal["artifacts"] if row["path"] == "logits.npz")
        checkpoint_hash = seal["metadata"]["checkpoint_sha256"]
        if checkpoint_hash.startswith("{"):
            checkpoint_hash = json.loads(checkpoint_hash)["sha256"]
        if (
            seal["status"] != "passed"
            or checkpoint_hash != metadata["checkpoint_sha256"]
            or checksum != digest(directory / "logits.npz")
        ):
            raise ValueError("reference logits do not match the probe")
        inputs = seal["metadata"]["prompts"]
        with np.load(directory / "logits.npz") as saved:
            return inputs, {name: saved[name] for name in inputs}

    try:
        if reference_id is None:
            print("REFERENCE PROMPTS", prompts, flush=True)
            reference = eager_logits(checkpoint, prompts, "cuda")
            torch.cuda.empty_cache()
        else:
            reference_prompts, reference = read_reference(reference_id)
            if reference_prompts != prompts:
                raise ValueError("BOS/chat reference inputs differ")
        if canonical_reference_id is not None:
            canonical_prompts, canonical_reference = read_reference(canonical_reference_id)
            prompts.update(canonical_prompts)
            reference.update(canonical_reference)
        print("REFERENCE GREEDY", {k: [int(x.argmax()) for x in v] for k, v in reference.items()}, flush=True)
        with (
            TemporaryDirectory() as temporary,
            tensor.Device() as device,
            Qwen4MoE(
                checkpoint_path, bundle, device, checkpoint_options={"tokenizer": False}
            ) as akas,
        ):
            slot = akas.capacity - 1
            for name, prompt in prompts.items():
                outputs = []
                teachers = [int(reference[name][0].argmax())]
                for _ in range(2):
                    akas.admit_at(slot)
                    try:
                        akas.prefill([slot], [prompt])
                        first = akas.last_frame.feature("logits").to_numpy()[0].copy()
                        akas.decode([slot], teachers)
                        second = akas.last_frame.feature("logits").to_numpy()[0].copy()
                        outputs.append((first, second))
                    finally:
                        akas.release(slot)
                same = all(np.array_equal(a, b) for a, b in zip(*outputs, strict=True))
                slot_checks.append(dict(prompt=name, slot=slot, bitwise=same))
                for step, (actual, expected) in enumerate(zip(outputs[0], reference[name], strict=True)):
                    error = actual.astype("float64") - expected
                    best = np.argsort(expected)[-2:]
                    result = dict(
                        prompt=name,
                        step=step,
                        teacher_forced=bool(step),
                        actual=int(actual.argmax()),
                        expected=int(expected.argmax()),
                        rms=float(np.sqrt(np.mean(error**2))),
                        max_abs=float(np.abs(error).max()),
                        reference_margin=float(expected[best[1]] - expected[best[0]]),
                    )
                    checks.append(result)
                    print("MODEL REFERENCE", result, flush=True)
                    artifact = f"{name}-{step}.npz"
                    source = Path(temporary) / artifact
                    np.savez_compressed(source, actual=actual, expected=expected)
                    recorder.artifact(source, artifact)
    finally:
        recorder.update(
            {
                "metadata": {
                    **metadata,
                    "checks": checks,
                    "prompts": prompts,
                    "slot_checks": slot_checks,
                    "model_throughput_qualified": False,
                },
                "results": [],
            },
            final=True,
            status="passed"
            if len(checks) == 2 * len(prompts)
            and all(c["actual"] == c["expected"] for c in checks)
            and all(c["bitwise"] for c in slot_checks)
            else "failed",
        )
        print("MODEL REFERENCE RUN", recorder.id, flush=True)
