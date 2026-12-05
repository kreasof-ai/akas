"""BOS and chat token/logit probes with the frozen runtime settings, without timings."""

import asyncio
from hashlib import sha256
from importlib import metadata
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def vllm_logits(settings, inputs, vocab):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    options = {**settings, "max_logprobs": -1, "logprobs_mode": "raw_logits"}
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False, logprobs=-1)

    async def run():
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
        try:
            rows = []
            for index, tokens in enumerate(inputs):
                last = None
                async for step in engine.generate(dict(prompt_token_ids=tokens), params, f"qwen4-reference-{index}"):
                    last = step.outputs[0]
                if last is None or len(last.token_ids) != 1:
                    raise RuntimeError("vLLM returned an incomplete reference probe")
                logprobs = last.logprobs[-1]
                values = (
                    {token: info.logprob for token, info in logprobs.items()}
                    if hasattr(logprobs, "items")
                    else dict(enumerate(logprobs))
                )
                rows.append((last.token_ids[0], values))
            return rows
        finally:
            engine.shutdown()

    return asyncio.run(run())


def sglang_logits(settings, inputs, vocab):
    import sglang

    engine = sglang.Engine(**settings)
    sampling = dict(temperature=0, max_new_tokens=1, ignore_eos=True)
    try:
        rows = []
        for tokens in inputs:
            row = engine.generate(
                input_ids=tokens,
                sampling_params=sampling,
                return_logprob=True,
                top_logprobs_num=vocab,
            )
            if len(row["output_ids"]) != 1 or row["meta_info"].get("cached_tokens", 0):
                raise RuntimeError("SGLang returned an invalid reference probe")
            values = {entry[1]: entry[0] for entry in row["meta_info"]["output_top_logprobs"][-1]}
            rows.append((row["output_ids"][0], values))
        return rows
    finally:
        engine.shutdown()


def worker(runtime, reference_id, *, prepare_only=False):
    import numpy as np

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest

    history = Path("/data/qwen4-history")
    lock = json.loads(Path("/workspace/baseline-lock.json").read_text())["runs"][runtime]
    frozen = history / "runs" / lock["run_id"]
    if digest(frozen / "run.json") != lock["sha256"]:
        raise ValueError("frozen runtime checksum differs from the lock")
    original = json.loads((frozen / "run.json").read_text())["metadata"]
    distribution = metadata.distribution(runtime)
    version = distribution.version
    record_digest = sha256(distribution.read_text("RECORD").encode()).hexdigest()
    if version != original["runtime_version"] or record_digest != original["runtime_distribution"]["record_sha256"]:
        raise ValueError(f"deployed {runtime} revision {version} differs from the frozen revision")
    config = json.loads((frozen / "probe-config.json").read_text())
    raw_name = next(name for name in lock["artifact_checksums"] if name.endswith("-streaming.json"))
    raw_path = frozen / raw_name
    if digest(raw_path) != lock["artifact_checksums"][raw_name]:
        raise ValueError("frozen settings checksum differs from the lock")
    settings = json.loads(raw_path.read_text())["settings"]
    settings["model" if runtime == "vllm" else "model_path"] = "/data/qwen4-35b-a3b-fp8"

    reference = Path("/data/qwen4-reference-history/runs") / reference_id
    seal = json.loads((reference / "run.json").read_text())
    checksum = next(row["sha256"] for row in seal["artifacts"] if row["path"] == "logits.npz")
    checkpoint_hash = seal["metadata"]["checkpoint_sha256"]
    if checkpoint_hash.startswith("{"):
        checkpoint_hash = json.loads(checkpoint_hash)["sha256"]
    if (
        seal["status"] != "passed"
        or checkpoint_hash != original["checkpoint_sha256"]
        or checksum != digest(reference / "logits.npz")
    ):
        raise ValueError("the independent reference does not match this checkpoint")
    vocab = config["vocab"]
    probes = []
    with np.load(reference / "logits.npz") as tensors:
        for name, prompt in seal["metadata"]["prompts"].items():
            first = seal["metadata"]["greedy"][name][0]
            probes += [(name, 0, prompt, tensors[name][0]), (name, 1, [*prompt, first], tensors[name][1])]
    if prepare_only:
        print("VERIFIED FROZEN RUNTIME", runtime, version, record_digest, len(probes), "probes", flush=True)
        return
    details = dict(
        protocol="qwen4-external-logit-probe",
        runtime=runtime,
        version=version,
        distribution_sha256=record_digest,
        frozen_run=lock["run_id"],
        reference_run=reference_id,
        checkpoint_sha256=original["checkpoint_sha256"],
        settings=settings,
        model_throughput_qualified=False,
        checks=[],
    )
    run = Recorder(
        history,
        details,
        source_root="/workspace/akas",
        kind="diagnostic",
        dependency_sources={runtime: Path(find_spec(runtime).origin).parent},
    )
    run.artifact(__file__, "probe.py")
    status = "failed"
    try:
        collect = vllm_logits if runtime == "vllm" else sglang_logits
        measured = collect(settings, [prompt for _, _, prompt, _ in probes], vocab)
        with TemporaryDirectory() as temporary:
            for (name, step, prompt, expected), (greedy, values) in zip(probes, measured, strict=True):
                actual = np.full(expected.shape, np.nan, dtype="float32")
                for index, value in values.items():
                    actual[index] = value
                both_finite = np.isfinite(actual) & np.isfinite(expected)
                rms = None
                if both_finite.all():
                    delta = actual.astype("float64") - expected
                    rms = float(np.sqrt(np.mean((delta - delta.mean()) ** 2)))
                row = dict(
                    prompt=name,
                    input_ids=prompt,
                    step=step,
                    teacher_forced=bool(step),
                    actual=greedy,
                    expected=int(expected.argmax()),
                    scored=int(both_finite.sum()),
                    vocab=len(actual),
                    centered_logit_rms=rms,
                )
                details["checks"].append(row)
                print("UNTIMED EXTERNAL LOGITS", row, flush=True)
                source = Path(temporary) / f"{name}-{step}.npz"
                np.savez_compressed(source, actual=actual, expected=expected)
                run.artifact(source, source.name)
        status = "passed" if all(c["actual"] == c["expected"] and c["scored"] == c["vocab"] for c in details["checks"]) else "failed"
    finally:
        run.update({"metadata": details, "results": []}, final=True, status=status)
        print("EXTERNAL REFERENCE RUN", run.id, status, flush=True)


if __name__ == "__main__" and sys.argv[1:2] in (["--worker"], ["--prepare"]):
    worker(sys.argv[2], sys.argv[3], prepare_only=sys.argv[1] == "--prepare")
else:
    import modal

    runtime = os.environ.get("RUNTIME", "vllm")
    registry_image = {"vllm": "vllm/vllm-openai:qwen4", "sglang": "lmsysorg/sglang:qwen4"}[runtime]
    root = Path("/home/sagemaker-user/akas")
    app = modal.App("qwen4-untimed-" + runtime + "-reference")
    volume = modal.Volume.from_name("qwen4-blackwell")
    image = (
        modal.Image.from_registry(registry_image, add_python="3.12")
        .entrypoint([])
        .env(dict(
            PYTHONPATH="/workspace/akas/src",
            HF_HOME="/data/hf",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="8",
            OPENBLAS_NUM_THREADS="8",
        ))
        .add_local_dir(root / "src", "/workspace/akas/src")
        .add_local_file(
            root / "benchmarks/campaigns/qwen4-35b-a3b-fp8-blackwell.baseline-lock.json",
            "/workspace/baseline-lock.json",
        )
        .add_local_file(__file__, "/workspace/reference.py")
    )

    def python_command(mode, runtime_name, reference_id):
        python = sys.executable
        executable = shutil.which(runtime_name)
        if executable:
            first_line = Path(executable).read_bytes().split(b"\n", 1)[0]
            if first_line.startswith(b"#!") and Path(first_line[2:].decode().strip()).is_file():
                python = first_line[2:].decode().strip()
        return [python, "-u", "/workspace/reference.py", mode, runtime_name, reference_id]

    @app.function(image=image, volumes={"/data": volume}, cpu=2, memory=4096,
                  timeout=80, scaledown_window=2, max_containers=1)
    def verify_runtime(runtime_name, reference_id):
        subprocess.run(python_command("--prepare", runtime_name, reference_id), check=True, timeout=60)

    @app.function(
        image=image, gpu="RTX-PRO-6000", volumes={"/data": volume},
        cpu=8, memory=131072, timeout=360, max_containers=1, scaledown_window=2,
    )
    def run(runtime_name, reference_id):
        try:
            subprocess.run(
                python_command("--worker", runtime_name, reference_id),
                check=True,
                timeout=345,
            )
        finally:
            volume.commit()

    @app.local_entrypoint()
    def main(reference_id: str):
        run.remote(runtime, reference_id)

    @app.local_entrypoint()
    def prepare(reference_id: str):
        verify_runtime.remote(runtime, reference_id)
