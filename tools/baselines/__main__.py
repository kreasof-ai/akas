"""Run one isolated, bounded baseline probe and retain its complete provenance."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from akas.benchmarking.history import Recorder
from akas.benchmarking.provenance import digest, write
from akas.benchmarking.workload import STANDARD
from akas.checkpoints.identity import checkpoint_digest

NATIVE_FORMATS = ("bf16", "fp8", "f16", "nvfp4-mxfp8")


def model_definition(directory, name):
    matches = []
    for path in sorted(Path(directory).glob("*.json")):
        data = json.loads(path.read_text())
        if name == data["id"] or name in data.get("aliases", []):
            matches.append((path, data))
    if len(matches) != 1:
        raise ValueError("select one model definition by its ID or alias")
    return matches[0]


def select_weight_format(model, runtime, requested=None):
    """Select declared checkpoint bytes independently from execution dtype."""
    if requested is not None:
        selected = requested
    elif runtime == "llama" and model.get("modes") in (["tts"], ["asr"]):
        selected = "q8_0"
    elif runtime == "llama":
        selected = "q4_k_m"
    elif "bf16" in model["weights"]:
        selected = "bf16"
    else:
        native = [name for name in NATIVE_FORMATS if name in model["weights"]]
        if len(native) != 1:
            raise ValueError("select an explicit declared native weight format")
        selected = native[0]
    if selected not in model["weights"]:
        raise ValueError(f"model does not declare {selected} weights")
    if runtime in ("vllm", "sglang") and selected not in NATIVE_FORMATS:
        raise ValueError("native baselines require safetensors weights")
    return selected


def _nvidia_device():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=30,
    )
    rows = list(csv.reader(output.splitlines()))
    if not rows or len(rows[0]) != 5:
        raise RuntimeError("nvidia-smi returned an invalid GPU description")
    return tuple(value.strip() for value in rows[0])


def _vulkan_device(binary):
    listing = subprocess.check_output(
        [str(binary), "--list-devices"],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    for line in listing.splitlines():
        match = re.match(
            r"\s*Vulkan(\d+):\s*(.*?)\s*"
            r"\(\s*(\d+)\s*MiB(?:,\s*\d+\s*MiB free)?\)\s*$",
            line,
        )
        if match:
            index, name, memory_mib = match.groups()
            return name, "", f"Vulkan{index}", "Vulkan", int(memory_mib)
    raise RuntimeError("requested Vulkan GPU is absent: " + listing)


def _device_memory(provider):
    """Best-effort whole-device memory sample for the active provider."""
    if provider not in ("cuda", "vulkan", "webgpu", "hip"):
        return None
    if provider == "cuda":
        try:
            used = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            return int(used.splitlines()[0]) * 1024**2
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
    if os.name == "nt":
        command = (
            "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' "
            "-ErrorAction Stop).CounterSamples | ForEach-Object { "
            "[Console]::WriteLine($_.CookedValue) }"
        )
        try:
            output = subprocess.check_output(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                text=True,
                timeout=15,
                stderr=subprocess.DEVNULL,
            )
            values = [float(value) for value in output.split()]
            return int(max(values)) if values else None
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    if provider in ("vulkan", "webgpu", "hip"):
        values = []
        for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
            try:
                values.append(int(path.read_text().strip()))
            except (OSError, ValueError):
                pass
        return max(values) if values else None
    return None


def _terminate(process):
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runtime",
        choices=("vllm", "sglang", "llama", "akas", "inworld", "onejev", "sensenova"),
    )
    parser.add_argument("model", help="ID or alias from benchmarks/models")
    parser.add_argument("--models", type=Path, default=Path("benchmarks/models"))
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument(
        "--provider", choices=("cpu", "cuda", "vulkan", "webgpu", "hip"), default="cuda"
    )
    parser.add_argument(
        "--format",
        choices=(
            *NATIVE_FORMATS,
            "f32",
            "q4_0",
            "q4_k_m",
            "q8_0",
        ),
    )
    parser.add_argument(
        "--binary", type=Path, help="override the speech runtime executable"
    )
    parser.add_argument("--bundle", type=Path, help="compiled AKAS program bundle")
    parser.add_argument(
        "--prefill-chunk", type=int, help="select a compiled AKAS text prefill chunk"
    )
    parser.add_argument(
        "--tensor-source", type=Path, help="snapshot the local Tensor source for AKAS"
    )
    parser.add_argument(
        "--runtime-source",
        type=Path,
        help="local vLLM or SGLang Python package overlay",
    )
    parser.add_argument("--reference-run", help="frozen llama.cpp Vulkan speech run")
    parser.add_argument("--history", type=Path, default=Path("benchmarks"))
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument(
        "--optimized",
        action="store_true",
        help="enable graph execution and measure every standard shape",
    )
    parser.add_argument(
        "--workload",
        help="optional workload JSON; defaults to standard-v1 for optimized runs",
    )
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="measure concurrent token arrival times",
    )
    parser.add_argument(
        "--decision",
        action="store_true",
        help="measure one forward decision pass per request",
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="include the model's vision tower and a 1024x1024 image",
    )
    parser.add_argument(
        "--model-throughput-qualified",
        action="store_true",
        help="mark this timing run as covered by separate full-model qualification evidence",
    )
    parser.add_argument(
        "--qualification-run",
        help="sealed operation, diagnostic and teacher-forced evidence for this exact AKAS text program",
    )
    parser.add_argument(
        "--comparator-run",
        help="passed historical run for a matched performance comparison",
    )
    parser.add_argument(
        "--require-speedup",
        action="store_true",
        help="fail unless every canonical rate matches or beats the comparator",
    )
    args = parser.parse_args()
    if args.prefill_chunk is not None and not (
        args.runtime == "akas" and args.streaming and not args.decision
    ):
        parser.error("--prefill-chunk requires an AKAS streaming text run")
    if (
        args.seconds <= 0
        or (args.repeats is not None and args.repeats < 1)
        or (args.runtime in ("vllm", "sglang") and args.provider != "cuda")
    ):
        parser.error("a positive deadline and compatible provider are required")
    if (
        args.model_throughput_qualified
        and args.runtime == "akas"
        and not args.comparator_run
    ):
        parser.error("--model-throughput-qualified requires --comparator-run")
    if args.require_speedup and not args.comparator_run:
        parser.error("--require-speedup requires --comparator-run")
    if args.runtime == "llama" and args.mtp:
        parser.error("the llama.cpp probe currently measures AR")
    worker_env = os.environ.copy()
    runtime_sources = {}
    if args.tensor_source is not None:
        if args.runtime != "akas" or not (args.tensor_source / "src/tensor").is_dir():
            parser.error("--tensor-source must name a Tensor checkout for AKAS")
        runtime_sources["tensor"] = args.tensor_source.resolve()
    if args.runtime_source is not None:
        source = args.runtime_source.resolve()
        if (
            args.runtime not in ("vllm", "sglang")
            or not (source / args.runtime / "__init__.py").is_file()
        ):
            parser.error(
                "--runtime-source must contain the selected vLLM or SGLang package"
            )
        runtime_sources[args.runtime] = source
        python_paths = [str(source)]
        if worker_env.get("PYTHONPATH"):
            python_paths.append(worker_env["PYTHONPATH"])
        worker_env["PYTHONPATH"] = os.pathsep.join(python_paths)
    definition_path, model = model_definition(args.models, args.model)
    enhancement = model.get("runtime_options", {}).get("inworld", {}).get("enhancement")
    if enhancement and args.runtime in ("inworld", "akas"):
        if (
            args.mtp
            or args.optimized
            or args.streaming
            or args.binary is not None
            or (args.runtime == "inworld" and args.provider != "cpu")
            or (
                args.runtime == "akas"
                and (
                    args.provider not in ("vulkan", "webgpu", "hip")
                    or args.bundle is None
                )
            )
        ):
            parser.error("voice enhancement uses upstream CPU or AKAS Vulkan")
        if args.runtime == "inworld" and (
            args.bundle is not None or args.reference_run
        ):
            parser.error("--bundle and --reference-run apply to AKAS enhancement")
        from tools.baselines.enhancement import run

        weight_format = args.format or "f32"
        record = run(args, definition_path, model, enhancement, weight_format)
        print(record["id"], record["status"], flush=True)
        if record["status"] != "passed":
            raise SystemExit(1)
        return
    if args.runtime == "inworld":
        parser.error("the upstream runtime requires an enhancement model")
    speech = model.get("runtime_options", {}).get("llama", {}).get("speech")
    if speech and args.runtime in ("llama", "akas"):
        if args.mtp or args.optimized or args.streaming or args.provider == "cuda":
            parser.error(
                "the speech probe supports CPU, Vulkan or HIP and its own workload"
            )
        if args.runtime == "akas" and (
            args.provider not in ("vulkan", "webgpu", "hip")
            or args.bundle is None
            or args.binary is not None
        ):
            parser.error("AKAS speech requires Vulkan, WebGPU or HIP and --bundle")
        if args.runtime == "llama" and (args.bundle is not None or args.reference_run):
            parser.error("--bundle and --reference-run apply to AKAS speech")
        from tools.baselines.speech import run

        weight_format = select_weight_format(model, "llama", args.format)
        record = run(args, definition_path, model, speech, weight_format)
        print(record["id"], record["status"], flush=True)
        if record["status"] != "passed":
            raise SystemExit(1)
        return
    if args.decision:
        if (
            args.runtime not in ("akas", "onejev", "sensenova")
            or args.mtp
            or args.streaming
        ):
            parser.error("decision measurements require AKAS, OneJev or SenseNova")
        if args.runtime == "akas" and (args.bundle is None or args.provider != "cuda"):
            parser.error("AKAS decision measurements require CUDA and --bundle")
        if args.runtime != "akas" and args.bundle is not None:
            parser.error("--bundle applies to AKAS decision measurements")
    native_text = args.runtime == "akas" and not args.decision
    if args.qualification_run and (not native_text or not args.model_throughput_qualified):
        parser.error("--qualification-run requires qualified AKAS text measurements")
    if native_text and (
        args.bundle is None
        or not args.streaming
        or not args.optimized
        or args.provider not in ("cuda", "webgpu", "hip")
        or args.mtp
    ):
        parser.error(
            "AKAS text requires CUDA, WebGPU or HIP, --bundle, --optimized and --streaming"
        )
    if (
        args.provider == "cpu"
        or args.binary is not None
        or args.reference_run
        or (
            args.bundle is not None
            and not native_text
            and not (args.decision and args.runtime == "akas")
        )
    ):
        parser.error("the selected backend or options require a speech model")
    mode = "decision" if args.decision else "mtp" if args.mtp else "ar"
    if mode not in model["modes"]:
        parser.error("the model definition does not declare this generation mode")
    root = Path(__file__).resolve().parents[2]
    work = root / "build/baselines"
    work.mkdir(parents=True, exist_ok=True)
    weight_format = select_weight_format(model, args.runtime, args.format)
    weight = model["weights"][weight_format]
    checkpoint = (root / weight["path"]).resolve()
    if args.runtime == "sensenova":
        if not args.decision or args.provider != "cuda" or weight_format != "bf16":
            parser.error("SenseNova requires --decision with CUDA BF16")
        runtime_sources[args.runtime] = checkpoint / "sensenova_decision"
        worker_env["PYTHONPATH"] = str(checkpoint)
        worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
    name = f"{args.runtime}-{model['id']}-{mode}-{args.provider}-{weight_format}"
    if args.optimized:
        name += "-optimized"
    if args.streaming:
        name += "-streaming"
    raw, log, configuration = (
        work / f"{name}.{suffix}" for suffix in ("json", "log", "config.json")
    )
    python = (
        work / args.runtime / "bin/python"
        if args.runtime not in ("llama", "akas", "onejev")
        else Path(sys.executable)
    )
    command = [
        str(python),
        "-u",
        "-m",
        f"tools.baselines.{args.runtime}",
        "--config",
        str(configuration),
        "--out",
        str(raw),
    ]
    if args.provider in ("webgpu", "hip"):
        import tensor

        with tensor.Device(
            provider=args.provider,
            **(dict(max_buffer_size=1024**3) if args.provider == "webgpu" else {}),
        ) as device:
            info = dict(device.info)
        adapter = info.get("adapter", {})
        gpu_name = info["name"]
        capability = ""
        gpu_uuid = str(adapter.get("device", info.get("arch", args.provider)))
        driver = str(adapter.get("description", ""))
        memory_mib = int(info.get("memory_mib", 0))
        target = info["arch"]
    else:
        if args.provider == "cuda":
            gpu_name, capability, gpu_uuid, driver, memory_mib = _nvidia_device()
            target = "sm_" + capability.replace(".", "")
        else:
            try:
                if shutil.which("nvidia-smi") is None:
                    raise OSError("nvidia-smi is unavailable")
                gpu_name, capability, gpu_uuid, driver, memory_mib = _nvidia_device()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                if args.runtime != "llama":
                    raise
                gpu_name, capability, gpu_uuid, driver, memory_mib = _vulkan_device(
                    work / f"llama.cpp/build-{args.provider}/bin/llama-server"
                )
            target = "vulkan"
    config = dict(
        device_name=gpu_name,
        checkpoint=str(checkpoint),
        mode=mode,
        provider=args.provider,
        output_tokens=1 if args.decision else STANDARD["output_tokens"],
        shapes=[[1, 32], [4, 32], [1, 2048]],
        runtime_options=model.get("runtime_options", {}).get(args.runtime, {}),
        optimized=args.optimized,
        streaming=args.streaming,
        warmup=1,
        repeats=args.repeats or (3 if args.optimized else 1),
        deadline_seconds=args.seconds,
    )
    if args.decision:
        from akas.benchmarking.workload import load

        requested = load(
            args.workload
            or ("decision-vision-v1" if args.multimodal else "decision-forward-v1")
        )
        if not requested.get("decision") or requested["output_tokens"] != 1:
            parser.error("decision workloads require one forward pass per request")
        config.update(
            shapes=[
                [b, p] for b in requested["batches"] for p in requested["prefix_tokens"]
            ],
            output_tokens=1,
            decision=True,
            multimodal=args.multimodal,
            image_size=int(requested.get("image_size", 1024)),
            image_tokens=int(requested.get("image_tokens", 0)),
            microbatch=int(requested.get("microbatch", 0)) or None,
            definition=model.get("runtime_options", {})
            .get("akas", {})
            .get("definition"),
        )
    elif args.optimized or args.workload:
        from akas.optimization.context import workload

        requested = workload(args.workload or "standard-v1")
        config.update(
            shapes=[
                [b, p] for b in requested["batches"] for p in requested["prefix_tokens"]
            ],
            output_tokens=requested["output_tokens"],
        )
    if model.get("vocab") is not None:
        config["vocab"] = model["vocab"]
    elif args.runtime == "llama" or (native_text and checkpoint.is_file()):
        from akas.checkpoints.gguf import GGUF

        gguf = GGUF(checkpoint)
        config["vocab"] = len(gguf.metadata["tokenizer.ggml.tokens"])
    else:
        hf_config = json.loads((checkpoint / "config.json").read_text())
        hf_config = hf_config.get("backbone_config", hf_config)
        text_config = hf_config.get("text_config", hf_config)
        config["vocab"] = text_config.get(
            "unpadded_vocab_size", text_config["vocab_size"]
        )
    if args.runtime == "llama":
        runtime_sources["llama"] = work / "llama.cpp"
        config.update(
            binary=str(work / f"llama.cpp/build-{args.provider}/bin/llama-server"),
            runtime_revision=subprocess.check_output(
                ["git", "-C", str(work / "llama.cpp"), "rev-parse", "HEAD"], text=True
            ).strip(),
        )
    if native_text or (args.decision and args.runtime == "akas"):
        from akas.artifacts.read import read_program
        from tensor.runtime.cuda_target import matches_device

        config["bundle"] = str(args.bundle.resolve())
        program = read_program(config["bundle"])
        if (
            native_text
            and max(b for b, _ in config["shapes"]) > program["max_requests"]
        ):
            parser.error("streaming burst exceeds the program's request capacity")
        if args.prefill_chunk is not None:
            if not any(
                phase["phase"] == "prefill" and phase["chunk"] == args.prefill_chunk
                for phase in program["phases"]
            ):
                parser.error("--prefill-chunk must match a compiled prefill phase")
            config["prefill_chunk"] = args.prefill_chunk
        if program["provider"] != args.provider:
            parser.error("AKAS bundle provider does not match this run")
        if args.provider == "cuda" and not matches_device(
            program["target"], "sm_" + capability.replace(".", "")
        ):
            parser.error("AKAS bundle must target this CUDA GPU")
        if args.provider in ("webgpu", "hip") and program["target"] != target:
            parser.error("AKAS bundle must target this GPU")
        if program["model_options"].get("kv_dtype") not in (
            "float16",
            "bfloat16",
            "fp8",
            "nvfp4",
            "sealkv",
        ):
            parser.error("AKAS text measurements require a supported KV format")
    metadata = dict(
        runtime=args.runtime,
        model=model["model"],
        mode=mode,
        provider=args.provider,
        target=target,
        device=dict(
            name=gpu_name, uuid=gpu_uuid, driver=driver, memory_mib=int(memory_mib)
        ),
        purpose="comparison"
        if native_text or (args.decision and args.runtime == "akas")
        else "baseline"
        if args.optimized
        else "preflight",
        command=command,
        protocol="decision-forward-v1"
        if args.decision
        else "client-stream-burst-v1"
        if native_text
        else "baseline-stream-burst-v1"
        if args.streaming
        else "baseline-burst-v3"
        if args.optimized
        else "baseline-preflight-v1",
        checkpoint=str(checkpoint),
        checkpoint_sha256=checkpoint_digest(checkpoint),
        checkpoint_source=weight["source"],
        model_definition_sha256=digest(definition_path),
        environment={
            k: os.environ.get(k)
            for k in (
                "CUDA_HOME",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MAX_JOBS",
                "VK_ICD_FILENAMES",
                "LD_LIBRARY_PATH",
                "CUDA_VISIBLE_DEVICES",
                "VLLM_BATCH_INVARIANT",
                "VLLM_USE_BREAKABLE_CUDAGRAPH",
            )
        },
        warmup=1,
        repeats=config["repeats"],
        graphs=args.optimized if args.runtime != "llama" else None,
        weight_format=weight_format,
        kv_dtype="bfloat16"
        if args.runtime != "llama"
        else model.get("runtime_options", {})
        .get("llama", {})
        .get("cache_type_k", "float16"),
        prompts="deterministic uniform model-vocabulary IDs; seed=17+B*4099+P",
        sampling=dict(
            temperature=0, ignore_eos=True, output_tokens=config["output_tokens"]
        ),
    )
    if native_text:
        metadata.update(
            kv_dtype=program["model_options"]["kv_dtype"],
            vocab=config["vocab"],
            program_sha256=digest(args.bundle / "program.json"),
            model_throughput_qualified=bool(args.model_throughput_qualified),
        )
    comparator = None
    if args.comparator_run:
        from akas.benchmarking.history import load_record
        from akas.optimization.coverage import validate_comparator

        comparator = load_record(args.history, args.comparator_run)
        metadata["comparator_run_id"] = args.comparator_run
        try:
            validate_comparator(metadata, comparator, config["shapes"])
        except ValueError as error:
            parser.error(str(error))
    if args.model_throughput_qualified and args.runtime == "akas":
        from akas.optimization.coverage import check_program

        if args.qualification_run:
            from akas.benchmarking.history import load_record
            from akas.optimization.coverage import validate_qualification

            evidence = load_record(args.history, args.qualification_run)
            try:
                validate_qualification(metadata, evidence, config["shapes"], args.bundle)
            except ValueError as error:
                parser.error(str(error))
            metadata.update(
                qualification_run_id=evidence["id"],
                teacher_forced=evidence["metadata"]["teacher_forced"],
                incumbents=evidence["metadata"].get("incumbents", []),
            )
        failures = check_program(config["bundle"])
        if failures:
            parser.error(
                "throughput qualification requires complete kernel exploration: "
                + "; ".join(failures)
            )
    if args.decision:
        metadata.update(
            decision=True,
            multimodal=args.multimodal,
            image_size=config["image_size"],
            image_tokens=config["image_tokens"],
        )
    if args.runtime == "llama":
        metadata["runtime_binary_sha256"] = digest(config["binary"])
    if args.runtime in runtime_sources:
        metadata["runtime_source"] = str(runtime_sources[args.runtime])
    if args.runtime not in ("llama", "akas"):
        distribution = {"onejev": "qev", "sensenova": "transformers"}.get(
            args.runtime, args.runtime
        )
        frozen = subprocess.check_output(
            [
                str(python),
                "-c",
                "import importlib.metadata as m,json,hashlib,sys;d=m.distribution(sys.argv[1]);print(json.dumps(dict(versions={p.metadata['Name']:p.version for p in m.distributions()},record_sha256=hashlib.sha256(d.read_text('RECORD').encode()).hexdigest(),wheel=d.read_text('WHEEL'))))",
                distribution,
            ],
            text=True,
            env=worker_env,
        )
        environment = json.loads(frozen)
        metadata["dependencies"] = environment.pop("versions")
        metadata["runtime_distribution"] = environment
    run = Recorder(
        args.history,
        metadata,
        kind="configuration" if native_text else "baseline",
        dependency_sources=runtime_sources,
        change="Measure compiled AKAS streamed text execution"
        if native_text
        else "Measure optimized baseline execution"
        if args.optimized
        else "Qualify baseline execution; these probes are not tuned performance measurements",
    )
    run.artifact(definition_path, "model.json")
    write(configuration, config)
    run.artifact(configuration, "probe-config.json")
    raw.unlink(missing_ok=True)
    result = dict(schema="akas.benchmark.v1", metadata=metadata, results=[])
    process, status = None, "failed"
    try:
        if native_text or (args.decision and args.runtime == "akas"):
            run.program(config["bundle"])
        with log.open("w") as output:
            process = subprocess.Popen(
                command,
                cwd=root,
                env=worker_env,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            until = time.monotonic() + args.seconds
            memory_samples = []
            while process.poll() is None:
                if time.monotonic() >= until:
                    raise subprocess.TimeoutExpired(command, args.seconds)
                used = _device_memory(args.provider)
                if used is not None:
                    memory_samples.append(used)
                    metadata["sampled_peak_device_bytes"] = max(memory_samples)
                time.sleep(1)
            code = process.returncode
        data = json.loads(raw.read_text()) if raw.exists() else {}
        metadata.update(
            runtime_version=data.get("version"),
            runtime_revision=data.get("revision"),
            configuration=data.get("settings", data.get("command")),
            error=data.get("error"),
            returncode=code,
        )
        cases = {(r["batch"], r["prefix"]): r for r in data.get("cases", [])}
        for b, p in config["shapes"]:
            row = cases.get(
                (b, p),
                dict(
                    batch=b,
                    prefix=p,
                    output=config["output_tokens"],
                    status="failed",
                    error="worker did not complete this shape",
                ),
            )
            result["results"].append(
                dict(
                    case=dict(
                        batch=row["batch"],
                        prompt=row["prefix"],
                        generated=row["output"],
                        depth=0,
                        mixed=False,
                    ),
                    status="ok" if row["status"] == "passed" else "error",
                    samples=row.get("samples", []),
                    error=row.get("error"),
                    correctness=dict(
                        output_count=row.get("output_count", row["status"] == "passed"),
                        deterministic=row.get("deterministic"),
                        full_model_reference=bool(args.model_throughput_qualified),
                    ),
                )
            )
        if args.mtp and data.get("status") == "passed":
            previous_path = work / (
                f"{args.runtime}-{model['id']}-ar-{args.provider}-{weight_format}"
                + ("-optimized" if args.optimized else "")
                + ("-streaming" if args.streaming else "")
                + ".json"
            )
            previous = json.loads(previous_path.read_text())
            if len(previous["cases"]) != len(data["cases"]) or not all(
                (a["batch"], a["prefix"], a["output_ids"])
                == (b["batch"], b["prefix"], b["output_ids"])
                for a, b in zip(previous["cases"], data["cases"])
            ):
                raise ValueError("MTP output differs from the matching AR probe")
            metadata["greedy_ar_mtp_equal"] = True
        status = "passed" if code == 0 and data.get("status") == "passed" else "failed"
        if status == "failed" and not metadata.get("error"):
            metadata["error"] = (
                f"baseline worker exited with code {code}; inspect its retained log"
            )
    except subprocess.TimeoutExpired:
        status = "budget_exhausted"
        metadata["error"] = f"probe exceeded {args.seconds}s"
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
    finally:
        if process is not None and process.poll() is None:
            _terminate(process)
        if not result["results"] and raw.exists():
            partial = json.loads(raw.read_text())
            for row in partial.get("cases", []):
                result["results"].append(
                    dict(
                        case=dict(
                            batch=row["batch"],
                            prompt=row["prefix"],
                            generated=row["output"],
                            depth=0,
                            mixed=False,
                        ),
                        status="ok" if row["status"] == "passed" else "error",
                        samples=row.get("samples", []),
                        error=row.get("error"),
                    )
                )
        present = {(r["case"]["batch"], r["case"]["prompt"]) for r in result["results"]}
        for b, p in config["shapes"]:
            if (b, p) not in present:
                result["results"].append(
                    dict(
                        case=dict(
                            batch=b,
                            prompt=p,
                            generated=config["output_tokens"],
                            depth=0,
                            mixed=False,
                        ),
                        status="error",
                        error=metadata.get("error", "worker did not finish"),
                        samples=[],
                    )
                )
        for path in (raw, log):
            if path.exists():
                run.artifact(path, path.name)
        run.artifact(Path(__file__).with_name(args.runtime + ".py"), "probe.py")
        if args.runtime == "llama":
            binary = Path(config["binary"])
            if binary.is_file():
                metadata["binary_sha256"] = digest(binary)
            cache = binary.parents[1] / "CMakeCache.txt"
            if cache.is_file():
                run.artifact(cache, "CMakeCache.txt")
        if comparator is not None:
            from akas.optimization.coverage import compare_results

            comparison = compare_results(metadata, result["results"], comparator)
            metadata["comparison"] = comparison
            if args.require_speedup and not comparison["all_faster"]:
                status = "failed"
                metadata["error"] = (
                    "candidate did not match or beat comparator "
                    f"{args.comparator_run} on every canonical rate"
                )
        record = run.update(result, final=True, status=status)
        print(record["id"], record["status"], name, flush=True)
    if record["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
