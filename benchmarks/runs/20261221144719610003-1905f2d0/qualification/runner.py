"""Qualify final HIP bundles through the canonical optimizer without retuning."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
base_env = os.environ.copy()
base_env.update(
    TENSOR_HIP_HOME=r"D:\Workspace\kreasof-ai\github\tensor\build\therock-gfx1031",
    TENSOR_HIPCC=r"D:\Workspace\kreasof-ai\github\tensor\build\therock-gfx1031\Lib\site-packages\_rocm_sdk_core\bin\hipcc.exe",
    TENSOR_HIP="1",
    AKAS_COMPILE_WORKERS="4",
    AKAS_HTTP_BENCHMARK="1",
    AKAS_BENCHMARK_WARMUP="1",
    AKAS_BENCHMARK_REPEATS="2",
)
def zonos_backbone():
    """Apply the published backbone checks to the exact measured HIP phases."""
    import json
    import numpy as np
    import tensor
    from akas.artifacts.read import read_forward_set
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.workload import load
    from akas.models.zonos3 import Zonos3Mini, Zonos3MiniCheckpoint
    from tests.support.zonos3_reference import reference
    from tools.baselines.__main__ import model_definition
    from tools.baselines.speech import checked_file

    history = ROOT / "build/hip-zonos-comparison/history"
    short = os.environ.get("ZONOS_CODEC80") == "1"
    candidate = short or os.environ.get("ZONOS_F32") == "1"
    measured = load_record(history, os.environ.get("ZONOS_RUN", "20261219221816100537-84b4596f"))
    directory = history.parent / ("program-f32-backbone" if candidate else "program-final-extra")
    if short:
        directory = history.parent / "program-f32-codec80"
    preflight = candidate and not os.environ.get("ZONOS_RUN")
    hashes = {a["path"]: a["sha256"] for a in measured["artifacts"]}
    if not preflight and digest(directory / "speech.json") != hashes["speech.json"]:
        raise ValueError("ZONOS3 bundle differs from measurement")
    phases = read_forward_set(directory, "speech.json", schema="akas.speech-program.v1",
                              provider="hip")["backbone"]
    model_path, model = model_definition(ROOT / "benchmarks/models", "zonos3-mini")
    speech = model["runtime_options"]["llama"]["speech"]
    weight = checked_file(ROOT, model["weights"]["q8_0"])
    projector = checked_file(ROOT, speech["projector"])
    checkpoint = Zonos3MiniCheckpoint(weight["path"], projector["path"])
    if (weight["sha256"] != measured["metadata"]["checkpoint_sha256"]
            or projector["sha256"] != measured["metadata"]["projector"]["sha256"]):
        raise ValueError("ZONOS3 weights differ from measurement")
    meta = dict(runtime="akas", mode="tts", purpose="backbone-qualification",
                provider="hip", protocol="zonos3-backbone-reference-v1",
                model=model["model"], weight_format="q8_0", measured_run_id=None if preflight else measured["id"],
                program_sha256=digest(directory / "speech.json"),
                checkpoint_sha256=weight["sha256"], projector=projector, checks=[])
    recorder = Recorder(history, meta, kind="qualification",
                        change="Check HIP ZONOS3 backbone against FP64 and incremental decoding",
                        dependency_sources={"tensor": ROOT.parent / "tensor"})
    status = "failed"
    try:
        recorder.artifact(model_path, "model.json")
        recorder.artifact(Path(__file__), "qualification/runner.py")
        recorder.artifact(ROOT / "tests/support/zonos3_reference.py", "qualification/oracle.py")
        recorder.artifact(directory / "speech.json", "speech.json")
        if candidate:
            recorder.artifact(history.parent / "_fp32_projection.py", "qualification/projection.py")
        for entry in json.loads((directory / "speech.json").read_text())["phases"]["backbone"].values():
            path = entry["path"]
            if not preflight and digest(directory / path) != hashes[path]:
                raise ValueError(path)
            recorder.artifact(directory / path, path)
        with tensor.Device(provider="hip") as device, Zonos3Mini(
            checkpoint, directory, device, phases=phases
        ) as backbone:
            meta["device"] = dict(device.info)
            all_cases = (
                (workload, case)
                for workload in ("speech-language-voices-v1", "speech-demo-v1", "speech-english-v1")
                for case in load(workload)["utterances"]
            )
            for workload, case in all_cases:
                tokens = checkpoint.prompt_ids(case["text"])
                embeddings = np.stack([checkpoint.backbone.row("token_embd.weight", i) for i in tokens])
                expected = reference(checkpoint, embeddings)
                backbone.reset()
                chunked = np.concatenate([backbone.advance(embeddings[:-1]), backbone.advance(embeddings[-1:])])
                backbone.reset()
                stepped = np.concatenate([backbone.advance(row[None]) for row in embeddings])
                for kind, output, target in (("host", chunked, expected), ("incremental", stepped, chunked)):
                    diff = output - target
                    check = dict(workload=workload, case=case["id"], name=kind, tokens=tokens,
                                 bitwise=bool(np.array_equal(output, target.astype("float32"))),
                                 rms=float(np.sqrt(np.mean(diff**2))), max_abs=float(np.max(np.abs(diff))))
                    meta["checks"].append(check)
                    if not (check["rms"] <= 0.002 and check["max_abs"] <= 0.02):
                        raise ValueError(check)
        status = "passed"
    except BaseException as error:
        meta["error"] = str(error)
        raise
    finally:
        record = recorder.update(dict(schema="akas.benchmark.v1", metadata=meta, results=[]),
                                 final=True, status=status)
        print(record["id"], record["status"], len(meta["checks"]), flush=True)
    if record["status"] != "passed":
        raise RuntimeError(record["status"])


if "hip-zonos-comparison" in sys.argv[1:]:
    os.environ.update(base_env)
    zonos_backbone()

if "--speech-supplemental" in sys.argv:
    from akas.benchmarking.history import load_record

    for folder, model_name, program, web_id in (
        ("asr", "qwen3-asr", "program-complete", "20261120082046405078-5f4283a6"),
        ("voice", "voice-isolator-v1", "program-tuned-new", "20261120122942081991-13b47c57"),
    ):
        directory = ROOT / f"build/hip-{folder}-comparison"
        baseline = load_record(directory / "history", web_id)
        meta = baseline["metadata"]
        if baseline["status"] != "passed" or meta["provider"] != "webgpu":
            raise ValueError(web_id)
        subprocess.run([
            sys.executable, "-m", "tools.baselines", "akas", model_name,
            "--provider", "hip", "--bundle", str(directory / program),
            "--workload", meta["speech_workload"]["id"],
            "--reference-run", meta["reference"]["run_id"],
            "--history", str(directory / "history"), "--tensor-source", "../tensor",
            "--seconds", "1800",
        ], env=base_env, cwd=ROOT, check=True)

campaigns = [
    (
        'build/hip-lfm2-comparison/qualification-campaign.json',
        'build/hip-lfm2-comparison/history',
        'build/q/lfm2',
        'build/hip-lfm2-comparison/program-candidate-final',
        '20261219185403770189-dc034df6',
    ),
    (
        'build/hip-lfm3-comparison/qualification-campaign.json',
        'build/hip-lfm3-comparison/history',
        'build/q/lfm3',
        'build/hip-lfm3-comparison/program-thresh32k-tuned',
        '20261219192336612749-985c9195',
    ),
    (
        'build/hip-nanbeige-comparison/qualification-campaign.json',
        'build/hip-nanbeige-comparison/history',
        'build/q/nanbeige',
        'build/hip-nanbeige-comparison/program-decode16-q5q6-ffn11-merged',
        '20261220075346133576-2397524e',
    ),
]
def verify_measurement(history, bundle, measured_id):
    from akas.benchmarking.history import load_record
    from akas.benchmarking.provenance import digest
    from akas.optimization.coverage import check_program

    record = load_record(ROOT / history, measured_id)
    meta = record['metadata']
    if (record['status'] != 'passed' or meta['provider'] != 'hip'
            or meta['device']['name'] != 'AMD Radeon RX 6700 XT'):
        raise ValueError(f'Invalid Radeon HIP measurement: {measured_id}')
    measured = {a['sha256'] for a in record['artifacts'] if a['path'].endswith('/program.json')}
    if measured != {digest(ROOT / bundle / 'program.json')}:
        raise ValueError(f'Program differs from measured run {measured_id}')
    failures = check_program(ROOT / bundle)
    if failures:
        raise ValueError(failures)
    print('Verified program and search coverage:', measured_id, flush=True)


def compare_features(history, bundle, measured_id, web_id, web_bundle, model):
    """Replay full prefixes on both measured binaries without collecting timings."""
    import numpy as np
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.workload import prompt_digest
    from akas.optimization.evaluation import diagnostic, prompts
    from akas.tensor.device import provider_device

    os.environ.update(base_env)
    os.environ.pop("AKAS_SKIP_AUTOTUNE", None)
    os.environ["WGPU_BACKEND_TYPE"] = "Vulkan"
    history = ROOT / history
    web = load_record(history, web_id)
    hip = load_record(history, measured_id)
    checkpoint = Path(hip["metadata"]["checkpoint"])
    if digest(checkpoint) != web["metadata"]["checkpoint_sha256"] or (
        web["metadata"]["checkpoint_sha256"] != hip["metadata"]["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint mismatch")
    if (web["status"] != "passed" or web["metadata"]["provider"] != "webgpu"
            or [x["case"] for x in web["results"]] != [x["case"] for x in hip["results"]]
            or not web["results"]):
        raise ValueError("Invalid WebGPU comparator")
    meta = dict(purpose="cross-provider-diagnostics", protocol="full-prefix-features-v1",
                model=hip["metadata"]["model"], measured_run_id=measured_id,
                comparator_run_id=web_id, devices={}, checks=[])
    recorder = Recorder(history, meta, kind="qualification",
                        change="Compare prefill and two decode boundaries on measured Radeon programs",
                        dependency_sources={"tensor": ROOT.parent / "tensor"})
    status = "failed"
    try:
        recorder.artifact(Path(__file__), "qualification/runner.py")
        values = {}
        for provider, directory, run in (("webgpu", ROOT / "build" / web_bundle, web),
                                         ("hip", ROOT / bundle, hip)):
            if {a["sha256"] for a in run["artifacts"] if a["path"].endswith("/program.json")} != {
                digest(directory / "program.json")
            }:
                raise ValueError(f"Program differs from {run['id']}")
            with provider_device(provider) as device, model(
                checkpoint, directory, device, graphs=True, checkpoint_options={"tokenizer": False}
            ) as executor:
                meta["devices"][provider] = dict(device.info)
                if device.info["name"] != "AMD Radeon RX 6700 XT":
                    raise ValueError(device.info)
                for row in run["results"]:
                    batch, prefix = row["case"]["batch"], row["case"]["prompt"]
                    key = f"b{batch}-p{prefix}"
                    checksum = prompt_digest(prompts(executor.config.vocab, batch, prefix))
                    if row.get("prompt_sha256", checksum) != checksum:
                        raise ValueError(f"Different inputs for {key}")
                    sample = diagnostic(executor, {"chunk": 512}, batch, prefix, timeout=7200)
                    if not sample.size or len(sample) != 3:
                        raise ValueError(f"Missing model features: {key}")
                    values[provider + "-" + key] = sample
                    if provider == "hip":
                        expected = values["webgpu-" + key].astype("float64")
                        if expected.shape != sample.shape:
                            raise ValueError(key)
                        delta = np.linalg.norm(sample - expected)
                        error = float(delta / max(np.linalg.norm(expected), 1e-30))
                        meta["checks"].append(dict(case=key, relative_error=error,
                                                   prompt_sha256=checksum, passed=error <= 0.01))
                        print(key, error, flush=True)
            archive = recorder.directory / f"{provider}-features.npz"
            np.savez_compressed(archive, **{k: v for k, v in values.items() if k.startswith(provider)})
            recorder.artifact(archive, archive.name)
        if not all(c["passed"] for c in meta["checks"]):
            raise ValueError("Model features differ beyond optimizer tolerance")
        status = "passed"
    except BaseException as error:
        meta["error"] = str(error)
        raise
    finally:
        record = recorder.update(dict(schema="akas.benchmark.v1", metadata=meta, results=[]),
                                 final=True, status=status)
        print(record["id"], record["status"], flush=True)
    if record["status"] != "passed":
        raise RuntimeError(record["status"])


for spec, history, out, bundle, measured_id in campaigns:
    if sys.argv[1:] and Path(spec).parent.name not in sys.argv[1:]:
        continue
    env = base_env.copy()
    if not (ROOT / bundle / 'program.json').is_file():
        raise FileNotFoundError(bundle)
    if Path(spec).parent.name == 'hip-nanbeige-comparison':
        # The Nanbeige checkpoint's tokenizer.json uses Metaspace/ByteFallback
        # rules unsupported by the text service.  This workload sends token IDs,
        # so keep the canonical native qualification and skip only HTTP text
        # service validation rather than requiring a tokenizer it cannot use.
        env['AKAS_HTTP_BENCHMARK'] = '0'
    verify_measurement(history, bundle, measured_id)
    if "--features" in sys.argv:
        from akas.models.lfm2 import LFM2
        from akas.models.lfm3 import LFM3
        from akas.models.nanbeige import Nanbeige
        references = {
            "hip-lfm2-comparison": ("20261217222043520692-08c98a79", "hip-lfm2-comparison/webgpu-best-reconstructed", LFM2),
            "hip-lfm3-comparison": ("20261218072514586392-73bfc8d9", "lfm3-vulkan/long-final", LFM3),
            "hip-nanbeige-comparison": ("20261210105356539208-e0e27680", "nanbeige-final", Nanbeige),
        }
        compare_features(history, bundle, measured_id, *references[Path(spec).parent.name])
        continue
    env['AKAS_PRECOMPILED_PROGRAM'] = str((ROOT / bundle).resolve())
    print('+', spec, 'bundle', bundle, flush=True)
    subprocess.run(
        [
            sys.executable, '-m', 'tools.campaign',
            '--spec', spec,
            '--budget', '4h',
            '--slice', '4h',
            '--no-autotune',
            '--shape-timeout', '2h',
            '--history', history,
            '--out', out,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
print('DONE', flush=True)
