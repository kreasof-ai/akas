"""llama.cpp localhost-server preflight using the common worker protocol."""

import json
import subprocess
import time
import urllib.request
from tools.baselines.common import main, measurements, synthetic_prompts


async def _stream(prompt, payload, *, session):
    """Validate llama-server's native completion SSE token IDs and counters."""
    tokens = []
    async with session.post(
        "http://127.0.0.1:8817/completion",
        json={
            **payload,
            "prompt": prompt,
            "stream": True,
            "response_fields": [
                "stop",
                "tokens",
                "tokens_evaluated",
                "tokens_predicted",
                "timings",
            ],
        },
    ) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise ValueError(f"llama.cpp completion failed: {event['error']}")
            if event["stop"]:
                timings = event["timings"]
                if (
                    event["tokens_evaluated"] != len(prompt)
                    or timings["prompt_n"] != len(prompt)
                    or timings["cache_n"] != 0
                    or event["tokens_predicted"] != payload["n_predict"]
                ):
                    raise ValueError(
                        "llama.cpp did not evaluate the full uncached request"
                    )
                yield tokens, {"cached_tokens": 0, "server_timings": timings}
                return
            tokens.extend(event["tokens"])
            if len(tokens) != event["tokens_predicted"]:
                raise ValueError("llama.cpp omitted IDs from the token stream")
            yield tokens, {}
    raise ValueError("llama.cpp closed the token stream before its final event")


async def _stream_invoke(prompts, payload, timeout):
    import aiohttp

    from akas.benchmarking.streaming import stream_burst

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout)
    ) as session:

        def generate(_index, prompt):
            return _stream(prompt, payload, session=session)

        return await stream_burst(prompts, generate, payload["n_predict"])


def run(config):
    capacity = max(b for b, _ in config["shapes"])
    context = max(p for _, p in config["shapes"]) + config["output_tokens"]
    options = config.get("runtime_options", {})
    ubatch = options.get("ubatch_size", 512)
    if type(ubatch) is not int or not 1 <= ubatch <= 2048:
        raise ValueError("llama.cpp microbatch size must be between 1 and 2048")
    cache_types = {}
    for option, flag in (("cache_type_k", "-ctk"), ("cache_type_v", "-ctv")):
        value = options.get(option)
        if value is not None:
            if value not in ("f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"):
                raise ValueError("unsupported llama.cpp KV cache type")
            cache_types[flag] = value
    command = [
        config["binary"],
        "-m",
        config["checkpoint"],
        "-ngl",
        "99",
        "--device",
        "CUDA0" if config["provider"] == "cuda" else "Vulkan0",
        "-c",
        str(context * capacity),
        "-np",
        str(capacity),
        "-b",
        "2048",
        "-ub",
        str(ubatch),
        "-t",
        "2",
        "-fa",
        "on",
        # The workload starts from empty prefixes. Retained prompt copies and
        # recurrent-state checkpoints otherwise consume host RAM across bursts.
        "--cache-ram",
        "0",
        "--ctx-checkpoints",
        "0",
        "--no-cache-idle-slots",
        "--host",
        "127.0.0.1",
        "--port",
        "8817",
        "--no-webui",
    ]
    for flag, value in cache_types.items():
        command.extend([flag, value])
    if config.get("streaming"):
        command.extend(["--fit", "off"])
        if config["provider"] == "cuda":
            command.extend(["--override-tensor", r"^token_embd\.weight$=CUDA0"])
    if "load_mode" in options:
        command.extend(["--load-mode", options["load_mode"]])
    draft = options.get("draft_checkpoint")
    if draft is not None:
        spec_type = options.get("spec_type", "draft-dspark")
        draft_tokens = options.get("spec_draft_n_max", 5)
        if spec_type not in ("draft-dspark", "draft-dflash", "draft-dflash2"):
            raise ValueError("unsupported llama.cpp draft architecture")
        if type(draft_tokens) is not int or not 1 <= draft_tokens <= 16:
            raise ValueError("llama.cpp draft token count must be between 1 and 16")
        command.extend(
            [
                "-md",
                str(draft),
                "--spec-type",
                spec_type,
                "--spec-draft-n-max",
                str(draft_tokens),
            ]
        )
    report = dict(
        runtime="llama.cpp",
        command=command,
        revision=config["runtime_revision"],
        cases=[],
    )
    listing = subprocess.check_output(
        [config["binary"], "--list-devices"],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    selected = "CUDA0:" if config["provider"] == "cuda" else "Vulkan0:"
    if not any(
        selected in line and config["device_name"] in line
        for line in listing.splitlines()
    ):
        raise RuntimeError(
            "requested NVIDIA GPU is absent from the baseline device list: " + listing
        )
    report["device_listing"] = listing
    process = None

    def request(path, data=None):
        req = urllib.request.Request(
            "http://127.0.0.1:8817" + path,
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.load(response)

    try:
        process = subprocess.Popen(
            command, stdout=None, stderr=None, start_new_session=False
        )
        startup_seconds = config.get("deadline_seconds", 120)
        until = time.monotonic() + startup_seconds
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited: {process.returncode}")
            try:
                if request("/health").get("status") == "ok":
                    break
            except Exception:
                if time.monotonic() > until:
                    raise TimeoutError(f"server startup exceeded {startup_seconds}s")
                time.sleep(0.25)
        from concurrent.futures import ThreadPoolExecutor

        def invoke(batch, prefix):
            prompts = synthetic_prompts(config["vocab"], batch, prefix)
            payload = dict(
                prompt=None,
                n_predict=config["output_tokens"],
                temperature=0,
                repeat_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                seed=17,
                ignore_eos=True,
                cache_prompt=False,
                return_tokens=True,
            )
            if config.get("streaming"):
                import asyncio

                return asyncio.run(_stream_invoke(prompts, payload, startup_seconds))
            with ThreadPoolExecutor(max_workers=batch) as executor:
                outputs = list(
                    executor.map(
                        lambda ids: request("/completion", {**payload, "prompt": ids}),
                        prompts,
                    )
                )
            if any(o["tokens_predicted"] != config["output_tokens"] for o in outputs):
                raise ValueError("llama.cpp returned the wrong output count")
            timings = [o["timings"] for o in outputs]
            # llama.cpp exposes server eval phases, not client TTFT. Keep that
            # protocol distinct from request timestamp metrics in other runtimes.
            return [o["tokens"] for o in outputs], dict(
                responses=outputs,
                phase_protocol="llama-server-eval-v1",
                prefill_tokens_per_second=batch
                * prefix
                / max(t["prompt_ms"] / 1000 for t in timings),
                decode_tokens_per_second=batch
                * (config["output_tokens"] - 1)
                / max(t["predicted_ms"] / 1000 for t in timings),
            )

        measurements(config, invoke, report)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return report


if __name__ == "__main__":
    main(run)
