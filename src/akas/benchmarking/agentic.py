"""Closed-loop SWE-bench replay over the production streaming HTTP API."""

import asyncio
from collections import Counter
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from akas.benchmarking.provenance import digest
from akas.benchmarking.traces import load_sessions
from akas.benchmarking.workload import prompt_digest
from akas.cache.manager import CacheConfig
from akas.checkpoints.identity import checkpoint_digest


async def _turn(client, prompt, count):
    body = dict(
        input_ids=prompt,
        stream=True,
        return_text=False,
        sampling_params=dict(max_new_tokens=count, temperature=0, ignore_eos=True),
    )
    start = perf_counter()
    first, output, meta, done = None, [], {}, False
    async with client.post("/generate", json=body) as response:
        if response.status != 200:
            raise RuntimeError(
                f"generation returned {response.status}: {await response.text()}"
            )
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if event.get("error"):
                raise RuntimeError(event["error"])
            current = event["output_ids"]
            if (
                current[: len(output)] != output
                or not len(output) < len(current) <= count
                or meta.get("finish_reason")
            ):
                raise ValueError("invalid cumulative token stream")
            last = perf_counter()
            if first is None:
                first = last
            output, meta = current, event["meta_info"]
    elapsed = perf_counter() - start
    if (
        not done
        or len(output) != count
        or meta["completion_tokens"] != count
        or meta["prompt_tokens"] != len(prompt)
        or not 0 <= meta["cached_tokens"] <= len(prompt)
        or (meta.get("finish_reason") or {}).get("type") != "length"
    ):
        raise ValueError("trace completion or prompt accounting mismatch")
    return dict(
        prompt_tokens=len(prompt),
        completion_tokens=count,
        decode_tokens=count - 1,
        cached_tokens=meta["cached_tokens"],
        prompt_tokens_computed=len(prompt) - meta["cached_tokens"],
        cache_tier=meta["cache_tier"],
        restored_bytes=meta["restored_bytes"],
        queue_seconds=meta["queue_seconds"],
        admission_seconds=meta["admission_seconds"],
        ttft_seconds=first - start,
        last_token_at=last,
        total_seconds=elapsed,
        output_sha256=prompt_digest([output]),
    )


async def replay(client, sessions, *, gaps=False, progress=False):
    """Each user awaits its own completion, never an unrelated user's turn."""
    results = {}
    total = sum(len(s["turns"]) for s in sessions)

    async def user(session):
        prompt = []
        last = start
        for turn, row in enumerate(session["turns"]):
            # The recorded next input includes the actual assistant/tool history.
            # It may rewrite earlier messages. Never relabel generated KV as trace KV.
            prompt = prompt[: row["keep"]] + row["append"]
            # pre_gap starts at the last streamed token, not [DONE] or the
            # end of client-side hashing and next-input reconstruction.
            if gaps and (delay := last + row["pre_gap"] - perf_counter()) > 0:
                await asyncio.sleep(delay)
            submitted = perf_counter() - start
            result = await _turn(client, prompt, row["output_length"])
            previous, last = last, result.pop("last_token_at")
            result.update(
                session_id=session["session_id"],
                trace_index=session["index"],
                turn=turn,
                trace_shared_tokens=row["keep"],
                shared_tokens_recomputed=max(0, row["keep"] - result["cached_tokens"]),
                trace_gap=row["pre_gap"],
                observed_gap_seconds=submitted - (previous - start) if turn else None,
                last_token_seconds=last - start,
                submitted_seconds=submitted,
                prompt_sha256=prompt_digest([prompt]),
            )
            results[f"user{session['index']:04d}-turn{turn:03d}"] = result
            completed = len(results)
            if progress and (completed in (1, total) or completed % 10 == 0):
                print(
                    f"Replay: {completed}/{total} turns complete",
                    file=sys.stderr,
                    flush=True,
                )

    start = perf_counter()
    async with asyncio.TaskGroup() as tasks:
        for session in sessions:
            tasks.create_task(user(session))
    elapsed = perf_counter() - start
    rows = list(results.values())
    totals = {
        k: sum(row[k] for row in rows)
        for k in (
            "prompt_tokens",
            "completion_tokens",
            "decode_tokens",
            "cached_tokens",
            "prompt_tokens_computed",
            "restored_bytes",
            "trace_shared_tokens",
            "shared_tokens_recomputed",
        )
    }
    summary = dict(
        users=len(sessions),
        requests=len(rows),
        wall_seconds=elapsed,
        **totals,
        hits_by_tier=dict(Counter(r["cache_tier"] or "miss" for r in rows)),
        cached_fraction=totals["cached_tokens"] / totals["prompt_tokens"],
    )
    for key in ("queue_seconds", "admission_seconds", "ttft_seconds", "total_seconds"):
        summary[key] = {
            f"p{q}": float(np.percentile([r[key] for r in rows], q))
            for q in (50, 95, 99)
        }
    return summary, dict(sorted(results.items()))


async def _local(factory, sessions, gaps, *, progress=False):
    from aiohttp import ClientSession, ClientTimeout, TCPConnector, web
    from akas.serving.http import create_app

    runner = web.AppRunner(
        create_app(factory), handler_cancellation=True, access_log=None
    )
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        # aiohttp's default 100-connection cap would serialize 28 users.
        async with ClientSession(
            url,
            connector=TCPConnector(limit=len(sessions)),
            timeout=ClientTimeout(total=1800),
            read_bufsize=2**20,
        ) as client:
            async with client.get("/server_info") as response:
                response.raise_for_status()
                info = await response.json()
            for session in sessions:
                for row in session["turns"]:
                    if (
                        row["keep"] + len(row["append"]) + row["output_length"]
                        > info["context"]
                        or max(row["append"], default=0) >= info["vocab"]
                    ):
                        raise ValueError(
                            f"trace exceeds program limits: {session['session_id']}"
                        )
            if progress:
                print(
                    f"Engine ready: {len(sessions)} users, {info['capacity']} slots",
                    file=sys.stderr,
                    flush=True,
                )
            summary, results = await replay(
                client, sessions, gaps=gaps, progress=progress
            )
            async with client.get("/server_info") as response:
                response.raise_for_status()
                info = await response.json()
            stats = info["stats"]
            if (
                stats["completed"] != summary["requests"]
                or stats["tokens"] != summary["completion_tokens"]
                or stats["decode_rows"] != summary["decode_tokens"]
                or stats["prefill_tokens"] != summary["prompt_tokens_computed"]
                or stats["cancelled"]
                or info["cache_stats"]["avoided_prefill_tokens"]
                != summary["cached_tokens"]
                or info["cache_stats"]["restored_bytes"] != summary["restored_bytes"]
            ):
                raise ValueError("server counters disagree with trace replay")
            summary.update(
                capacity=info["capacity"],
                max_active=stats["max_active"],
                cache_stats=info["cache_stats"],
                cache_bytes=info["cache_bytes"],
            )
            return summary, results, info
    finally:
        await runner.cleanup()


def measure(args, workload):
    from akas.serving.http import service

    if args.trace is None or args.users is None or args.history is None:
        raise ValueError("trace replay requires --trace, --users and history")
    if args.max_tokens is not None or args.prompt_tokens or args.context is not None:
        raise ValueError("trace request lengths are frozen")
    if digest(Path(args.checkpoint) / "tokenizer.json") != workload["tokenizer_sha256"]:
        raise ValueError("program tokenizer differs from frozen trace")
    sessions = load_sessions(args.trace, workload, args.users, smoke=args.smoke)
    scheduler = dict(
        prefill_chunk=workload["chunk"],
        prefill_requests=args.users,
        prefill_priority=False,
    )
    if args.ssd_path is not None:
        args.ssd_path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.ssd_path, prefix="akas-replay-") as directory:
        config = CacheConfig(
            **args.cache_options,
            ram_bytes=args.ram_bytes,
            ssd_bytes=args.ssd_bytes,
            ssd_path=directory if args.ssd_bytes else None,
        )
        factory = partial(
            service,
            definition=args.definition,
            checkpoint=args.checkpoint,
            bundle=args.bundle,
            device=args.device,
            provider=args.provider,
            config=args.config,
            scheduler=scheduler,
            cache=config,
        )
        summary, results, info = asyncio.run(
            _local(factory, sessions, args.trace_gaps, progress=True)
        )
    return dict(
        runtime="akas",
        protocol=workload["protocol"],
        workload=workload,
        purpose="diagnostic",
        timing=workload["timing"],
        smoke=args.smoke,
        trace_gaps=args.trace_gaps,
        trace_indices=[s["index"] for s in sessions],
        summary=summary,
        scheduler=scheduler,
        cache=dict(
            asdict(config), ssd_path=str(args.ssd_path) if args.ssd_path else None
        ),
        definition=args.definition.__module__ + ":" + args.definition.__name__,
        checkpoint_sha256=checkpoint_digest(args.checkpoint),
        checkpoint=str(args.checkpoint.resolve()),
        config=args.config,
        bundle=str(args.bundle.resolve()),
        program_sha256=digest(args.bundle / "program.json"),
        provider=args.provider,
        device=dict(ordinal=args.device),
        kv_dtype=info.get("kv_dtype"),
        server=info,
    ), results
