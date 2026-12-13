"""Exercise fixed session selection, real HTTP decode and trace-history replacement."""

import asyncio
from contextlib import contextmanager
import json

import pytest

from akas import Engine, EngineConfig
from akas.benchmarking.agentic import _local
from akas.benchmarking.provenance import digest
from akas.benchmarking.traces import load_sessions
from akas.benchmarking.workload import load, prompt_digest
from akas.cache import CacheConfig
from akas.serving import Service
from test_prefix_cache import FakeExecutor


def test_frozen_cohorts_and_trace_integrity(tmp_path):
    manifest = load("cache-swebench-v1")
    assert manifest["users"] == [1, 4, 32, 128]
    assert len(set(manifest["indices"])) == 128
    path = tmp_path / "sessions.jsonl"
    rows = [
        dict(
            index=i,
            session_id=f"swebench__{i}",
            peak=2,
            turns=[dict(keep=0, append=[1, 2], output_length=1, pre_gap=0)],
        )
        for i in manifest["indices"]
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    workload = dict(manifest, min_peak=1, trace_sha256=digest(path))
    for users in workload["users"]:
        assert load_sessions(path, workload, users) == rows[:users]
    with pytest.raises(ValueError, match="concurrency"):
        load_sessions(path, workload, 32, smoke=True)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        load_sessions(path, workload, 1)


@pytest.mark.parametrize("users", [1, 4])
def test_replay_replaces_generated_history_and_reuses_only_committed_prefixes(users):
    @contextmanager
    def factory():
        with Engine(
            FakeExecutor(capacity=2),
            config=EngineConfig(prefill_chunk=2),
            cache=CacheConfig(gpu_slots=0),
        ) as engine:
            yield Service(engine, eos=1)

    sessions = [
        dict(
            index=i,
            session_id=f"swebench__{i}",
            turns=[
                dict(keep=0, append=[i, 2, 3], output_length=5, pre_gap=0),
                dict(keep=3, append=[8, 9], output_length=1, pre_gap=0.02),
                dict(keep=3, append=[6, 7], output_length=3, pre_gap=0),
            ],
        )
        for i in range(users)
    ]
    summary, results, info = asyncio.run(_local(factory, sessions, users == 4))
    assert summary["requests"] == 3 * users
    assert summary["decode_tokens"] == 6 * users
    assert summary["hits_by_tier"] == dict(miss=users, ram=2 * users)
    assert info["stats"]["prefill_tokens"] == 7 * users
    for i in range(users):
        if users == 4:
            assert results[f"user{i:04d}-turn001"]["observed_gap_seconds"] >= 0.019
        last = results[f"user{i:04d}-turn002"]
        prompt = [i, 2, 3, 6, 7]
        assert last["prompt_sha256"] == prompt_digest([prompt])
        assert last["cached_tokens"] == 3
        with Engine(FakeExecutor()) as cold:
            request = cold.submit(prompt, max_tokens=3)
            while cold.step():
                pass
            assert last["output_sha256"] == prompt_digest([request.output])
