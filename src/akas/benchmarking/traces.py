"""Prepare and verify frozen, delta-encoded SWE-bench conversations."""

from functools import lru_cache
import hashlib
from itertools import groupby
import json
from math import isfinite
from pathlib import Path

from akas.benchmarking.provenance import digest


def _json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _rows(directory, workload):
    import pyarrow.parquet as pq

    for shard in workload["shards"]:
        path = Path(directory) / shard["file"]
        if digest(path) != shard["sha256"]:
            raise ValueError(f"trace shard checksum mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()


def _encoder(path, workload):
    from tokenizers import Tokenizer

    if digest(path) != workload["tokenizer_sha256"]:
        raise ValueError("trace tokenizer checksum mismatch")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    @lru_cache(maxsize=512)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def prompt(messages):
        ids = encode("<|startoftext|>").copy()
        for message in messages:
            extra = {
                k: v
                for k, v in message.items()
                if k not in ("role", "content") and v is not None
            }
            content = message["content"] or ""
            if extra:
                content += "\n" + _json(extra)
            ids.extend(encode(f"<|im_start|>{message['role']}\n{content}<|im_end|>\n"))
        ids.extend(encode("<|im_start|>assistant\n"))
        return ids

    return prompt


def _sessions(rows, encode, wanted):
    # A session may straddle two parquet files. Preserve physical row order.
    seen = set()
    for index, (name, group) in enumerate(groupby(rows, lambda r: r["session_id"])):
        if not name.startswith("swebench__"):
            continue
        if name in seen:
            raise ValueError("non-contiguous session in trace")
        seen.add(name)
        if index not in wanted:
            continue
        previous, turns, peak = [], [], 0
        for row in group:
            ids = encode(row["input"])
            peak = max(peak, len(ids))
            common = next(
                (i for i, (a, b) in enumerate(zip(previous, ids)) if a != b),
                min(len(previous), len(ids)),
            )
            turns.append(
                dict(
                    keep=common,
                    append=ids[common:],
                    output_length=row["output_length"],
                    pre_gap=row["pre_gap"],
                )
            )
            previous = ids
        yield dict(index=index, session_id=name, peak=peak, turns=turns)


def prepare(directory, tokenizer, workload, output):
    """Recreate the pinned cohort; never sample, crop or execute trace contents."""
    encode = _encoder(tokenizer, workload)
    wanted = workload["indices"]
    sessions = {
        s["index"]: s
        for s in _sessions(_rows(directory, workload), encode, set(wanted))
    }
    raw = "".join(_json(sessions[i]) + "\n" for i in wanted).encode()
    if hashlib.sha256(raw).hexdigest() != workload["trace_sha256"]:
        raise ValueError("prepared trace differs from the frozen workload")
    Path(output).write_bytes(raw)


def load_sessions(path, workload, users, *, smoke=False, midpoint_turns=None):
    if midpoint_turns is not None and (
        smoke or type(midpoint_turns) is not int or midpoint_turns < 1
    ):
        raise ValueError("midpoint replay needs a positive count without smoke")
    if users not in workload["users"] or (
        smoke and users not in workload["smoke_users"]
    ):
        raise ValueError("unsupported replay concurrency")
    if digest(path) != workload["trace_sha256"]:
        raise ValueError("trace checksum mismatch")
    sessions = []
    with Path(path).open(encoding="utf-8") as stream:
        for expected in workload["indices"][:users]:
            session = json.loads(next(stream))
            if session["index"] != expected or not session["session_id"].startswith(
                "swebench__"
            ):
                raise ValueError("unexpected trace session")
            length, peak = 0, 0
            for row in session["turns"]:
                if (
                    type(row["keep"]) is not int
                    or not 0 <= row["keep"] <= length
                    or type(row["output_length"]) is not int
                    or row["output_length"] < 1
                    or not isfinite(row["pre_gap"])
                    or row["pre_gap"] < 0
                    or any(type(i) is not int or i < 0 for i in row["append"])
                ):
                    raise ValueError("invalid trace turn")
                length = row["keep"] + len(row["append"])
                if not length:
                    raise ValueError("empty trace prompt")
                peak = max(peak, length)
            if (
                not workload["min_peak"] <= peak <= workload["max_peak"]
                or peak != session["peak"]
            ):
                raise ValueError("invalid trace context")
            if smoke:
                session["turns"] = session["turns"][: workload["smoke_turns"]]
            if midpoint_turns is not None:
                turns = session["turns"]
                start = len(turns) // 2
                if start + midpoint_turns > len(turns):
                    raise ValueError("midpoint window exceeds a frozen session")
                # Reconstruct the actual recorded input, including any rewrites.
                prompt = []
                for row in turns[: start + 1]:
                    prompt = prompt[: row["keep"]] + row["append"]
                session["first_turn"] = start
                session["turns"] = turns[start : start + midpoint_turns]
                session["turns"][0] = dict(
                    turns[start], keep=0, append=prompt, pre_gap=0
                )
            sessions.append(session)
    if len(sessions) != users or len({s["index"] for s in sessions}) != users:
        raise ValueError("incomplete or duplicate cohort")
    return sessions
