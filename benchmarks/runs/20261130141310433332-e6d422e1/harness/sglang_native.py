import functools
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from akas.benchmarking.workload import prompt_digest, synthetic_prompts
from sglang.srt.managers.scheduler import Scheduler

file = Path(os.environ.get("NATIVE_SGLANG_TRACE", "build/inkling-2-mini/native-pp2048-tg128/sglang.jsonl"))
old_run_batch = Scheduler.run_batch
old_batch_result = Scheduler.process_batch_result
current = {}

def emit(**data):
    with file.open("a") as out:
        out.write(json.dumps(data) + "\n")

@functools.wraps(old_run_batch)
def native_run_batch(self, batch, *args, **kwargs):
    if not batch.reqs or not isinstance(batch.reqs[0].rid, str):
        return old_run_batch(self, batch, *args, **kwargs)
    rid = batch.reqs[0].rid.split(":")
    if len(rid) != 4 or rid[0] != "native":
        return old_run_batch(self, batch, *args, **kwargs)
    width, rep = map(int, rid[1:3])
    case = (width, rep)
    if current.get("case") != case:
        torch.cuda.synchronize()
        current.clear()
        current.update(case=case, start=perf_counter(), prompt_tokens=0, decode_steps=0)
    if current.get("invalid") or current.get("done"):
        return old_run_batch(self, batch, *args, **kwargs)
    if batch.forward_mode.is_extend() and "middle" not in current:
        current["prompt_tokens"] += batch.extend_num_tokens
    elif batch.forward_mode.is_decode():
        if "middle" not in current:
            torch.cuda.synchronize()
            current["middle"] = perf_counter()
        width_ok = len(batch.reqs) == width
        prompt_ok = current["prompt_tokens"] == width * 2048
        if not width_ok or not prompt_ok:
            current["invalid"] = True
            emit(batch=width, repetition=rep, problem="decode before full residency",
                 resident_requests=len(batch.reqs), prefill_tokens=current["prompt_tokens"])
        else:
            current["decode_steps"] += 1
    else:
        current["invalid"] = True
        emit(batch=width, repetition=rep, problem="invalid phase ordering", mode=str(batch.forward_mode))
    result = old_run_batch(self, batch, *args, **kwargs)
    if not current.get("invalid") and current["decode_steps"] == 127:
        torch.cuda.synchronize()
        end = perf_counter()
        emit(batch=width, repetition=rep, prefill_seconds=current["middle"] - current["start"],
             decode_seconds=end - current["middle"], decode_steps=current["decode_steps"])
        current["done"] = True
    return result

Scheduler.run_batch = native_run_batch

if os.environ.get("NATIVE_PREFILL_SWA_RETIRE") == "1":
    from sglang.srt.mem_cache.allocation import retire_window

    @functools.wraps(old_batch_result)
    def retire_finished_prefill(self, batch, result):
        value = old_batch_result(self, batch, result)
        if (
            batch.forward_mode.is_extend()
            and not batch.decoding_reqs
            and self.tree_cache.supports_swa()
            and not self.tree_cache.supports_prefix_sharing()
        ):
            allocator = self.tree_cache.token_to_kv_pool_allocator
            allocator.free_group_begin()
            try:
                for req in batch.reqs:
                    if (
                        isinstance(req.rid, str)
                        and req.rid.startswith("native:")
                        and req.kv.holds_kv
                        and req.decode_batch_idx == 0
                        and len(req.output_ids) == 1
                    ):
                        retire_window(req, req.seqlen - 1, self.tree_cache)
            finally:
                allocator.free_group_end()
        return value

    Scheduler.process_batch_result = retire_finished_prefill

def main():
    import sglang
    chunk = int(os.environ.get("NATIVE_TOKEN_BUDGET", "8192"))
    settings = dict(
        model_path="build/checkpoints/inkling-2-mini", dtype="bfloat16", context_length=2184,
        max_running_requests=64, chunked_prefill_size=chunk, max_prefill_tokens=8192,
        mem_fraction_static=.88, swa_full_tokens_ratio=.5, enable_metrics=False, disable_radix_cache=True,
        random_seed=17, kv_cache_dtype="auto", enable_multimodal=False,
        cuda_graph_backend_prefill="disabled", cuda_graph_bs_decode=[1, 4, 16, 64],
        skip_tokenizer_init=True, enable_mixed_chunk=False, log_level="info",
    )
    emit(version=sglang.__version__, settings=settings,
         retire_finished_prefill=os.environ.get("NATIVE_PREFILL_SWA_RETIRE") == "1")
    engine = sglang.Engine(**settings)
    try:
        for batch in map(int, os.environ.get("NATIVE_WIDTHS", "1,4,16,64").split(",")):
            prompts = synthetic_prompts(200058, batch, 2048)
            for rep in range(4):
                outputs = engine.generate(
                    input_ids=prompts, rid=[f"native:{batch}:{rep}:{i}" for i in range(batch)],
                    sampling_params=dict(temperature=0, max_new_tokens=128, ignore_eos=True),
                )
                assert len(outputs) == batch
                assert all(len(row["output_ids"]) == 128 for row in outputs)
                assert all(row["meta_info"]["cached_tokens"] == 0 for row in outputs)
                emit(batch=batch, repetition=rep, prompt_digest=prompt_digest(prompts), verified_output=True)
    finally:
        engine.shutdown()

if __name__ == "__main__":
    main()
