import json
import os
from time import perf_counter

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams, __version__
from vllm.sampling_params import RequestOutputKind
import torch
from akas.benchmarking.workload import prompt_digest, synthetic_prompts

def emit(**data):
    print("NATIVE " + json.dumps(data), flush=True)

batch_limit = int(os.environ.get("NATIVE_TOKEN_BUDGET", "4096"))
utilization = float(os.environ.get("NATIVE_GPU_UTILIZATION", ".93"))
async_scheduling = os.environ.get("NATIVE_ASYNC_SCHEDULING") == "1"
llm = LLM(
    model="build/checkpoints/inkling-2-mini", dtype="bfloat16", max_model_len=2176,
    max_num_seqs=256, max_num_batched_tokens=batch_limit,
    gpu_memory_utilization=utilization, disable_log_stats=True,
    enable_prefix_caching=False, seed=17, kv_cache_dtype="auto",
    limit_mm_per_prompt={"image": 0}, skip_tokenizer_init=False, async_scheduling=async_scheduling,
    compilation_config=dict(cudagraph_capture_sizes=[1, 4, 16, 64, 256]),
)
engine = llm.llm_engine
scheduler = engine.engine_core.engine_core.scheduler
params = SamplingParams(
    temperature=0, max_tokens=128, ignore_eos=True, detokenize=False,
    output_kind=RequestOutputKind.FINAL_ONLY,
)
schedule = scheduler.schedule
update_from_output = scheduler.update_from_output
retired = set()
stage = None
scheduled_counts = []

def phase_schedule(*args, **kwargs):
    if stage == "prefill":
        for req in scheduler.running:
            if req.num_computed_tokens >= req.num_prompt_tokens:
                req.next_decode_eligible_step = scheduler.current_step + 2
    elif stage == "decode":
        for req in scheduler.running:
            req.next_decode_eligible_step = 0
    choice = schedule(*args, **kwargs)
    if stage is not None:
        scheduled_counts.append((dict(choice.num_scheduled_tokens), bool(choice.preempted_req_ids)))
    return choice

def reclaim_after_prefill(scheduler_output, model_output):
    result = update_from_output(scheduler_output, model_output)
    if stage in ("prefill", "decode"):
        for request_id in scheduler_output.num_scheduled_tokens:
            req = scheduler.requests.get(request_id)
            if req is None or request_id in retired:
                continue
            processed = req.num_computed_tokens - req.num_in_flight_tokens
            if processed >= req.num_prompt_tokens:
                scheduler.kv_cache_manager.remove_skipped_blocks(
                    request_id, processed, num_prompt_tokens=req.num_prompt_tokens
                )
                retired.add(request_id)
    return result

scheduler.schedule = phase_schedule
scheduler.update_from_output = reclaim_after_prefill
emit(version=__version__, token_budget=batch_limit, gpu_memory_utilization=utilization,
     async_scheduling=async_scheduling, retire_finished_prefill=True)
for batch in map(int, os.environ.get("NATIVE_WIDTHS", "1,4,16,64,256").split(",")):
    prompts = synthetic_prompts(200058, batch, 2048)
    for rep in range(4):
        for index, prompt in enumerate(prompts):
            engine.add_request(str(index), dict(prompt_token_ids=prompt), params)
        torch.cuda.synchronize()
        stage = "prefill"
        retired.clear()
        counts = {}
        problem = None
        start = perf_counter()
        while sum(counts.values()) < batch * 2048:
            scheduled_counts.clear()
            output = engine.step()
            if len(scheduled_counts) != 1:
                raise RuntimeError(f"expected 1 schedule, got {scheduled_counts}")
            scheduled, preempted = scheduled_counts[0]
            if not scheduled or preempted:
                problem = ("prefill preemption" if preempted else
                           "KV admission stalled before full residency")
                break
            for request, tokens in scheduled.items():
                counts[request] = counts.get(request, 0) + tokens
                assert counts[request] <= 2048
            assert not output
        torch.cuda.synchronize()
        middle = perf_counter()
        prefill_state = {r.request_id:r.num_computed_tokens for r in scheduler.running}
        if problem is None and (len(prefill_state) != batch or set(prefill_state.values()) != {2048}):
            problem = "some prefilled requests did not remain resident"
        if problem is not None:
            emit(batch=batch, problem=problem, fully_prefilled=sum(n == 2048 for n in counts.values()),
                 resident_requests=len(prefill_state))
            stage = None
            engine.abort_request([str(index) for index in range(batch)])
            break
        stage = "decode"
        decode_steps = 0
        finished = []
        for step in range(136):
            scheduled_counts.clear()
            output = engine.step()
            assert len(scheduled_counts) <= 1
            if scheduled_counts:
                scheduled, preempted = scheduled_counts[0]
                if preempted or (scheduled and (len(scheduled) != batch or set(scheduled.values()) != {1})):
                    problem = "full-residency decode could not be maintained"
                    break
                if scheduled:
                    decode_steps += 1
            finished.extend(output)
            if len(finished) == batch:
                break
        assert problem or decode_steps == 127
        output = finished
        torch.cuda.synchronize()
        end = perf_counter()
        stage = None
        if problem is not None:
            emit(batch=batch, problem=problem, step=step, resident_requests=len(scheduled))
            engine.abort_request([str(index) for index in range(batch)])
            break
        assert len(output) == batch
        assert all(len(row.outputs[0].token_ids) == 128 for row in output)
        emit(batch=batch, repetition=rep, prompt_digest=prompt_digest(prompts),
             prefill_seconds=middle-start, decode_seconds=end-middle,
             decode_steps=decode_steps, retired=len(retired))
