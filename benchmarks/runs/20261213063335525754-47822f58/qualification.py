"""Untimed qualification against uninterrupted forwards on the same program."""
from pathlib import Path
import hashlib
import tempfile
import traceback
import tensor
from akas.benchmarking.history import Recorder
from akas.benchmarking.workload import load, synthetic_prompts
from akas.cache import CacheConfig, StateLayout
from akas.models.lfm2.model import LFM2MoE
from akas.requests import Request
from akas.scheduling.scheduler import Scheduler

bundle=Path("build/lfm25-sealkv-staged")
weights=Path("build/checkpoints/lfm2.5-24b-a2b-fp8")
w=load("cache-prefix-branch-v1")
chunk=w["chunk"]
common=w["common_tokens"]
boundary=common//chunk*chunk
meta=dict(protocol=w["id"],workload=w,provider="cuda",runtime="akas",checks=[],storage=[])
rec=Recorder("build/branch-history",meta,dependency_sources={"tensor":Path("../tensor")},
             kind="diagnostic",change="Branch from shared immutable SealKV intervals with independent recurrent and physical ring snapshots")
rec.artifact(__file__,"qualification.py")
print("RUN",rec.id,flush=True)

def snapshot(model,layout,slots):
    return [{k:hashlib.sha256(d).hexdigest() for k,d in model.export_state(slot,layout).items()} for slot in slots]

def validate(model,batch):
    model.batches.load_states()
    layout=StateLayout.from_executor(model)
    original=synthetic_prompts(model.config.vocab,batch,w["prompt_tokens"])
    branch=[p[:common]+[(v+1)%model.config.vocab for v in p[common:common+w["branch_tokens"]]] for p in original]
    suffixes=[p[boundary:] for p in branch]
    slots=[model.admit() for _ in branch]
    def run(slots,prompts):
        for start in range(0,len(prompts[0]),chunk):
            predictions=model.prefill(slots,[p[start:start+chunk] for p in prompts],chunk=chunk)
        return predictions
    first=run(slots,[p[:boundary] for p in branch])
    before=snapshot(model,layout,slots)
    expected=run(slots,suffixes)
    after=snapshot(model,layout,slots)
    decoded=model.decode(slots,expected)
    for slot in slots:model.release(slot)
    for tier in w["tiers"]:
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            config=CacheConfig(gpu_slots=0,ram_bytes=2**30 if tier=="ram" else 0,
                ssd_path=tmp if tier=="ssd" else None,ssd_bytes=2**30,
                prefill_tokens_per_second=27000)
            cache=config.build(model,prefill_chunk=chunk)
            scheduler=Scheduler(model,lambda events:None,lifecycle=cache,prefill_chunk=chunk,prefill_requests=batch)
            source=[Request(p,1) for p in original]
            for r in source:scheduler.submit(r)
            while scheduler.turn():pass
            info=dict(batch=batch,tier=tier,intervals=[r.cache_interval for r in source],
                captures=cache.stat("chunk_captures"),logical=sum(v["nbytes"] for v in cache.metadata.values()),
                stored=cache.ram.nbytes if tier=="ram" else cache.ssd.nbytes)
            print(info,flush=True)
            meta["storage"].append(info)
            assert info["captures"] and info["stored"]<info["logical"]
            if tier=="ssd" and w["restart_ssd"]:
                cache.close()
                cache=config.build(model,prefill_chunk=chunk)
            for continuing in (False,True):
                requests=[Request(p if continuing else p[:boundary],1) for p in branch]
                tokens=[]
                for r in requests:
                    r.slot,t=cache.admit_request(r)
                    tokens.append(t)
                    assert r.cached_tokens==boundary,(r.cached_tokens,boundary)
                slots=[r.slot for r in requests]
                if continuing:
                    assert all(r.cache_stream is not None for r in requests)
                    for start in range(0,len(suffixes[0]),chunk):
                        tokens=model.prefill_batch(requests,[s[start:start+chunk] for s in suffixes],chunk)
                        if start==0:
                            assert model.last_restore["streamed"] and model.last_restore["batch"]==batch
                observed=snapshot(model,layout,slots)
                reference=after if continuing else before
                changed=[[k for k in a if a[k]!=b[k]] for a,b in zip(reference,observed)]
                correct=tokens==(expected if continuing else first)
                correct &= all(model.positions[s]==len(r.prompt) for r,s in zip(requests,slots))
                if continuing:
                    correct &= model.decode(slots,tokens)==decoded
                check=dict(name=tier,batch=batch,position=len(requests[0].prompt),blocks=len(layout.blocks),
                    different=changed,bitwise=bool(correct and not any(changed)),ids=tokens,reference=reference)
                meta["checks"].append(check)
                print({k:v for k,v in check.items() if k!="reference"},flush=True)
                assert check["bitwise"]
                for slot in slots:model.release(slot)
            cache.close()

status="failed"
try:
    rec.program(bundle)
    with tensor.Device() as d:
        with LFM2MoE(weights,bundle,d,checkpoint_options={"tokenizer":False}) as model:
            for batch in w["batches"]:validate(model,batch)
    status="passed"
except BaseException:
    meta["error"]=traceback.format_exc()
    raise
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
