"""Untimed state and archived seal qualification on the exact candidate program."""
from pathlib import Path
import hashlib
import json
import tempfile

import numpy as np
import tensor
from akas.benchmarking.history import Recorder
from akas.benchmarking.workload import load, synthetic_prompts
from akas.cache import CacheConfig, CacheManager
from akas.cache.checkpoint import StateLayout
from akas.models.lfm2.model import LFM2MoE
from akas.requests import Request
from akas.validation import mapped_validation

bundle = Path("build/lfm25-sealkv-staged")
program = json.loads((bundle/"program.json").read_text())
workload = load("cache-scaling-v1")
checkpoint = "build/checkpoints/lfm2.5-24b-a2b-fp8"
meta = dict(protocol="cache-state-qualification", runtime="akas", provider="cuda", checks=[])
rec = Recorder("build/compact-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="Compact prefix checkpoint vs raw full-slot snapshots including unaligned continuation, streamed SSD and GPU copies")
print("RUN",rec.id)
rec.artifact(__file__,"qualification.py")

def verify_seal(device):
    phase = next(p for p in program["phases"] if p["phase"]=="prefill" and p["rows"]==1 and p["chunk"]==2048)
    forward = json.loads((bundle/phase["path"]).read_text())
    k = next(k for k in forward["kernels"].values() if k["kind"]=="seal")
    kernel = device.load(bundle/k["path"])
    buffers={}
    try:
        args=kernel.manifest["arguments"]
        mapping=([i for i,a in enumerate(args) if a["name"] in ("kc","vc","ks","vs")],phase["rows"],program["max_requests"])
        case=mapped_validation("seal",k["parameters"],args,mapping)
        for a in args:
            buffers[a["name"]]=device.from_numpy(case.arguments[a["name"]])
        kernel.launch(*buffers.values())
        for name,buffer in buffers.items():
            actual=buffer.to_numpy()
            if name in case.comparators:
                case.comparators[name](actual,case.expected[name])
            else:
                np.testing.assert_array_equal(actual,case.expected[name])
        meta["checks"].append(dict(name="seal-host-sampled",sha256=k["sha256"],bitwise=True))
    finally:
        for b in buffers.values(): b.release()
        kernel.release()

def verify_state(model):
    layout=StateLayout.from_executor(model)
    chunk=max(p["chunk"] for p in program["phases"] if p["phase"]=="prefill")
    length=chunk-7
    suffix=workload["prompt_tokens"][0]
    prompt=synthetic_prompts(model.config.vocab,1,length+suffix)[0]
    def snapshot(slot):
        return {k:hashlib.sha256(v).hexdigest() for k,v in model.export_state(slot,layout).items()}
    slot=model.admit_at(3)
    req=Request(prompt[:length],1)
    req.slot=slot
    token=model.prefill([slot],[req.prompt],chunk=chunk)[0]
    req.output=[token]
    source=CacheManager(model,CacheConfig(gpu_slots=0,ram_bytes=4*1024**3))
    key=source.capture_prompt(model,req,token)
    cp=source.get(key)[0]
    print("compact checkpoint",cp.nbytes,"full slot",layout.nbytes)
    assert cp.manifest["packing"]["format"]=="sealkv-prefix-v1" and cp.nbytes<layout.nbytes//10
    meta["stored_bytes"]=cp.nbytes
    before=snapshot(slot)
    expected=model.prefill([slot],[prompt[length:]],chunk=suffix)[0]
    after=snapshot(slot)
    meta.update(layout=layout.manifest(),prefix=length,suffix=suffix,before=before,after=after)
    model.release(slot)
    source.discard(key)
    source.close()
    for tier in workload["tiers"][1:]:
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            c=CacheManager(model,CacheConfig(gpu_slots=int(tier=="gpu"),ram_bytes=4*1024**3 if tier=="ram" else 0,ssd_bytes=4*1024**3 if tier=="ssd" else 0,ssd_path=tmp if tier=="ssd" else None))
            try:
                c.put(cp,tiers=() if tier=="gpu" else (tier,))
                if tier=="gpu": c.warm_gpu(cp)
                for continuation in [False,True]:
                    request=Request(prompt if continuation else prompt[:length],1)
                    slot,pred=c.admit(model,request)
                    request.slot=slot
                    assert slot!=3 and request.offset==length and request.cached_tokens==length
                    streaming=request.cache_stream is not None
                    if continuation:
                        assert pred is None
                        if tier=="ssd": assert streaming
                        pred=model.prefill_batch([request],[prompt[length:]],chunk=suffix)[0]
                    reference=after if continuation else before
                    observed=snapshot(slot)
                    changed=[k for k in reference if observed.get(k)!=reference[k]]
                    ok=not changed and pred==(expected if continuation else token) and model.positions[slot]==len(request.prompt)
                    check=dict(name=tier,slot=int(slot),streaming=streaming,token=int(pred),position=int(model.positions[slot]),blocks=len(observed),different=changed,bitwise=bool(ok))
                    print(check)
                    meta["checks"].append(check)
                    model.release(slot)
            finally:
                c.close()

status="failed"
try:
    rec.program(bundle)
    with tensor.Device() as d:
        with LFM2MoE(checkpoint,bundle,d,checkpoint_options={"tokenizer":False}) as model:
            verify_state(model)
        verify_seal(d)
    assert all(row["bitwise"] for row in meta["checks"])
    status="passed"
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
