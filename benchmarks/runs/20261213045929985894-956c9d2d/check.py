"""Untimed cold-prefix replay at the differing cache-scaling geometries."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import tensor
from akas.benchmarking.history import Recorder
from akas.benchmarking.workload import load
from akas.models.lfm2.model import LFM2MoE
sys.path.insert(0, str(Path.cwd()))
from tools.cuda_profile import observe_outputs

ids = ["20261213042004947536-d369258f", "20261213041343699189-5072f61b"]
reports = [json.loads((Path("benchmarks/runs")/i/"run.json").read_text()) for i in ids]
bundle = Path(reports[0]["metadata"]["bundle"])
observed = {}
for report in reports:
    assert report["status"] == "passed" and report["metadata"]["bundle"] == str(bundle)
    observed[report["metadata"]["prefill_chunk"]] = {
        r["prompt_tokens"]: r["output_ids"][0] for r in report["results"] if r["tier"].startswith("cold-")
    }
lengths = [n for n in load("cache-scaling-v1")["prompt_tokens"]
           if len({t[n] for t in observed.values()}) > 1]
assert lengths
meta = dict(runtime="akas",protocol="chunk-boundary-logits",provider="cuda",runs=ids,checks=[],differences=[])
rec = Recorder("build/staged-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="Check repeated full cold logits across slots and prompt chunk boundaries")
print("RUN",rec.id)
rec.artifact(__file__,"check.py")
def observe_start(model):
    # Select the exact position-zero phase used in cache-scaling-v1.
    start = SimpleNamespace(device=model.device,positions=model.positions,
        admit_at=model.admit_at, release=model.release,
        batch=lambda batch,chunk:model.batches.select(batch,chunk,phase="prefill_start"))
    meta["routing"] = []
    for row in model.batches.records:
        if row["phase"] != "prefill_start" or row["rows"] != 1:continue
        n=row["chunk"]
        slot=model.admit()
        args=SimpleNamespace(chunk=n,position=0,batch=1,observe=["quantized_routes:counts"])
        routing=observe_outputs(start,[slot],[[(index*7+1)%1000 for index in range(n)]],args)
        frame=start.batch(1,n)
        sampled=int(frame.forward.buffers[frame.prediction].to_numpy()[0])
        assert sampled == observed[max(observed)][n]
        model.release(slot)
        counts=[obs["outputs"]["counts"]["values"] for obs in routing]
        assert len(counts)==38 and all(sum(c)==n*4 for c in counts)
        live=sum(sum(v>0 for v in c) for c in counts)
        active_bytes=live*3*2048*1536
        check=dict(chunk=n,token=sampled,experts=live,expert_bytes=active_bytes,counts=counts)
        print("dense-start",n,sampled,live,active_bytes)
        meta["routing"].append(check)
status="failed"
try:
    rec.program(bundle)
    with tensor.Device() as d, LFM2MoE(reports[0]["metadata"]["checkpoint"],bundle,d,checkpoint_options={"tokenizer":False}) as model:
        for n in lengths:
            prompt = [(index * 7 + 1) % 1000 for index in range(n)]
            values = {}
            for index in [0, model.capacity-1]:
                for chunk,outputs in observed.items():
                    slot = model.admit_at(index)
                    token = model.prefill([slot],[prompt],chunk=chunk)[0]
                    logits = model.last_prefill_frame.forward.buffers["logits"].to_numpy().reshape(-1).copy()
                    model.release(slot)
                    order = np.argsort(-logits)[:5]
                    check = dict(n=n,slot=index,chunk=chunk,token=int(token),expected=outputs[n],
                                 ids=order.tolist(),scores=logits[order].tolist(),
                                 margin=float(logits[order[0]]-logits[order[1]]),
                                 digest=hashlib.sha256(logits).hexdigest(),
                                 repeat_equal=np.array_equal(logits,values.get(chunk,logits)))
                    print(check)
                    meta["checks"].append(check)
                    assert token==outputs[n]==order[0] and np.isfinite(logits).all() and check["repeat_equal"]
                    values[chunk]=logits
            a,b=values.values()
            delta=dict(n=n,rms=float(np.mean((a-b)**2)**.5),max_abs=float(np.abs(a-b).max()))
            meta["differences"].append(delta)
            print(delta)
        observe_start(model)
        status="passed"
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
