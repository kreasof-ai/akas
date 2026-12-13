"""Capture canonical cuda_profile output, including untimed expert counts."""
from pathlib import Path
from collections import Counter
import sys, subprocess, json
from akas.benchmarking.history import Recorder
from akas.benchmarking.workload import load
from akas.benchmarking.provenance import write

bundle=Path("build/lfm25-sealkv-staged")
model="lfm2.5-24b-a2b-fp8"
checkpoint=Path(json.loads(Path(f"benchmarks/models/{model}.json").read_text())["weights"]["fp8"]["path"])
manifest=json.loads((bundle/"program.json").read_text())
lengths=load("cache-scaling-v1")["prompt_tokens"]
chunks=sorted({p["chunk"] for p in manifest["phases"] if p["phase"]=="prefill" and p["rows"]==1 and p["chunk"] in lengths})
cases=[dict(chunk=c,position=0) for c in chunks]
cases.append(dict(chunk=chunks[-1],position=lengths[-1]-chunks[-1]))
meta=dict(runtime="akas",provider="cuda",protocol="captured-phase-activities",cases=cases)
rec=Recorder("build/staged-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic", change="CUPTI phase attribution and expert weight coverage, untimed routing replay")
print("RUN",rec.id)
rec.artifact(__file__,"profile.py")
rec.program(bundle)
out=rec.directory/"phase.json"
spec=rec.directory/"cases.json"
write(spec,cases)
cmd=[sys.executable,"-m","tools.cuda_profile","--program",str(bundle),"--checkpoint",str(checkpoint),"--captured","--observe","quantized_routes:counts","--samples","1","--cases",str(spec),"--out",str(out)]
meta["command"]=cmd
status="failed"
try:
    with (rec.directory/"profile.log").open("w") as log:
        subprocess.run(cmd,check=True,timeout=600,stdout=log)
    rows=[]
    for c in json.loads(out.read_text())["cases"]:
        ms=Counter()
        for item in c["operations"]: ms[item["kind"]]+=1000*item["seconds"]
        counts=[obs["outputs"]["counts"]["values"] for obs in c["observations"]]
        experts=sum(sum(n>0 for n in layer) for layer in counts)
        row=dict(chunk=c["chunk"],position=c["position"],expert_layers=len(counts),live_experts=experts,unique_fp8_expert_weight_bytes=experts*3*2048*1536,phase_ms=sum(ms.values()),op_ms=dict(ms))
        rows.append(row)
        print(row["chunk"],row["position"],experts,round(row["phase_ms"],2),[(k,round(v,3)) for k,v in ms.most_common(9)])
    meta["attribution"]=rows
    status="passed"
finally:
    for path in [*rec.directory.glob("phase*.json"),spec,rec.directory/"profile.log"]:
        rec.artifact(path,path.name)
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
