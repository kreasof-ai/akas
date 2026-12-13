"""Call the CUPTI profiler on the dense starts actually dispatched by cache-scale."""
from pathlib import Path
import sys,json,statistics
from collections import Counter
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()))
from tools.cuda_profile import captured_timing,observe_outputs
from akas.benchmarking.history import Recorder
from akas.benchmarking.workload import load
from akas.models.lfm2.model import LFM2MoE
import torch,tensor

run="20261213041343699189-5072f61b"
src=json.loads(Path(f"benchmarks/runs/{run}/run.json").read_text())
bundle=Path(src["metadata"]["bundle"])
budget=src["metadata"]["prefill_chunk"]
observed={r["prompt_tokens"]:r["output_ids"][0] for r in src["results"] if r["tier"].startswith("cold-")}
meta=dict(runtime="akas",protocol="captured-phase-activities",phase="prefill_start",provider="cuda",source_run=run,attribution=[])
rec=Recorder("build/incremental-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="CUPTI attribution and live FP8 expert counts for actual cache-scaling-v1 dense starts including padded launches")
print("RUN",rec.id)
rec.artifact(__file__,"profile.py")
status="failed"
try:
    rec.program(bundle)
    torch.cuda.init()
    with tensor.Device() as d,LFM2MoE(src["metadata"]["checkpoint"],bundle,d,graphs=True,checkpoint_options={"tokenizer":False}) as model:
        meta["device"]=d.info
        start=SimpleNamespace(device=d,positions=model.positions,admit_at=model.admit_at,release=model.release,
                              batch=lambda batch,chunk:model.batches.select(batch,chunk,phase="prefill_start"))
        for n in load("cache-scaling-v1")["prompt_tokens"]:
            if n>budget:continue
            slot=model.admit()
            chunk=model.prefill_geometry(n)
            args=SimpleNamespace(chunk=chunk,position=0,batch=1,observe=["quantized_routes:counts"],samples=3,out=rec.directory/f"dense-{n}.json")
            prompts=[[(i*7+1)%1000 for i in range(n)]]
            frame,timing=captured_timing(start,[slot],prompts,args)
            pred=int(frame.buffers[frame.prediction].to_numpy()[0])
            assert pred==observed[n],(n,pred,observed[n])
            ms=Counter()
            for op,t in zip(frame.forward.definition.calls,timing["median_gpu_seconds"],strict=True):
                ms[op.kind]+=1000*t
            counts=[obs["outputs"]["counts"]["values"] for obs in observe_outputs(start,[slot],prompts,args)]
            live=sum(sum(x>0 for x in c) for c in counts)
            assert len(counts)==38
            row=dict(tokens=n,chunk=chunk,token=pred,live_experts=live,unique_expert_bytes=live*3*2048*1536,op_ms=ms,phase_ms=sum(ms.values()),counts=counts,timing=timing)
            meta["attribution"].append(row)
            model.release(slot)
            print(n,chunk,pred,live,round(sum(ms.values()),3),round(ms["attention"],3),round(1000*statistics.median(timing["graph_span_seconds"]),3))
    status="passed"
finally:
    for f in rec.directory.glob("*.trace.json"):
        rec.artifact(f,f.name)
    rec.update(dict(metadata=meta,results=[]),status=status,final=True)
