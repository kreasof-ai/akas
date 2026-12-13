"""Requalify a tile at the next compiled query bucket and a different KV capacity."""
import json
from pathlib import Path
import tensor
from akas.compilation.compile import plan,build
from akas.compilation.tuning import SearchSettings
from akas.optimization.latency import OperationLatencyHistory
from akas.optimization.incumbents import seed
from akas.benchmarking.history import Recorder
from akas.compilation.cache import seed as seed_cache
from akas.graph import Graph
from tensor.compiler.search import ScheduleProfile
from tensor.artifacts.format import read_artifact

prior=Path("build/lfm25-sealkv-staged")
program=json.load(open(prior/"program.json"))
hw=dict(provider="cuda",target=program["target"])
meta=dict(runtime="akas",protocol="operation-search",**hw,checkpoint_sha256="dff2336439834c4ce4e2c6f0f7b6cd829987f7e9d57ec8074354e0b2cacb2830",comparator_run_id=None,results=[])
rec=Recorder("build/staged-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="Requalify SealKV dense launch tile schedules at each start geometry and check long staged GQA with shared FP64 oracle")
print("RUN",rec.id)
rec.artifact(__file__,"check.py")
root=Path("build/variable-state")/rec.id
status="failed"
try:
    with tensor.Device() as device:
        meta["device"]=device.info
        seed_cache(root,[prior],include_search_cache=False)
        history=OperationLatencyHistory(root/"history",device=device.info)
        buckets=sorted((p["chunk"],p["rows"],p["phase"]) for p in program["phases"] if p["phase"]=="prefill_start")
        buckets.append((buckets[-1][0],1,"prefill"))
        for step,(chunk,batch,phase) in enumerate(buckets):
            row=next(p for p in program["phases"] if p["phase"]==phase and p["rows"]==batch and p["chunk"]==chunk)
            f=json.load(open(prior/row["path"]))
            row=next(k for k in f["kernels"].values() if k["kind"]=="attention")
            p=dict(row["parameters"])
            abi=read_artifact(prior/row["path"])[0]["arguments"]
            g=Graph(contract="reference",phase="prefill")
            g("attention",p,*[g.buffer(a["name"],a["shape"],a["dtype"],role="output" if a["name"]=="out" else "input") for a in abi])
            prof,origins=seed("benchmarks",[("prefill",g)],**hw,hardware=device.info["name"],checkpoint_sha256=meta["checkpoint_sha256"])
            if not prof:prof=ScheduleProfile(dict(schema="tensor.schedule-profile.v1",**hw,entries=[dict(operation="attention",parameters=p,schedule=row["schedule"])]))
            hint=history.seed("attention",p,**hw)
            assert history.best("attention",p,**hw) is None
            assert (hint is not None)==(bool(step) and phase=="prefill_start")
            settings=SearchSettings(cover_implementations=True,samples=5,repeats=3,budget=8,upstream_relative={"attention":.9},cache_working_set_bytes=128*1024**2)
            name=f"{phase}-{batch}-{chunk}.json"
            manifest=build(plan(g,filename=name,schedules=prof,**hw),root,device=device,search_settings=settings,latency_history=history)
            rec.artifact(root/name,name)
            op=manifest["tuning"]["operations"][0]
            assert op["length_class"]=="variable_state" and manifest["tuning"]["coverage"]["complete"]
            assert op["schedule_hint"] == hint
            if hint:
                trial=op["candidates"][1]
                assert all(trial["parameters"][k]==v for k,v in hint.items() if k!="implementation")
                assert trial["status"]=="passed"
            report=dict(phase=phase,batch=batch,chunk=chunk,capacity=p["capacity"],origins=origins,hint=hint,selected=op["selected"],efficiency=op["efficiency"],flash=op["upstream_timing"]["median_seconds"],rejected=[str(c.get("reason"))[:160] for c in op["candidates"] if c["status"]=="rejected"])
            meta["results"].append(report)
            print(report)
        status="passed"
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
