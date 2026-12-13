from pathlib import Path
import json
import tensor
from akas.benchmarking.history import Recorder
from akas.compilation.compile import plan, build
from akas.compilation.tuning import SearchSettings
from akas.graph import Graph
from akas.optimization.incumbents import seed
from tensor.compiler.search import ScheduleProfile

prior=Path("build/lfm25-sealkv-staged")
program=json.loads((prior/"program.json").read_text())
phase=next(row for row in program["phases"] if row["phase"]=="prefill" and row["rows"]==1 and row["chunk"]==2048)
forward=json.loads((prior/phase["path"]).read_text())
original=next(k for k in forward["kernels"].values() if k["kind"]=="matmul")
p=original["parameters"]
r,k,o=p["r"],p["k"],p["o"]
g=Graph(contract="reference",phase="prefill")
g("matmul",p,g.buffer("x",(r,k),"float32",role="input"),g.buffer("w",(o,k),"float32",role="weight"),g.buffer("out",(r,o),"float32",role="output"))
hw=dict(provider="cuda",target=program["target"])
meta=dict(runtime="akas",protocol="operation-search",**hw,checkpoint_sha256="dff2336439834c4ce4e2c6f0f7b6cd829987f7e9d57ec8074354e0b2cacb2830",comparator_run_id=None)
rec=Recorder("build/staged-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="Exercise upstream-relative goal on a single canonical F32 GEMM outside the model build")
print("RUN",rec.id)
rec.artifact(__file__,"calibrate.py")
status="failed"
try:
    with tensor.Device() as device:
        meta["device"]=device.info
        hist,origins=seed("benchmarks",[("prefill",g)],**hw,hardware=device.info["name"],checkpoint_sha256=meta["checkpoint_sha256"])
        meta["origins"]=origins
        if not hist:
            hist=ScheduleProfile(dict(schema="tensor.schedule-profile.v1",**hw,entries=[dict(operation="matmul",parameters=p,schedule=original["schedule"])]))
        goal=dict(operation="matmul",parameters=p,contract=g.contract,phase=g.phase,**hw,device=device.info["name"],flops=2*r*k*o,peak_flops=91.6e12,min_mfu=.2,logical_bytes=4*(r*k+k*o+r*o),peak_bytes=864e9,min_mbu=.3)
        settings=SearchSettings(cover_implementations=True,samples=5,repeats=3,budget=4,matmul_relative=.9,efficiency=[goal],cache_working_set_bytes=128*1024**2)
        bundle=plan(g,schedules=hist,**hw)
        path=Path("build/goals-isolated")
        result=build(bundle,path,device=device,search_settings=settings,latency_history=path/"history")
        rec.artifact(path/"forward.json","qualification.json")
        op=result["tuning"]["operations"][0]
        meta["comparison"]=op["efficiency"]
        print(op["efficiency"],op["selected"],op["upstream_timing"]["median_seconds"])
        assert result["tuning"]["coverage"]["complete"]
        status="passed"
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
