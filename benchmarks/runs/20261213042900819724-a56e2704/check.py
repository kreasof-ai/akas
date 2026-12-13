"""Isolated diagnostics with existing declarations, outside the published model."""
import json
import os
import traceback
from pathlib import Path
import tensor
from tensor.artifacts.format import read_artifact
from tensor.compiler.search import ScheduleProfile
from akas.graph import Graph
from akas.compilation.compile import build, plan
from akas.compilation.tuning import SearchSettings
from akas.optimization.incumbents import seed
from akas.benchmarking.history import Recorder
from akas.compilation.cache import seed as seed_cache

prior=Path("build/lfm25-sealkv-staged")
program=json.loads((prior/"program.json").read_text())
def phase(name):
    row=next(row for row in program["phases"] if row["phase"]==name and row["rows"]==1 and row["chunk"]==2048)
    return json.loads((prior/row["path"]).read_text())
def graph_for(record):
    graph=Graph(contract="reference",phase="prefill")
    abi=read_artifact(prior/record["path"])[0]["arguments"]
    values=[graph.buffer(a["name"],a["shape"],a["dtype"],role="output" if a["name"] in ("out","residual") else "input") for a in abi]
    graph(record["kind"],record["parameters"],*values)
    return graph
records=list(phase("prefill")["kernels"].values())
cases={}
for kind in ("attention","projection_partial","linear","rms","add_rms","swiglu","matmul"):
    chosen=next(r for r in records if r["kind"]==kind and (kind not in ("projection_partial","linear") or r["parameters"]["o"]==2048) and (kind!="add_rms" or r["parameters"].get("output_dtype")=="float16"))
    cases[kind]=(graph_for(chosen),chosen)
dense=next(r for r in phase("prefill_start")["kernels"].values() if r["kind"]=="attention")
cases["dense"]=(graph_for(dense),dense)
bf=Graph(contract="block-fp8",phase="prefill")
bf("bf16_linear",dict(r=2048,k=2048,o=2048),bf.buffer("x",(2048,2048),"bfloat16",role="input"),bf.buffer("w",(2048,2048),"bfloat16",role="weight"),bf.buffer("out",(2048,2048),"float32",role="output"))
cases["bf16_linear"]=(bf,None)
hw=dict(provider="cuda",target=program["target"])
root=Path("build/upstream-fixtures")
meta=dict(runtime="akas",protocol="operation-search",**hw,checkpoint_sha256="dff2336439834c4ce4e2c6f0f7b6cd829987f7e9d57ec8074354e0b2cacb2830",comparator_run_id=None,results={},errors={})
rec=Recorder("build/staged-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="Calibrate matching concrete CUDA ABIs against Aten FlashAttention, DeepSeek Triton, native RMSNorm, SwiGLU, and GEMM outside the model build")
print("RUN",rec.id)
rec.artifact(__file__,"check.py")
rec.artifact(os.environ["AKAS_DEEPSEEK_KERNEL"],"deepseek/kernel.py")
rec.artifact("/tmp/opencode/deepseek.LICENSE","deepseek/LICENSE-CODE")
status="failed"
try:
    with tensor.Device() as device:
        meta["device"]=device.info
        hist,origins=seed("benchmarks",[("prefill",g) for g,_ in cases.values()],**hw,hardware=device.info["name"],checkpoint_sha256=meta["checkpoint_sha256"])
        meta["origins"]=origins
        seed_cache(root,[prior],include_search_cache=False)
        for label,(g,record) in cases.items():
            try:
                kind,p=next(iter(g.requirements().values()))
                schedule=hist.select(kind,p,**hw) if hist else {}
                if not schedule and record:
                    schedule=record["schedule"]
                profile=ScheduleProfile(dict(schema="tensor.schedule-profile.v1",**hw,entries=[dict(operation=kind,parameters=p,schedule=schedule)])) if schedule else None
                settings=SearchSettings(cover_implementations=True,samples=5,repeats=3,budget=3,upstream_relative={kind:.9},cache_working_set_bytes=128*1024**2)
                result=build(plan(g,filename=label+".json",schedules=profile,**hw),root,device=device,search_settings=settings,latency_history=root/"history")
                rec.artifact(root/(label+".json"),"qualification/"+label+".json")
                op=result["tuning"]["operations"][0]
                measured=op["upstream_timing"]
                assert measured["status"]=="passed" and result["tuning"]["coverage"]["complete"]
                meta["results"][label]=dict(library=measured["library"],reference=measured["median_seconds"],akas=op["selected"]["measurements"][0],**op["efficiency"])
                print(label,meta["results"][label])
            except Exception as exc:
                traceback.print_exc()
                meta["errors"][label]=str(exc)
        assert not meta["errors"]
        status="passed"
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
