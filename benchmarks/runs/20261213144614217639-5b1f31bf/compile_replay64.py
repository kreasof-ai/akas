"""Build an isolated long-decode candidate; retain prefill and non-attention kernels."""
from dataclasses import asdict
import json,sys
from pathlib import Path
from akas.benchmarking.history import Recorder,load_record
from akas.benchmarking.archive import read_file
from akas.benchmarking.provenance import digest
from akas.checkpoints.identity import checkpoint_digest
from akas.compilation import compile_checkpoint
from akas.compilation.policy import lower
from akas.compilation.tuning import SearchSettings
from akas.models.lfm2.model import LFM2MoE
from akas.optimization import incumbents
from tensor.compiler.search import ScheduleProfile

prior_run = "20261213101135646923-a97cd2e8"
short_run = "20261211222707860152-c1001d42"
short_spans = "--short-spans" in sys.argv
first64 = Path("build/lfm25-sealkv-replay64-split2048")
out = Path("build/lfm25-sealkv-replay64-span320") if short_spans else first64
reuse = Path("build/lfm25-sealkv-replay32-checked")
manifest = json.loads((reuse / "program.json").read_text())
checkpoint = Path("build/checkpoints/lfm2.5-24b-a2b-fp8")
bounds = dict(max_context=40960, max_requests=64)
hardware = dict(provider="cuda", target="sm_89")
policy, options = manifest["policy"], manifest["model_options"]
policy["attention"].update(splits=64, minimum_split_groups=2048)
if short_spans:
    assert digest(first64 / "program.json") == "d598845b742e998c16be58514dc5247a8d671ac27579098bcf049dedd5a4c374"
prior=load_record("benchmarks",prior_run)
assert prior['status']=='passed' and prior['metadata']['program_sha256']==digest(reuse/"program.json")
geometries = list(prior["metadata"]["geometries"])
geometries.insert(6,[64,1])
settings = SearchSettings(budget=8, width=4, cover_implementations=True,
                          only=("attention_partial", "attention_merge"),
                          cache_working_set_bytes=128*1024**2, samples=3, repeats=2)
meta = dict(protocol="operation-search", purpose="diagnostic", runtime="akas", **hardware,
            **bounds, device={"name": "NVIDIA L40S"}, checkpoint_sha256=checkpoint_digest(checkpoint),
            geometries=geometries, policy=policy, model_options=options, search_settings=asdict(settings),
            prior_run=prior_run, comparator_run_id=None, reuse_from=str(reuse), prior_program=digest(reuse/"program.json"))
rec = Recorder("build/phase-diagnostics/candidates",meta,dependency_sources={"tensor":Path("../tensor")},
               kind="diagnostic",change="Retain archived schedules and tune only long-KV decode partials and merge")
print("RUN",rec.id,flush=True)
status="failed"
try:
    rec.artifact(__file__,"compile_replay64.py")
    profile=ScheduleProfile(json.loads(read_file("benchmarks","runs",prior_run,"schedule-input.json")))
    assert profile.sha256==prior["metadata"]["seed"]
    entries=list(profile.data["entries"])
    if short_spans:
        meta["reuse_from"]=str(first64)
        meta["parent_build"]="20261213135655961587-886834b9"
        for b,t,*_ in geometries:
            if t==1 and b>=8:
                entries.append(dict(operation="policy.attention",parameters=dict(phase="decode",rows=b,chunk=1),
                    schedule=dict(splits=128,minimum_split_groups=65536)))
    model=LFM2MoE.checkpoint_type(checkpoint,tokenizer=False)
    graphs=[]
    for b,t,*special in geometries:
        phase="prefill" if t>1 else "decode"
        comp=LFM2MoE.compose(model,rows=b,chunk=t,**bounds,provider="cuda",**options,
                             prefill_start=bool(special),phase=phase)
        from akas.compilation.policy import resolve
        phase_options=resolve(policy,ScheduleProfile({**profile.data,"entries":entries}),
                              dict(phase=phase,rows=b,chunk=t), **hardware)
        graph,_=lower(comp.graph,comp.commit,policy=phase_options,**hardware)
        if t==1 and short_spans:
            assert {p["splits"] for k,p in graph.requirements().values() if k in settings.only}=={128 if b>=8 else 64}
        graphs.append(("prefill_start" if special else phase, graph))
    historical,origins=incumbents.seed("benchmarks",graphs,**hardware,
                                       checkpoint_sha256=meta["checkpoint_sha256"],hardware="NVIDIA L40S")
    meta["origins"]=origins
    print("historical sources",origins,flush=True)
    def add(e):
        if e["operation"] in settings.only:
            return
        if not any(t["operation"]==e["operation"] and t["parameters"]==e["parameters"] for t in entries):
            entries.append(e)
    for phase in prior['search']:
        if phase['phase']=='reset':continue
        qualified=json.loads(read_file("benchmarks","runs",prior_run,phase["qualification"]))
        for k in qualified['kernels'].values():
            e=dict(operation=k['kind'],parameters=k['parameters'],schedule=k['schedule'])
            add(e)
    short=load_record("benchmarks",short_run)
    assert short["status"]=="passed" and short["metadata"]["checkpoint_sha256"]==meta["checkpoint_sha256"]
    meta["decode_archive"]=short_run
    donor=next(p for p in short["search"] if p["phase"]=="decode" and p["batch"]==64)
    for e in donor['profile']['entries']:
        params=dict(e['parameters'])
        for key in ('capacity','position_limit'):
            if params.get(key)==2176:params[key]=bounds["max_context"]
        add(dict(e,parameters=params))
    if historical:
        for e in historical.data["entries"]:
            add(e)
    seed=ScheduleProfile({**profile.data,"entries":entries})
    meta["seed"]=seed.sha256
    out.mkdir(exist_ok=True,parents=True)
    (out/"schedule-input.json").write_text(json.dumps(seed.data,indent=2))
    rec.artifact(out/"schedule-input.json","schedule-input.json")
    for (phase,g),(b,t,*_) in zip(graphs,geometries):
        missing=[k for k,p in g.requirements().values() if k not in settings.only and not seed.select(k,json.loads(json.dumps(p)),**hardware)]
        print(phase,b,t,'default schedules',missing,flush=True)
        assert not missing
    del graphs
    if "--inspect" in sys.argv:
        status="preflight"
        sys.exit(0)
    print("Compiling",geometries,flush=True)
    compile_checkpoint(LFM2MoE,checkpoint,out,checkpoint_options={"tokenizer":False},
                       geometries=geometries,**bounds,**hardware,model_options=options,
                       search=True,search_settings=settings,schedules=seed,policy=policy,
                       scratch_arena=True,reuse_from=[first64 if short_spans else reuse])
    rec.program(out)
    meta["program_sha256"]=digest(out/"program.json")
    def kernels(root):
        data = json.loads((root/"program.json").read_text())
        for phase in [*data["phases"],data["reset"]]:
            record = json.loads((root/phase["path"]).read_text())
            for key, kernel in record["kernels"].items():
                if phase.get("phase") == "decode" and kernel["kind"] in ("attention_partial","attention_merge"):
                    continue
                yield (Path(phase["path"]).stem,key),kernel["sha256"]
    before,after = dict(kernels(first64 if short_spans else reuse)),dict(kernels(out))
    meta["kernel_refs"]=len(after)
    meta["byte_identical"]=sum(before.get(key)==v for key,v in after.items())
    meta["new_images"]=sum(f.stat().st_nlink==1 for f in (out/"compiler-cache").glob("*.cubin"))
    print("retained:",meta["byte_identical"],"of",len(after),"matching binaries,",meta["new_images"],"new images",flush=True)
    assert digest(reuse/"program.json")==meta["prior_program"]
    if short_spans:
        assert before==after
    for h in json.loads((out/"program.json").read_text())["phases"]:
        phase=json.loads((out/h["path"]).read_text())
        for kernel in phase["kernels"].values():
            if kernel["kind"] not in settings.only:
                assert kernel["schedule"]==seed.select(kernel["kind"],kernel["parameters"],**hardware),kernel["kind"]
    print("program",meta["program_sha256"],flush=True)
    for phase in rec.record["search"]:
        print(phase["phase"],phase["batch"],phase["chunk"],[(w["kind"],w["selected"]["schedule"]) for w in phase["winners"]],flush=True)
    status="passed"
except Exception as error:
    meta["error"]=repr(error)
    raise
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
