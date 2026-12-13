"""Recorded compilation of the 32-slot trace program using the staged program's policies."""
from dataclasses import asdict
import json
from pathlib import Path
from akas.benchmarking.history import Recorder
from akas.benchmarking.provenance import digest
from akas.checkpoints.identity import checkpoint_digest
from akas.compilation import compile_checkpoint
from akas.compilation.policy import lower
from akas.compilation.tuning import SearchSettings
from akas.models.lfm2.model import LFM2MoE
from akas.optimization import incumbents
from tensor.compiler.search import ScheduleProfile

prior = Path("build/lfm25-sealkv-staged")
prior_run = "20261213034610001272-e87049fa"
archive = Path("build/staged-history/runs") / prior_run / "archive-profile.json"
out = Path("build/lfm25-sealkv-replay32-warm")
reuse = Path("build/lfm25-sealkv-replay32-checked")
manifest = json.loads((prior / "program.json").read_text())
checkpoint = Path("build/checkpoints/lfm2.5-24b-a2b-fp8")
bounds = dict(max_context=40960, max_requests=32)
hardware = dict(provider="cuda", target="sm_89")
policy, options = manifest["policy"], manifest["model_options"]
prefills = [(1, 256), (1, 512), (1, 1024), (1, 2048), (4, 2048),
            (8, 1024), (16, 512), (32, 256), (1, 8192)]
geometries = [(b, 1) for b in (1, 2, 4, 8, 16, 32)]
for b, t in prefills:
    geometries.extend([(b, t), (b, t, "prefill_start")])
settings = SearchSettings(budget=8, width=4, cover_implementations=True,
                          only=("attention_partial", "attention_merge", "attention", "sealkv_stage"),
                          cache_working_set_bytes=128*1024**2, samples=3, repeats=2)
meta = dict(protocol="operation-search", purpose="diagnostic", runtime="akas", **hardware,
            **bounds, device={"name": "NVIDIA L40S"}, checkpoint_sha256=checkpoint_digest(checkpoint),
            geometries=geometries, policy=policy, model_options=options, search_settings=asdict(settings),
            prior_run=prior_run, comparator_run_id=None, reuse_from=str(reuse), prior_program=digest(reuse/"program.json"))
rec = Recorder("build/replay32-history",meta,dependency_sources={"tensor":Path("../tensor")},
               kind="diagnostic",change="Measure warm rebuild in a fresh output directory using checked 32-slot SWE-bench program caches")
print("RUN",rec.id,flush=True)
status="failed"
try:
    rec.artifact(__file__,"compile_replay32.py")
    rec.artifact(archive,"archive-profile.json")
    profile=ScheduleProfile(json.loads(archive.read_text()))
    assert profile.sha256 == json.loads((archive.parent/"run.json").read_text())["metadata"]["archive_profile"]
    entries=list(profile.data["entries"])
    model=LFM2MoE.checkpoint_type(checkpoint,tokenizer=False)
    graphs=[]
    for b,t,*special in geometries:
        phase="prefill" if t>1 else "decode"
        comp=LFM2MoE.compose(model,rows=b,chunk=t,**bounds,provider="cuda",**options,
                             prefill_start=bool(special),phase=phase)
        graph,_=lower(comp.graph,comp.commit,policy=policy,**hardware)
        graphs.append((phase, graph))
    historical,origins=incumbents.seed("benchmarks",graphs,**hardware,
                                       checkpoint_sha256=meta["checkpoint_sha256"],hardware="NVIDIA L40S")
    meta["origins"]=origins
    print("historical sources",origins,flush=True)
    if historical:
        for e in historical.data["entries"]:
            if not profile.select(e["operation"],e["parameters"],**hardware):
                entries.append(e)
    for b,t in prefills:
        params=dict(r=b,c=2048,length=3,chunk=t,output_dtype="float16")
        if any(e["operation"]=="conv" and e["parameters"]==params for e in entries):
            continue
        conv=next(e for e in entries if e["operation"]=="conv" and
                  e["parameters"].get("chunk")==2048 and e["parameters"]["r"]==(1 if b==1 else 4))
        entries.append(dict(conv,parameters=params))
    seed=ScheduleProfile({**profile.data,"entries":entries})
    meta["seed"]=seed.sha256
    out.mkdir(exist_ok=True,parents=True)
    (out/"schedule-input.json").write_text(json.dumps(seed.data,indent=2))
    rec.artifact(out/"schedule-input.json","schedule-input.json")
    del graphs
    print("Compiling",geometries,flush=True)
    compile_checkpoint(LFM2MoE,checkpoint,out,checkpoint_options={"tokenizer":False},
                       geometries=geometries,**bounds,**hardware,model_options=options,
                       search=True,search_settings=settings,schedules=seed,policy=policy,
                       scratch_arena=True,reuse_from=[reuse])
    rec.program(out)
    meta["program_sha256"]=digest(out/"program.json")
    def kernels(root):
        data = json.loads((root/"program.json").read_text())
        for phase in [*data["phases"],data["reset"]]:
            record = json.loads((root/phase["path"]).read_text())
            for key, kernel in record["kernels"].items():
                yield (Path(phase["path"]).stem,key),kernel["sha256"]
    before,after = dict(kernels(reuse)),dict(kernels(out))
    meta["kernel_refs"]=len(after)
    meta["byte_identical"]=sum(before.get(key)==v for key,v in after.items())
    meta["new_images"]=sum(f.stat().st_nlink==1 for f in (out/"compiler-cache").glob("*.cubin"))
    print("warm:",meta["byte_identical"],"of",len(after),"matching binaries,",meta["new_images"],"new images")
    assert before==after and digest(reuse/"program.json")==meta["prior_program"]
    print("program",meta["program_sha256"],flush=True)
    for phase in rec.record["search"]:
        print(phase["phase"],phase["batch"],phase["chunk"],[(w["kind"],w["selected"]["schedule"]) for w in phase["winners"]],flush=True)
    status="passed"
except BaseException as error:
    meta["error"]=repr(error)
    raise
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
