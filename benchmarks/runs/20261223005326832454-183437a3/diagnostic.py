"""Run Tensor's synchronized HIP measurement on compiled Q4 projection plans."""
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import json
import os, re, subprocess
from tensor.artifacts.format import read_artifact
import numpy as np
import tensor
from tensor.compiler.tuning import measure
from akas.checkpoints.gguf import GGUF
from akas.benchmarking.history import Recorder, digest
from akas.execution.plan import ExecutionPlan

from akas.graph import Graph
from akas.compilation.compile import produce
from akas.compilation.tuning import SearchSettings
source_root = Path("build/lfm3-dflash2-test/target")
from akas.quantization.weights.ggml.kernel import repack_host
root = Path("build/df16/flat")
path = Path("D:/LLM/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf")
gguf = GGUF(path)
program = json.loads((source_root/"program.json").read_text())
phase = next(x for x in program["phases"] if x["phase"]=="verify_tree")
original = json.loads((source_root/phase["path"]).read_text())
meta = dict(protocol="hip-q4-projection-diagnostic", model_throughput_qualified=False,
            comparator_run_id=None, checkpoint_sha256=digest(path), samples={},isa={},provider='hip',purpose='diagnostic',model='LFM3-1.7B-QAD-Q4_0',weight_format='Q4_0')
rec = Recorder("benchmarks",meta,dependency_sources={"tensor":Path("../tensor")},
               change="16-row packed Q4_0 weight bandwidth, synchronized HIP graphs")
print(rec.id, flush=True)
try:
    rec.artifact(Path(__file__), "diagnostic.py")
    graph=Graph(contract='reference')
    for item in original['kernels'].values():
        p=item['parameters']
        if item['kind']!='linear' or p.get('type')!=2:
            continue
        k,o=p['k'],p['o']
        prefix=f'k{k}_o{o}_'
        width=64 if o%64==0 else 8
        graph('linear', dict(r=16,k=k,o=o,type=2,ggml=True,signed_q8_input=True,output_dtype='float16',weight_layout='planar',q8_stripe=1,q4_interleave=width,q8_correction=True,flat_k=True),
              graph.buffer(prefix+'x',(16*k//4,),'uint32',role='input'),
              graph.buffer(prefix+'scales',(16*k//32,),'uint32',role='input'),
              graph.buffer(prefix+'w',(k*o*18//128,),'uint32',role='weight'),
              graph.buffer(prefix+'out',(16*o,),'float16',role='output'))
    produce(graph,root,provider='hip',target='gfx1031',search=False)
    rec.artifact(root/'forward.json','forward.json')
    manifest=json.loads((root/'forward.json').read_text())
    with tensor.Device(provider="hip") as device, ExitStack() as stack:
        meta["device"] = {k:str(v) for k,v in device.info.items()}
        print(meta["device"], flush=True)
        def own(obj):
            stack.callback(obj.release)
            return obj
        rng = np.random.default_rng(123)
        groups = defaultdict(list)
        kernels = {}
        for item in manifest["kernels"].values():
            p = item["parameters"]
            if item["kind"]!="linear" or p.get("type")!=2:
                continue
            assert p["r"]==16 and p["signed_q8_input"]
            rec.artifact(root/item['path'],item['path'])
            key = (p["k"],p["o"])
            hsaco=(root/item["path"]).with_suffix(".hsaco")
            hsaco.write_bytes(read_artifact(root/item["path"])[1]["kernel.hsaco"])
            objdump=Path(os.environ['TENSOR_HIP_HOME'])/'lib/llvm/bin/llvm-objdump.exe'
            text=subprocess.check_output([str(objdump),'-d','--mcpu=gfx1031',str(hsaco)],text=True)
            ops=re.findall(r'^\s*(v_\w+)',text,re.M)
            counts=dict(dot4=sum('dot4' in op for op in ops),f32=sum('f32' in op for op in ops))
            print(key,counts,flush=True)
            assert counts['dot4']>0 and counts['f32']==0
            meta['isa'][str(key)]=counts
            kernels[key] = own(device.load(root/item["path"]))
            print(key,item["schedule"], flush=True)
        for call in original["forward"]["calls"]:
            p=call["parameters"]
            if call["kind"]=="linear" and p.get("type")==2:
                groups[p["k"],p["o"]].append(call["arguments"][1])
        def run(label,entries):
            plan=ExecutionPlan(device)
            size=0
            resources=[]
            checks=[]
            with ExitStack() as local:
                for (k,o), name in entries:
                    kernel=kernels[k,o]
                    width=64 if o%64==0 else 8
                    raw=gguf.packed(name).reshape(-1,width,k//32,18).swapaxes(1,2).copy()
                    w=repack_host(raw,target='planar').view("uint32").reshape(-1)
                    assert w.nbytes==k*o*18//32
                    size+=w.nbytes
                    x=rng.integers(-127,128,size=(16*k//32,32),dtype=np.int8)
                    scales=rng.uniform(.001,.01,len(x)).astype(np.float16)
                    xp=x.reshape(16,-1,32).transpose(1,0,2).copy().ravel().view('uint32')
                    correction=(-8*x.sum(axis=1)).astype('uint32')
                    sp=(scales.view('uint16').astype('uint32')|(correction<<16)).reshape(16,-1).T.copy().ravel()
                    args=[device.from_numpy(xp),device.from_numpy(sp),
                          device.from_numpy(w.copy()),device.from_numpy(np.zeros(16*o,np.float16))]
                    for b in args:
                        local.callback(b.release)
                    resources.extend([kernel,*args])
                    plan.bind(kernel,args)
                    if label=="all" or len(checks)==0:
                        checks.append((name,k,o,x,scales,args[3]))
                assert size>=128*1024**2
                graph=plan.capture(resources=resources)
                local.callback(graph.close)
                graph.launch()
                device.synchronize()
                errors={}
                for name,k,o,x,scales,buf in checks:
                    expected=(x.astype(np.float64)*scales[:,None]).reshape(16,k) @ gguf.array(name).astype(np.float64).T
                    actual=buf.to_numpy().reshape(16,o)
                    assert np.isfinite(actual).all()
                    relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
                    assert relative<0.003,(name,relative)
                    errors[name]=(relative,float(np.max(np.abs(actual-expected))))
                relative=max(v[0] for v in errors.values())
                max_error=max(v[1] for v in errors.values())
                print('maximum relative RMS',relative,len(errors))
                timing=measure(device,graph.launch,warmup=4,samples=11,repeats=5)
                seconds=timing["median_seconds"]
                gb_s=size/seconds/1e9
                meta["samples"][label]=dict(timing=timing,packed_bytes=size,launches=len(plan),GB_s=gb_s,checked=errors,max_error=max_error,relative_rms=relative)
                print(label,len(plan),size,"bytes",round(seconds*1e3,4),"ms",round(gb_s,3),"GB/s",flush=True)
        run("all",[((call["parameters"]["k"],call["parameters"]["o"]),call["arguments"][1]) for call in original["forward"]["calls"] if call["kind"]=="linear" and call["parameters"].get("type")==2])
        for key,names in groups.items():
            size=gguf.tensors[names[0]].nbytes
            count=max(len(names), (128*1024**2+size-1)//size)
            run(str(key), [(key,names[i%len(names)]) for i in range(count)])
except BaseException as e:
    meta["error"]=repr(e)
    rec.update(dict(metadata=meta,results=[]),final=True,status="failed")
    raise
rec.update(dict(metadata=meta,results=[]),final=True,status="passed")
print(rec.id,rec.record["status"])
