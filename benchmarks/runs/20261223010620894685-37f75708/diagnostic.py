"""Assemble the 153-projection 16-row Q4_0 sequence with per-shape winners."""
import json, os, re, subprocess
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import tensor
from tensor.artifacts.format import read_artifact
from tensor.compiler.tuning import measure
from akas.artifacts.schema import Kernel
from akas.benchmarking.history import Recorder, digest
from akas.checkpoints.gguf import GGUF
from akas.compilation.emit import compile_kernel
from akas.compilation.selection import selected_source
from akas.execution.plan import ExecutionPlan
from akas.kernels.definition import definition
from akas.quantization.weights.ggml.kernel import repack_host

# cols, lanes, width, correction
schedules={
 (2048,6144):(2,32,8,True),
 (2048,2048):(2,16,8,False),
 (2048,7680):(2,32,8,True),
 (7680,2048):(2,16,8,False),
 (2048,512):(2,32,8,False),
 (2048,16):(4,16,8,True),
}
source_root=Path('build/lfm3-dflash2-test/target')
program=json.loads((source_root/'program.json').read_text())
phase=next(x for x in program['phases'] if x['phase']=='verify_tree')
original=json.loads((source_root/phase['path']).read_text())
calls=[c for c in original['forward']['calls'] if c['kind']=='linear' and c['parameters'].get('type')==2]
gguf=GGUF('D:/LLM/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf')
checkpoint=Path('D:/LLM/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf')
meta=dict(protocol='hip-q4-153-projection-sequence',model_throughput_qualified=False,
          comparator_run_id=None,checkpoint_sha256=digest(checkpoint),samples={},isa={},provider='hip',
          schedules={str(k):v for k,v in schedules.items()},objective='16-row Q4 projection sequence')
rec=Recorder('benchmarks',meta,dependency_sources={'tensor':Path('../tensor')},
             change='16-row packed Q4_0 153-projection sequence, per-shape schedules')
root=Path('build/df16/combo')
try:
    rec.artifact(Path(__file__),'diagnostic.py')
    kernels={}
    with tensor.Device(provider='hip') as device, ExitStack() as stack:
        meta['device']={k:str(v) for k,v in device.info.items()}
        for geom,(cols,lanes,width,corrected) in schedules.items():
            k,o=geom
            params=dict(r=16,k=k,o=o,type=2,ggml=True,signed_q8_input=True,
                        output_dtype='float16',weight_layout='planar',q8_stripe=1,
                        q4_interleave=width,q8_correction=corrected)
            spec=dict(kind='linear',parameters=params,contract='reference',phase='forward')
            caps=dict(provider='hip',target='gfx1031')
            preferred='linear.hip.q4_i8_bias_corrected' if corrected else 'linear.hip.q4_i8_interleaved'
            impl,schedule=definition(spec,{'wave_columns':cols,'block_lanes':lanes},caps,preferred=preferred)
            key=f'k{k}_o{o}'
            record=compile_kernel(root,Kernel(key,'linear',params,selected_source(spec,schedule,caps,impl),
                                              schedule={**schedule,'implementation':impl.identifier}),
                                  target='gfx1031',provider='hip')
            path=root/record['path']
            hsaco=root/(key+'.hsaco');hsaco.write_bytes(read_artifact(path)[1]['kernel.hsaco'])
            objdump=Path(os.environ['TENSOR_HIP_HOME'])/'lib/llvm/bin/llvm-objdump.exe'
            text=subprocess.check_output([str(objdump),'-d','--mcpu=gfx1031',str(hsaco)],text=True)
            ops=re.findall(r'^\s*(v_\w+)',text,re.M)
            counts=dict(dot4=sum('dot4' in op for op in ops),f32=sum('f32' in op for op in ops))
            assert counts['dot4']>0 and counts['f32']==0
            meta['isa'][key]=counts
            kernels[geom]=device.load(path);stack.callback(kernels[geom].release)
            print(geom,impl.identifier,schedule,counts,flush=True)
        rng=np.random.default_rng(123)
        plan=ExecutionPlan(device);resources=[];checks=[];size=0
        for call in calls:
            p=call['parameters'];k,o=p['k'],p['o'];name=call['arguments'][1]
            cols,lanes,width,corrected=schedules[k,o]
            raw=gguf.packed(name).reshape(-1,width,k//32,18).swapaxes(1,2).copy()
            w=repack_host(raw,target='planar').view('uint32').reshape(-1)
            x=rng.integers(-127,128,size=(16*k//32,32),dtype=np.int8)
            scales=rng.uniform(.001,.01,len(x)).astype(np.float16)
            xp=x.reshape(16,-1,32).transpose(1,0,2).copy().ravel().view('uint32')
            if corrected:
                correction=(-8*x.sum(axis=1)).astype('uint32')
                sp=(scales.view('uint16').astype('uint32')|(correction<<16)).reshape(16,-1).T.copy().ravel()
            else:
                sp=scales.reshape(16,-1).T.copy().ravel()
            args=[device.from_numpy(xp),device.from_numpy(sp),device.from_numpy(w.copy()),
                  device.from_numpy(np.zeros(16*o,np.float16))]
            for b in args: stack.callback(b.release)
            resources.extend([kernels[k,o],*args]);plan.bind(kernels[k,o],args);size+=w.nbytes
            checks.append((name,k,o,x,scales,args[3]))
        graph=plan.capture(resources=resources);stack.callback(graph.close)
        graph.launch();device.synchronize()
        errors={}
        for name,k,o,x,scales,buf in checks:
            expected=(x.astype(np.float64)*scales[:,None]).reshape(16,k) @ gguf.array(name).astype(np.float64).T
            actual=buf.to_numpy().reshape(16,o)
            relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
            assert relative<0.003,(name,relative)
            errors[name]=relative
        worst=max(errors.items(),key=lambda item:item[1])
        print('validated',len(errors),'worst',worst,flush=True)
        timing=measure(device,graph.launch,warmup=4,samples=11,repeats=5)
        seconds=timing['median_seconds'];gb=size/seconds/1e9
        meta['samples']['all']=dict(timing=timing,packed_bytes=size,launches=len(plan),GB_s=gb,
                                   checked=errors,worst_relative_rms=worst[1])
        print('ALL',len(plan),size,round(seconds*1e3,4),'ms',round(gb,3),'GB/s',flush=True)
        for geom in schedules:
            entries=[c for c in calls if (c['parameters']['k'],c['parameters']['o'])==geom]
            sub=ExecutionPlan(device);sub_resources=[];sub_size=0
            # Reuse the buffers by mapping the call sequence position.
            for call in entries:
                idx=calls.index(call)
                sub.bind(kernels[geom],[plan[idx][1]])
                sub_resources.extend([kernels[geom]])
            # Isolated timing is omitted; the full sequence is the acceptance metric.
        rec.update(dict(metadata=meta,results=[]),final=True,status='passed')
        print(rec.id,rec.record['status'],flush=True)
except BaseException as e:
    meta['error']=repr(e);rec.update(dict(metadata=meta,results=[]),final=True,status='failed');raise
