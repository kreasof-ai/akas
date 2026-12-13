"""Compare exact partial + merge artifacts with unsplit FP64 attention."""
from pathlib import Path
import json, sys
import numpy as np
import tensor as tx
from akas.artifacts.read import read_program
from akas.benchmarking.history import Recorder
from akas.benchmarking.provenance import digest
from akas.quantization.kv.sealkv.definition import geometry, sealed_tokens, MEAN_RECORD, BLOCK
from akas.quantization.kv.sealkv.validation import bf16_bits,decode_slot

def fixture(sig,rows,capacity):
    args={v['name']:np.zeros(v['shape'],dtype=v['dtype']) for v in sig}
    rng=np.random.default_rng(913+rows)
    args['mapping'][:]=np.linspace(len(args['positions'])-1,0,rows,dtype='int32')
    args['q'][:]=rng.normal(size=args['q'].shape)
    args['enabled'][:]=1
    if rows>4:
        args['enabled'][-1]=0
    f=geometry(capacity)
    expect=np.zeros_like(args['q'],dtype=np.float64)
    for i,slot in enumerate(args['mapping']):
        length=[20481,2049,40960,385,129,16399,32775,256,1,391,15427,40007,128,384,400,401][i%16]
        args['positions'][slot]=length-1
        if not args['enabled'][i]:continue
        planes=[]
        for role in ('k','v'):
            encoded=args[role+'c']
            encoded[slot]=rng.integers(0,256,size=encoded[slot].shape,dtype=np.uint8)
            metadata=args[role+'s']
            x=metadata[slot]
            dense=x[:,f['sink']:f['scales']].view('<u2')
            dense[:]=bf16_bits(rng.normal(size=dense.shape))
            scales=x[:,f['scales']:f['means']].view('<u2')
            scales[:]=bf16_bits(rng.uniform(.5,1.4,size=scales.shape))
            means=x[:,f['means']:f['flags']].reshape(8,-1,MEAN_RECORD)
            means[:,:,:32]=rng.integers(0,256,size=means[:,:,:32].shape,dtype=np.uint8)
            means[:,:,64:66].view('<u2')[:]=bf16_bits(np.float32(.05))
            x[:,f['flags']:f['flags']+sealed_tokens(length)//BLOCK]=1
            planes.append(decode_slot(encoded,metadata,slot,capacity,end=length).astype('float64'))
        key,value=planes
        scores=(args['q'][i].reshape(8,4,64).astype('float64')@key.swapaxes(1,2))/8
        weights=np.exp(scores-scores.max(axis=-1,keepdims=True))
        expect[i]=((weights/weights.sum(axis=-1,keepdims=True))@value).ravel()
    return args,expect

def test(device,root,phase,cap):
    m=json.loads((root/phase['path']).read_text())
    a,b=[next(k for k in m['kernels'].values() if k['kind']==name)
         for name in ('attention_partial','attention_merge')]
    for k in (a,b):assert digest(root/k['path'])==k['sha256']
    with device.load(root/a['path']) as partial,device.load(root/b['path']) as merge:
        sig=partial.manifest['arguments']
        args,expected=fixture(sig,phase['rows'],cap)
        buffers={k:device.from_numpy(v) for k,v in args.items()}
        out=device.empty((expected.size,),'float32')
        try:
            partial.launch(*(buffers[x['name']] for x in sig))
            assert [x['name'] for x in merge.manifest['arguments']]==['parts','out','enabled']
            merge.launch(buffers['out'],out,buffers['enabled'])
            actual=out.to_numpy().reshape(expected.shape)
            err=abs(actual-expected)
            return dict(rows=phase['rows'],splits=a['parameters']['splits'],partial=a['sha256'],
                        merge=b['sha256'],total=actual.size,max_abs=float(err.max()),
                        rms=float(np.sqrt(np.mean(err**2))),
                        mismatches=int(np.count_nonzero(~np.isclose(actual,expected,rtol=.02,atol=.02))),
                        masked_nonzero=int(np.count_nonzero(actual[args['enabled']==0])))
        finally:
            out.release()
            for buf in buffers.values():buf.release()

for root in map(Path,sys.argv[1:]):
    program=read_program(root)
    assert program['max_context']==40960
    meta=dict(protocol='sealkv-ragged-merge-fp64',program_sha256=digest(root/'program.json'),checks=[])
    rec=Recorder('build/phase-diagnostics/merged',meta,kind='diagnostic',
                 dependency_sources={'tensor':Path('../tensor')},
                 change='Check exact partial and merge binaries together on ragged, nonzero BF16 ring, means and scales against unsplit FP64 reference')
    status='failed'
    print(rec.id,root,flush=True)
    try:
        rec.artifact(__file__,Path(__file__).name)
        rec.program(root)
        with tx.Device() as device:
            meta['device']=device.info['name']
            for phase in program['phases']:
                if phase['phase']!='decode':continue
                check=test(device,root,phase,program['max_context'])
                meta['checks'].append(check)
                print(check['rows'],check['splits'],check['max_abs'],check['rms'],check['mismatches'],flush=True)
        assert all(not c['mismatches'] and not c['masked_nonzero'] for c in meta['checks'])
        status='passed'
    finally:
        rec.update(dict(metadata=meta,results=[]),final=True,status=status)
