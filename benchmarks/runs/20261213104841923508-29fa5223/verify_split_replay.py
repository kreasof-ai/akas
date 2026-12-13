from pathlib import Path
import json
import sys
import numpy as np
import tensor as tx
from akas.benchmarking.history import Recorder
from akas.benchmarking.provenance import digest
from akas.validation import mapped_validation

bundle = Path(sys.argv[1]) if len(sys.argv)>1 else Path('../akas/build/lfm25-sealkv-replay32')
reference_only='--reference' in sys.argv
fixed = Path('build/compile-history/runs/20261213100504343724-b2cf8e15')
program = json.loads((bundle/'program.json').read_text())
meta = dict(protocol='split-attention-correctness', program_sha256=digest(bundle/'program.json'),
            build=fixed.name, checks=[], repeats=4)
r = Recorder('build/compile-history',meta,dependency_sources={'tensor':Path('../tensor')},
             kind='diagnostic',change='Validate full-context grouped reference candidates' if reference_only else 'Validate exact replay binaries at full context')
print('RUN',r.id,flush=True)
status='failed'
try:
    r.artifact(__file__,Path(__file__).name)
    with tx.Device() as device:
        meta['device']=device.info['name']
        for phase in program['phases']:
            if not Path(phase['path']).stem.startswith('decode-'):
                continue
            d=json.loads((bundle/phase['path']).read_text())
            entry=next(x for x in d['kernels'].values() if x['kind']=='attention_partial')
            p=entry['parameters']
            rows=p['r']
            paths=[('deployed',bundle/entry['path'])]
            if reference_only:
                prefix={1:'49b0fbd85e11',2:'38817e4d4df9',4:'47eff3155df4',8:'988c8ec99d7e',16:'2762850e8654',32:'151699ec01c8'}[rows]
                paths=[('reference',next((bundle/'search-kernels').glob(prefix+'*.tbin')))]
            elif rows==1 and len(sys.argv)==1:
                for prefix in ('ca74b570c75e','49b0fbd85e11'):
                    paths.extend([('before', next((bundle/'search-kernels').glob(prefix+'*.tbin'))),
                                  ('after',fixed/(prefix+'.tbin'))])
            case=None
            for label,path in paths:
                with device.load(path) as kernel:
                    sig=kernel.manifest['arguments']
                    if case is None:
                        case=mapped_validation('attention_partial',p,sig,([1,2,3,4,6],rows,32))
                    record=dict(label=label,rows=rows,sha256=digest(path),splits=p['splits'],path=str(path),stable=True)
                    meta['checks'].append(record)
                    buffers={name:device.from_numpy(x) for name,x in case.arguments.items()}
                    try:
                        for i in range(meta['repeats']):
                            kernel.launch(*(buffers[x['name']] for x in sig))
                            actual=buffers['out'].to_numpy()
                            if i==0:
                                first=actual
                            else:
                                record['stable'] &= actual.tobytes()==first.tobytes()
                        expected=case.expected['out']
                        record['max_abs']=float(np.max(np.abs(first-expected)))
                        matched=np.isclose(first,expected,atol=case.atol,rtol=case.rtol)
                        record['mismatches']=int((~matched).sum())
                        record['total']=int(first.size)
                        if label=='before':
                            before=first
                        elif label=='after':
                            record['bitwise']=before.tobytes()==first.tobytes()
                        print(record,flush=True)
                    finally:
                        for b in buffers.values(): b.release()
            del case
    assert len(meta['checks'])==(6 if len(sys.argv)>1 else 10)
    assert all(x['stable'] and not x['mismatches'] and x.get('bitwise',True) for x in meta['checks'])
    status='passed'
finally:
    r.update(dict(metadata=meta,results=[]),final=True,status=status)
