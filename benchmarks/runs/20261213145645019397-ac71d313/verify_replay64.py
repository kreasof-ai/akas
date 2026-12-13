from pathlib import Path
import json
import sys
import numpy as np
import tensor as tx
from akas.benchmarking.history import Recorder
from akas.benchmarking.provenance import digest
from akas.validation import mapped_validation

bundle = Path(sys.argv[1])
fixed = Path('build/phase-diagnostics/candidates/runs')/sys.argv[2]
program = json.loads((bundle/'program.json').read_text())
build=json.loads((fixed/'run.json').read_text())
assert build['status']=='passed' and digest(bundle/'program.json')==build['metadata']['program_sha256']
meta = dict(protocol='split-attention-correctness', program_sha256=digest(bundle/'program.json'),
            build=fixed.name, checks=[], repeats=4)
r = Recorder('build/phase-diagnostics/candidates',meta,dependency_sources={'tensor':Path('../tensor')},
             kind='diagnostic',change='Validate exact split-budget candidate binaries at full context')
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
            assert p['splits']==(128 if 'span320' in bundle.name and rows>=8 else min(64,2048//(rows*p['kh'])))
            assert digest(bundle/entry['path'])==entry['sha256']
            case=None
            for label,path in paths:
                with device.load(path) as kernel:
                    sig=kernel.manifest['arguments']
                    if case is None:
                        case=mapped_validation('attention_partial',p,sig,([1,2,3,4,6],rows,program['max_requests']))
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
                        finite=np.isfinite(expected)
                        record['max_abs']=float(np.max(np.abs(first[finite]-expected[finite])))
                        matched=np.isclose(first,expected,atol=case.atol,rtol=case.rtol)
                        record['mismatches']=int((~matched).sum())
                        record['total']=int(first.size)
                        print(record,flush=True)
                    finally:
                        for b in buffers.values(): b.release()
            del case
    assert {x['rows'] for x in meta['checks']}=={1,2,4,8,16,32,64}
    assert all(x['stable'] and not x['mismatches'] for x in meta['checks'])
    status='passed'
finally:
    r.update(dict(metadata=meta,results=[]),final=True,status=status)
