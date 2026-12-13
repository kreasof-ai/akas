"""GPU qualification for incremental compilation and ragged tail dispatch."""
import json
from pathlib import Path
from dataclasses import dataclass
import tensor
from akas.benchmarking.history import Recorder
from akas.compilation.compile import compile_program
from akas.graph import Graph
from akas.execution.executor import Executor
from akas.compilation.phases import prefill_portfolio

@dataclass
class Config:
    vocab:int=1024
class Checkpoint:
    config=Config()
    def upload(self,device,**kw):return {}

def definition(checkpoint, *,rows,chunk,**options):
    g=Graph(contract="reference")
    tokens=g.buffer("tokens",(rows*chunk,),"int32",role="input")
    lengths=g.buffer("lengths",(rows,),"int32",role="input")
    if chunk==1:
        return g.bind_requests(inputs=dict(tokens="tokens",lengths="lengths"),prediction="tokens")
    positions=g.buffer("positions",(rows,),"int32",role="input")
    rows_out=g.buffer("row_positions",(rows*chunk,),"int32",role="output")
    active=g.buffer("enabled",(rows*chunk,),"int32",role="output")
    out=g.buffer("last",(rows,),"int32",role="output")
    g("chunk_controls",dict(r=rows,chunk=chunk),positions,lengths,rows_out,active)
    g("chunk_last",dict(r=rows,chunk=chunk,c=1,input_dtype="int32"),tokens,out,lengths)
    return g.bind_requests(inputs=dict(tokens="tokens",lengths="lengths",positions="positions"),prediction="last",features=dict(row_positions="row_positions",enabled="enabled"),prefill_features=("row_positions","enabled"))
meta=dict(runtime="akas",protocol="dynamic-dispatch-qualification",provider="cuda",comparator_run_id=None)
rec=Recorder("build/incremental-history",meta,dependency_sources={"tensor":Path("../tensor")},kind="diagnostic",change="Verify exact CUDA operation timing cache hits and cache conditioning binary reuse when extending dynamic control graph")
print("RUN",rec.id)
rec.artifact(__file__,"check.py")
base=Path("build/dynamic-fixture")/rec.id
status="failed"
try:
    with tensor.Device() as device:
        meta["device"]=device.info
        short,full=base/"short",base/"full"
        opts=dict(max_requests=2,max_context=131072)
        kwargs=dict(checkpoint=Checkpoint(),definition=definition,device=device,
                    latency_history=base/"latency",search_settings=dict(cover_implementations=True,cache_working_set_bytes=128*1024**2),**opts)
        first=compile_program(out=short,dynamic_prefill=dict(max_chunk=128),**kwargs)
        existing={p.name:p for p in (short/"search-cache").glob("*.op.json")}
        assert existing
        long=compile_program(out=full,dynamic_prefill=True,reuse_from=[short],**kwargs)
        for name,path in existing.items():
            assert path.samefile(full/"search-cache"/name)
        meta["shared_qualified_ops"]=len(existing)
        meta["all_qualified_ops"]=len(list((full/"search-cache").glob("*.op.json")))
        ops = [op for row in long["phases"] if row["phase"]=="prefill"
               for op in json.loads((full/row["path"]).read_text())["tuning"]["operations"]]
        hits = [op for op in ops if op["cache_hit"]]
        meta["cache_hits"]=len(hits)
        print("Cache hits:", len(hits), "of",len(ops), "qualified:", meta["all_qualified_ops"])
        assert len(hits)==len(existing)==8 and len(ops)==meta["all_qualified_ops"]==20
        assert all(op["cache_hit"]==(op["parameters"]["chunk"]<=128) for op in ops)
        for binary in (short/"measurement-working-set").glob("*.tbin"):
            assert binary.samefile(full/"measurement-working-set"/binary.name)
            assert not binary.with_suffix(".py").samefile(full/"measurement-working-set"/binary.with_suffix(".py").name)
        seen=[]
        def on_chunk(slots,seqs,frame):
            if frame.chunk==1:return
            positions=frame.feature("row_positions").to_numpy()
            active=frame.feature("enabled").to_numpy()
            start=int(executor.positions[slots[0]])-len(seqs[0])
            assert positions[:len(seqs[0])].tolist()==list(range(start,start+len(seqs[0])))
            assert sum(active)==len(seqs[0])
            seen.append([frame.chunk,start,len(seqs[0])])
        executor=Executor.from_program(Checkpoint(),full,device)
        try:
            chunks=[row[1] for row in prefill_portfolio(True,**opts) if row[1]>1]
            for chunk in chunks:
                slot=executor.admit()
                assert executor.prefill([slot],[[3]*(chunk-2)+[99]],on_chunk=on_chunk)==[99]
                executor.release(slot)
            a,b=executor.admit(),executor.admit()
            assert executor.prefill([a,b],[[1]*8208+[77],[1]*15+[88]],on_chunk=on_chunk)==[77,88]
            assert seen==[[n,0,n-1] for n in chunks]+[[8192,0,8192],[16,0,16],[32,8192,17]],seen
            meta["dispatch"]=seen
            print(meta["shared_qualified_ops"],meta["all_qualified_ops"],seen)
        finally: executor.close()
        rec.program(full)
        status="passed"
finally:
    rec.update(dict(metadata=meta,results=[]),final=True,status=status)
