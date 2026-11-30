import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import tensor
from akas.benchmarking.session import Session
from akas.benchmarking.workload import synthetic_prompts, prompt_digest
from akas.execution.executor import Executor
from akas.models.inkling2.model import Inkling2Mini

root = Path("build/inkling-2-mini")
bundle = root / "beam" / sys.argv[1]
os.environ.setdefault("TENSOR_NVRTC_HOME", str(Path("build/nvrtc-12.9").resolve()))
checkpoint = Inkling2Mini.checkpoint_type(
    Path("build/checkpoints/inkling-2-mini"), tokenizer=False
)
with tensor.Device(provider="cuda") as device:
    executor = Executor.from_program(checkpoint, bundle, device)
    for batch in (1, 4, 16, 64):
        prompts = synthetic_prompts(executor.config.vocab, batch, 2048)
        with Session(executor, batch=batch, chunk=2048) as session:
            for rep in range(4):
                session.reset()
                device.synchronize()
                start = perf_counter()
                first = session.prefill(prompts)
                device.synchronize()
                middle = perf_counter()
                last = session.decode(127)
                device.synchronize()
                end = perf_counter()
                assert len(first) == len(last) == batch
                assert all(executor.positions[slot] == 2175 for slot in session.slots)
                print(json.dumps(dict(bundle=bundle.name, batch=batch, repetition=rep,
                                      prompt_digest=prompt_digest(prompts),
                                      output_endpoints_digest=hashlib.sha256(str((first,last)).encode()).hexdigest(),
                                      prefill_seconds=middle-start, decode_seconds=end-middle)),
                      flush=True)
    executor.close()
