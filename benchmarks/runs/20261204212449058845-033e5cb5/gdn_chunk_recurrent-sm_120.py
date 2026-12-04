# DSL implementation SHA256: 9863d39c1f1bb6c5c0c216a099b2263a8ab3cf52deda884502f635121b2b3979
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'gdn_chunk_recurrent', 'parameters': {'chunk': 65, 'heads': 4, 'key': 128, 'pool': 5, 'slots': 2, 'tile': 32, 'value': 128}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['value_tile', 'threads', 'stages'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'chunk_recurrent', 'identifier': 'gdn.cuda.prefill:chunk-recurrent', 'kind': 'gdn_chunk_recurrent', 'module': 'akas.ops.gdn.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
