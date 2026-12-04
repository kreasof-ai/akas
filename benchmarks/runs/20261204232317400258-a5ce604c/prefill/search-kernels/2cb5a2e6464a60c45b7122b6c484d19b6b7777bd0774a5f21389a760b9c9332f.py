# DSL implementation SHA256: 4b2c854043d76c8855979e5d522ba457d28de20f1bbd0c596db1937d1e681d1b
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'gdn_chunk_recurrent', 'parameters': {'chunk': 64, 'heads': 32, 'key': 128, 'pool': 32, 'slots': 2, 'state_dtype': 'bfloat16', 'tile': 32, 'value': 128}, 'phase': 'prefill'}, {'stages': 1, 'threads': 128, 'value_tile': 32}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['value_tile', 'threads', 'stages'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'chunk_recurrent', 'identifier': 'gdn.cuda.prefill:chunk-recurrent', 'kind': 'gdn_chunk_recurrent', 'module': 'akas.ops.gdn.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
