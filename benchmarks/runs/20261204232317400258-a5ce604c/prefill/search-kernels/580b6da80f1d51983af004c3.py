# DSL implementation SHA256: 4b2c854043d76c8855979e5d522ba457d28de20f1bbd0c596db1937d1e681d1b
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'gdn_chunk_factors', 'parameters': {'chunk': 64, 'heads': 32, 'key': 128, 'pool': 32, 'slots': 2, 'state_dtype': 'bfloat16', 'tile': 32, 'value': 128}, 'phase': 'prefill'}, {'blocked_inverse': True, 'threads': 128}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads', 'blocked_inverse'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'chunk_factors', 'identifier': 'gdn.cuda.prefill:chunk-factors', 'kind': 'gdn_chunk_factors', 'module': 'akas.ops.gdn.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
