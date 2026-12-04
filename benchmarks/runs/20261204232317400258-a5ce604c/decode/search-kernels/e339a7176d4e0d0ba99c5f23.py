# DSL implementation SHA256: 4b2c854043d76c8855979e5d522ba457d28de20f1bbd0c596db1937d1e681d1b
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'gdn_mapped_recurrent', 'parameters': {'heads': 32, 'key': 128, 'pool': 32, 'slots': 16, 'state_dtype': 'bfloat16', 'value': 128}, 'phase': 'decode'}, {'rows_per_warp': 4, 'warps': 4}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['rows_per_warp', 'warps'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'vector_recurrent', 'identifier': 'gdn.cuda.decode:vector-recurrent', 'kind': 'gdn_mapped_recurrent', 'module': 'akas.ops.gdn.cuda', 'phase': 'decode', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
