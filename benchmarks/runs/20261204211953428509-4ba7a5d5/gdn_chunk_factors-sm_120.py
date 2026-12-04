# DSL implementation SHA256: dabc557221d05e3446dcbe023eb8a6ffb3462dce8b2d20afbad0ebffcba25f31
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'gdn_chunk_factors', 'parameters': {'chunk': 65, 'heads': 4, 'key': 128, 'pool': 5, 'slots': 2, 'tile': 32, 'value': 128}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'chunk_factors', 'identifier': 'gdn.cuda.prefill:chunk-factors', 'kind': 'gdn_chunk_factors', 'module': 'akas.ops.gdn.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
