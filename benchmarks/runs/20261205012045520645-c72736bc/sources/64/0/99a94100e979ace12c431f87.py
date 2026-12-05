# DSL implementation SHA256: 2ea2741ed0a951539c3a44d7c1cd04b2c6f53f4eae015ad1d790fd1d8fe8e85a
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_partial', 'parameters': {'capacity': 2176, 'chunk': 1, 'pool': 256, 'selected': 2051, 'slots': 64, 'splits': 2}, 'phase': 'decode'}, {'tokens': 16}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['tokens'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_partial', 'identifier': 'qwen4.qsa_attention:split', 'kind': 'qsa_partial', 'module': 'akas.ops.qwen4.cuda', 'phase': 'decode', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
