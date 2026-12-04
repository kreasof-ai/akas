# DSL implementation SHA256: 28be88a230000a434e8802c2f639fbe6652fd68576992d96853a68a994af461b
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_partial', 'parameters': {'capacity': 130, 'chunk': 1, 'pool': 8, 'selected': 97, 'slots': 4, 'splits': 4}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['tokens'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_partial', 'identifier': 'qwen4.qsa_attention:split', 'kind': 'qsa_partial', 'module': 'akas.ops.qwen4.cuda', 'phase': 'decode', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
