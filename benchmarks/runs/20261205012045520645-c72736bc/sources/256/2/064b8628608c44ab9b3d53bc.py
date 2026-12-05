# DSL implementation SHA256: 596c335b338907cd0700c922aec526de3198a529bd29634c0a80c58a58633444
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_attention', 'parameters': {'capacity': 2176, 'chunk': 1, 'pool': 256, 'selected': 2051, 'slots': 256}, 'phase': 'decode'}, {'threads': 128, 'tile_tokens': 32}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['tile_tokens', 'threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_attention', 'identifier': 'qwen4.qsa_attention', 'kind': 'qsa_attention', 'module': 'akas.ops.qwen4.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
