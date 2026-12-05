# DSL implementation SHA256: a8877aee190a73ee31c64b7ed0a146af68cef278a2fe872ca501b892288cf059
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_score', 'parameters': {'budget': 2048, 'chunk': 1, 'dim': 128, 'groups': 544, 'pool': 256, 'ratio': 4, 'slots': 128}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['groups_per_block', 'threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_score', 'identifier': 'qwen4.qsa_score', 'kind': 'qsa_score', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
