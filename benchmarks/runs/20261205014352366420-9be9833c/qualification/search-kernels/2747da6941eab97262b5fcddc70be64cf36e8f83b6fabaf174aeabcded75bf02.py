# DSL implementation SHA256: a8877aee190a73ee31c64b7ed0a146af68cef278a2fe872ca501b892288cf059
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_select_scores', 'parameters': {'budget': 2048, 'chunk': 1, 'dim': 128, 'groups': 544, 'pool': 256, 'ratio': 4, 'slots': 128}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_select_scores', 'identifier': 'qwen4.qsa_select_scores', 'kind': 'qsa_select_scores', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
