# DSL implementation SHA256: 6bcd2c2c77b9a713f8caa2001ef3dac6e165ecff6038d7aa9152542bce4874d9
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_select_scores', 'parameters': {'budget': 2048, 'chunk': 1, 'dim': 128, 'groups': 544, 'pool': 5, 'ratio': 4, 'slots': 4}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_select_scores', 'identifier': 'qwen4.qsa_select_scores', 'kind': 'qsa_select_scores', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
