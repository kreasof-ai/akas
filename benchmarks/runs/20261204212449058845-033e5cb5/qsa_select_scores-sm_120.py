# DSL implementation SHA256: 029818f6ff735cc6bf5207e500399fc7e001055aa44372082360357ed48ae106
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_select_scores', 'parameters': {'budget': 2048, 'chunk': 1, 'dim': 128, 'groups': 1507, 'pool': 5, 'ratio': 4, 'slots': 3}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_select_scores', 'identifier': 'qwen4.qsa_select_scores', 'kind': 'qsa_select_scores', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
