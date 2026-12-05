# DSL implementation SHA256: 17b83e520eabc9a800377a8c746db0f1c01b3f603f2f5e18ff53e4d32fc87514
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'token_feedback', 'parameters': {'advance': False, 'rows': 128}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': '*', 'defaults': {}, 'factory': 'token_feedback', 'identifier': 'control.feedback', 'kind': 'token_feedback', 'module': 'akas.ops.control.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
