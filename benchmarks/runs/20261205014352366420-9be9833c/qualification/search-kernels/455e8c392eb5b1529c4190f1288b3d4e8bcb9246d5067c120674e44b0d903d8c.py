# DSL implementation SHA256: 596c335b338907cd0700c922aec526de3198a529bd29634c0a80c58a58633444
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_qk', 'parameters': {'dim': 128, 'eps': 1e-06, 'heads': 4, 'r': 16384, 'theta': 10000000.0}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_qk', 'identifier': 'qwen4.qsa_qk', 'kind': 'qsa_qk', 'module': 'akas.ops.qwen4.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
