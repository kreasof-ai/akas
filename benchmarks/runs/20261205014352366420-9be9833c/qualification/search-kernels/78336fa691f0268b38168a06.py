# DSL implementation SHA256: 596c335b338907cd0700c922aec526de3198a529bd29634c0a80c58a58633444
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_compress', 'parameters': {'chunk': 2048, 'dim': 128, 'eps': 1e-06, 'groups': 544, 'pool': 256, 'ratio': 4, 'slots': 8, 'theta': 10000000.0}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_compress', 'identifier': 'qwen4.qsa_compress', 'kind': 'qsa_compress', 'module': 'akas.ops.qwen4.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
