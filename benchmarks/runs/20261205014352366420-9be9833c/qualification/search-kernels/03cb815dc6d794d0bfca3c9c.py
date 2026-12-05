# DSL implementation SHA256: 596c335b338907cd0700c922aec526de3198a529bd29634c0a80c58a58633444
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qsa_tail', 'parameters': {'chunk': 2048, 'dim': 128, 'pool': 256, 'ratio': 4, 'slots': 8}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'qsa_tail', 'identifier': 'qwen4.qsa_tail', 'kind': 'qsa_tail', 'module': 'akas.ops.qwen4.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
