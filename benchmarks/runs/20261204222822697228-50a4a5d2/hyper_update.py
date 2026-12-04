# DSL implementation SHA256: 596c335b338907cd0700c922aec526de3198a529bd29634c0a80c58a58633444
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'hyper_update', 'parameters': {'count': 4, 'injection_offset': 256, 'injection_width': 288, 'r': 17, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'hyper_update', 'identifier': 'qwen4.hyper_update', 'kind': 'hyper_update', 'module': 'akas.ops.qwen4.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
