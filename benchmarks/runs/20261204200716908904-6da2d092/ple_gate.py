# DSL implementation SHA256: 85649d5c31f8155f27b3fb8c0c967e0e535b2fb0f2b24cf33a7c75a0597d8d5e
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'ple_gate', 'parameters': {'eps': 1e-06, 'groups': 4, 'r': 64, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'parallel_ple_gate', 'identifier': 'qwen4.ple_gate:parallel', 'kind': 'ple_gate', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
