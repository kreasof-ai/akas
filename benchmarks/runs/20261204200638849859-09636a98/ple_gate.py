# DSL implementation SHA256: f095e8455fa5933cf1d57b8e10a9399cc245435441cc817015554f7f4f34298e
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'ple_gate', 'parameters': {'eps': 1e-06, 'groups': 4, 'r': 64, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'parallel_ple_gate', 'identifier': 'qwen4.ple_gate:parallel', 'kind': 'ple_gate', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
