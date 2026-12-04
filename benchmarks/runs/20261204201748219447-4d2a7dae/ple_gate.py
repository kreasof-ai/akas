# DSL implementation SHA256: 963fcf0cd1ec7b50205716a1970816a81aa4fee9b6a9a7aaf4c7a4184ac00307
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'ple_gate', 'parameters': {'eps': 1e-06, 'groups': 4, 'r': 2048, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'parallel_ple_gate', 'identifier': 'qwen4.ple_gate:parallel', 'kind': 'ple_gate', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
