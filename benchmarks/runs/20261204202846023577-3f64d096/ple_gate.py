# DSL implementation SHA256: f299bdcde6673f92f2dbdefd74053ee56a6c2a6a755ed17bb3bdca488fbb8efa
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'ple_gate', 'parameters': {'eps': 1e-06, 'groups': 4, 'r': 2048, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'parallel_ple_gate', 'identifier': 'qwen4.ple_gate:parallel', 'kind': 'ple_gate', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
