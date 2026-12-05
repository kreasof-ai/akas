# DSL implementation SHA256: 906625724043ddd58954280e87f6d7712259d61d5501c2b8931bf8aa360299e5
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'attention_q', 'parameters': {'capacity': 2176, 'eps': 1e-06, 'r': 16384, 'theta': 10000000.0}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'query', 'identifier': 'attention.cuda.decode', 'kind': 'attention_q', 'module': 'akas.ops.attention.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
