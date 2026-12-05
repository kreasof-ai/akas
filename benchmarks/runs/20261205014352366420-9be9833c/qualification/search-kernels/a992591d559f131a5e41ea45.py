# DSL implementation SHA256: a620abe4b8bef8e232771ea3c8c95902b3ac88a49731454cbf6228d0a3a3a5d4
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'attention', 'parameters': {'capacity': 2176, 'chunk': 2048, 'slots': 8}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'native', 'identifier': 'attention.cuda.prefill', 'kind': 'attention', 'module': 'akas.ops.attention.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [1, 2, 4], 8, 256)}
