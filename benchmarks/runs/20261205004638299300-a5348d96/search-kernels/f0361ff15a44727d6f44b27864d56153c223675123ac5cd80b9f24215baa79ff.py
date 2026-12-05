# DSL implementation SHA256: bf61e76aad86798bc01c4ea554ac2eafebfa0fd4801b9a80181cee33f2980109
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'attention', 'parameters': {'capacity': 2176, 'chunk': 2048, 'slots': 16}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'native', 'identifier': 'attention.cuda.prefill', 'kind': 'attention', 'module': 'akas.ops.attention.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [1, 2, 4], 16, 256)}
