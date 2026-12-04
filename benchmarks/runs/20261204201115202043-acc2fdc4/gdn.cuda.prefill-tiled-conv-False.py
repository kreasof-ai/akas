# DSL implementation SHA256: 999c1e7885241e6f92d17428add1972f04e1cb601aedd1afc2144f56e39d7774
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'gdn_conv', 'parameters': {'chunk': 33, 'commit': False, 'slots': 9}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['tokens'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'tiled_prefill_conv', 'identifier': 'gdn.cuda.prefill:tiled-conv', 'kind': 'gdn_conv', 'module': 'akas.ops.gdn.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [3], 9, 18)}
