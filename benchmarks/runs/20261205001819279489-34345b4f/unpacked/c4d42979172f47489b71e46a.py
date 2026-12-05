# DSL implementation SHA256: d048af6333c9cff980965ae51afccef0745a08c0da5bf5c1d52f93026bb73d23
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'expert_tiles', 'parameters': {'block_m': 32, 'compact': True, 'experts': 256, 'r': 2048, 'top': 8}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'tiles', 'identifier': 'moe.pipeline', 'kind': 'expert_tiles', 'module': 'akas.ops.moe.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
