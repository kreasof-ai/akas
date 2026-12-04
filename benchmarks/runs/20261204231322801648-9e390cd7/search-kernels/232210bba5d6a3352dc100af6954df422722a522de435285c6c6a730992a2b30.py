# DSL implementation SHA256: d048af6333c9cff980965ae51afccef0745a08c0da5bf5c1d52f93026bb73d23
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'expert_tile_map', 'parameters': {'experts': 256, 'max_block_m': 32, 'r': 64, 'top': 8}, 'phase': 'prefill'}, {'parallel_tiles': False}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['parallel_tiles'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'expert_tile_map', 'identifier': 'moe.cuda.parallel_tile_map', 'kind': 'expert_tile_map', 'module': 'akas.ops.moe.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': ['r', 'experts', 'top', 'max_block_m'], 'targets': []})}
