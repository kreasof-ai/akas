# DSL implementation SHA256: d048af6333c9cff980965ae51afccef0745a08c0da5bf5c1d52f93026bb73d23
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'expert_pack', 'parameters': {'experts': 256, 'k': 2048, 'max_block_m': 32, 'r': 64, 'top': 8}, 'phase': 'prefill'}, {'min_blocks': 1}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['min_blocks'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'pack_experts', 'identifier': 'moe.cuda.pack:reference', 'kind': 'expert_pack', 'module': 'akas.ops.moe.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': ['r', 'k', 'experts', 'top', 'routed_input', 'max_block_m'], 'targets': []})}
