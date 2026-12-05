# DSL implementation SHA256: d048af6333c9cff980965ae51afccef0745a08c0da5bf5c1d52f93026bb73d23
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'expert_partial', 'parameters': {'block_m': 64, 'compact': True, 'experts': 256, 'k': 512, 'o': 2048, 'output_dtype': 'bfloat16', 'partitions': 1, 'r': 32768, 'routed_input': True, 'top': 8}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['columns', 'threads', 'stages', 'activation_vector', 'min_blocks', 'combined_scales', 'mma_orientation'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'bucketed', 'identifier': 'moe.pipeline', 'kind': 'expert_partial', 'module': 'akas.ops.moe.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': ['r', 'k', 'o', 'experts', 'top', 'routed_input', 'partitions', 'block_m', 'compact', 'hopper', 'resident_weights'], 'targets': []})}
