# DSL implementation SHA256: 3b0c646903de09c0a91a0cc0a45859d0298862f2247f560319c799ae6852f00a
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'attention_kv', 'parameters': {'capacity': 2176, 'chunk': 2048, 'eps': 1e-06, 'slots': 8, 'theta': 10000000.0}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'kv_chunk', 'identifier': 'attention.cuda.prefill', 'kind': 'attention_kv', 'module': 'akas.ops.attention.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [5, 6], 8, 256)}
