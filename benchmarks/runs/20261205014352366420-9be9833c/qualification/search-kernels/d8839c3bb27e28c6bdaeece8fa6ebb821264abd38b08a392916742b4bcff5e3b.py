# DSL implementation SHA256: ad72c2538e7d8c48551db0f5d7dfe7d1126562d94ef61b965ac932608509253d
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'last_rows', 'parameters': {'chunk': 2048, 'slots': 8, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'chunk_last_rows', 'identifier': 'sequence.cuda.prefill', 'kind': 'last_rows', 'module': 'akas.ops.sequence.kernel', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
