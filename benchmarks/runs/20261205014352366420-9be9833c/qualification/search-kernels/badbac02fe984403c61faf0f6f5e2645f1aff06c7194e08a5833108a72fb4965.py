# DSL implementation SHA256: b077ec36139109687f39b733b4c881ab6a83994d61f9bfaaff4316816e2ad208
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'advance', 'parameters': {'chunk': 2048, 'slots': 8}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'chunk_advance', 'identifier': 'sequence.cuda.prefill', 'kind': 'advance', 'module': 'akas.ops.sequence.kernel', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [0], 8, 256)}
