# DSL implementation SHA256: a556e1cba59f96a6a1c7458d3a698cae680b1d64f4629b8389e6229c6e97fd22
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'bf16_linear', 'parameters': {'k': 2048, 'o': 257, 'r': 4}, 'phase': 'decode'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['vector', 'threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'vector_gemv_bf16', 'identifier': 'linear.cuda.decode:vector-bf16', 'kind': 'bf16_linear', 'module': 'akas.ops.linear.cuda', 'phase': 'decode', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
