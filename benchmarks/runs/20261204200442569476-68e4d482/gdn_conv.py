# DSL implementation SHA256: 6ebb9d09da449ef4cfaada69f2d0ec90d3d7a169779d8b38f36e5b2edd9c83dc
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'gdn_conv', 'parameters': {'chunk': 33, 'slots': 3}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['tokens'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'tiled_prefill_conv', 'identifier': 'gdn.cuda.prefill:tiled-conv', 'kind': 'gdn_conv', 'module': 'akas.ops.gdn.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
