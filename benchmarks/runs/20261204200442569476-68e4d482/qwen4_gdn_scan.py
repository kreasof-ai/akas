# DSL implementation SHA256: 9efcdc55ce1a1a1220f87b3f8362d47431fa179bbae18c66ec16c1425cba2d44
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'qwen4_gdn_scan', 'parameters': {'chunk': 65, 'heads': 32, 'key': 128, 'pool': 4, 'slots': 3, 'value': 128}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['rows_per_warp'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'warp_gdn_scan', 'identifier': 'qwen4.qwen4_gdn_scan:warp', 'kind': 'qwen4_gdn_scan', 'module': 'akas.ops.qwen4.cuda', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
