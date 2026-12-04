# DSL implementation SHA256: d97d106ef35e5b0a16ef28196d19cc42bd8d419fcb908c13389e4aac7a571d13
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'hyper_update_norm', 'parameters': {'count': 4, 'eps': 1e-06, 'injection_offset': 256, 'injection_width': 288, 'r': 8192, 'width': 2048}, 'phase': 'prefill'}, {'threads': 256}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'hyper_update_norm', 'identifier': 'qwen4.hyper-update-norm', 'kind': 'hyper_update_norm', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
