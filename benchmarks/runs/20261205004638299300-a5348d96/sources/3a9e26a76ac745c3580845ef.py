# DSL implementation SHA256: fbf7daa475d386a0d06011401ef19927edaef58fdf182480cf2128619e36ca78
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'hyper_update_norm', 'parameters': {'count': 4, 'eps': 1e-06, 'injection_offset': 256, 'injection_width': 288, 'r': 32768, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['threads'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'hyper_update_norm', 'identifier': 'qwen4.hyper-update-norm', 'kind': 'hyper_update_norm', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
