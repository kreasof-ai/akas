# DSL implementation SHA256: fbf7daa475d386a0d06011401ef19927edaef58fdf182480cf2128619e36ca78
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'hyper_project_mix', 'parameters': {'count': 4, 'k': 256, 'r': 32768, 'width': 2048}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_120'}, {'axes': ['tile', 'stages'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'hyper_project_mix', 'identifier': 'qwen4.hyper-project-mix', 'kind': 'hyper_project_mix', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
