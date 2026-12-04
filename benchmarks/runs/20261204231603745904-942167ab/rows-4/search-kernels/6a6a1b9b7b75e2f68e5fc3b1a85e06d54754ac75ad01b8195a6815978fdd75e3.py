# DSL implementation SHA256: d97d106ef35e5b0a16ef28196d19cc42bd8d419fcb908c13389e4aac7a571d13
from akas.kernels.definition import define

def tensor_export():
    return {"kernel": define({'contract': 'block-fp8', 'kind': 'hyper_project_mix', 'parameters': {'count': 4, 'k': 256, 'r': 4, 'width': 2048}, 'phase': 'decode'}, {'threads': 128, 'vector': 4}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': ['threads', 'vector'], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'hyper_project_mix_gemv', 'identifier': 'qwen4.hyper-project-mix:gemv', 'kind': 'hyper_project_mix', 'module': 'akas.ops.qwen4.cuda', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []})}
