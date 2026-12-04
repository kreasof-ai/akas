# DSL implementation SHA256: 272a55092f2beba47538a44b5815fd26018b235a5e3394d390b8f28c587e7d34
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'gdn_conv', 'parameters': {'chunk': 33, 'commit': False, 'slots': 9}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'prefill_conv', 'identifier': 'gdn.cuda.prefill', 'kind': 'gdn_conv', 'module': 'akas.ops.gdn.kernel', 'phase': 'prefill', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [3], 9, 18)}
