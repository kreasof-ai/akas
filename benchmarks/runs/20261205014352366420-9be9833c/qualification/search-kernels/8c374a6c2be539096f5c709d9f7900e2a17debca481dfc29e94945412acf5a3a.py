# DSL implementation SHA256: 53eab499d460be23475098d81cf95608a94b31b5a0d11ca85a70297ca258d681
from akas.compilation.transforms.state import make_kernel

def tensor_export():
    return {"kernel": make_kernel('akas.kernels.definition', 'define', [{'contract': 'block-fp8', 'kind': 'argmax', 'parameters': {'r': 8, 'vocab': 248320}, 'phase': 'prefill'}, {}, {'provider': 'cuda', 'target': 'sm_89'}, {'axes': [], 'contract': 'block-fp8', 'defaults': {}, 'factory': 'native_argmax', 'identifier': 'vocabulary.cuda.decode', 'kind': 'argmax', 'module': 'akas.ops.vocabulary.kernel', 'phase': 'forward', 'provider': 'cuda', 'semantic_keys': None, 'targets': []}], [2], 8, 256)}
