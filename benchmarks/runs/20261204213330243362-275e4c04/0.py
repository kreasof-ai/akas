from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: 02aaaf7454db892ad13d19fb9c9e5813ae652040dd3423882bcd1ec8dc99c16c
from qwen4_dense_prototype import streamed_bf16

def tensor_export():
    return {"kernel": streamed_bf16(KernelSpec(kind='bf16_linear', parameters={'r': 2048, 'k': 2048, 'o': 8192}, contract='block-fp8', phase='prefill'), {'stages': 3, 'tile': [64, 128, 64]})}
