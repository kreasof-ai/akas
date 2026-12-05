from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: 7f7435eb254f6399c6666855c38791da43825a0b169711904692098c437289b6
from qwen4_tma_trial import tma_bf16

def tensor_export():
    return {"kernel": tma_bf16(KernelSpec(kind='bf16_linear', parameters={'r': 2048, 'k': 2048, 'o': 8192}, contract='block-fp8', phase='prefill'), {'stages': 3, 'threads': 128, 'tile': [64, 128, 64]})}
