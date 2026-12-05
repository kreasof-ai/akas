from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: caf1196d7d4602ac0518dde139d24773c16c4f6e654c3e6d504e00a8de703b6e
from qwen4_dense_prototype import lossless_panel_gemv

def tensor_export():
    return {"kernel": lossless_panel_gemv(KernelSpec(kind='bf16_linear', parameters={'r': 4, 'k': 2048, 'o': 248320, 'spills': 52498}, contract='reference', phase='forward'), {'threads': 128, 'vector': 8})}
