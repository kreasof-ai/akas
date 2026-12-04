from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: 8c9d68aa5b49bf7b3aafcfbb2dca8f32846fd7132770a538b4be6a378948b394
from akas.ops.linear.cuda import vector_gemv_bf16

def tensor_export():
    return {"kernel": vector_gemv_bf16(KernelSpec(kind='bf16_linear', parameters={'r': 4, 'k': 2048, 'o': 8192}, contract='reference', phase='forward'), {'threads': 128, 'vector': 4})}
