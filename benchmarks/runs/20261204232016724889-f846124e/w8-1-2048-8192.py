from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: 1d0dcb247ef6b0df4085073102138c3344767d3ebaa4791e85569f0b28ed4df8
from qwen4_dense_prototype import vector_w8

def tensor_export():
    return {"kernel": vector_w8(KernelSpec(kind='bf16_linear', parameters={'r': 1, 'k': 2048, 'o': 8192}, contract='reference', phase='forward'), {'threads': 128, 'vector': 8})}
