from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: c19d1cf89ff10c300ffe16f8452ca9dc5c631203c0698053af227321f88456c1
from qwen4_dense_prototype import merge_qsa

def tensor_export():
    return {"kernel": merge_qsa(KernelSpec(kind='merge_qsa', parameters={'slots': 4, 'chunk': 1, 'pool': 8, 'capacity': 100, 'selected': 67, 'splits': 4}, contract='block-fp8', phase='decode'), {})}
