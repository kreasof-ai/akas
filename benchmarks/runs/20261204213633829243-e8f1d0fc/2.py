from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: 1c3e970e7876836ecc20c0fd1eabfd9fd1d9bdb1222c374886304cca1fe0ff17
from qwen4_dense_prototype import split_qsa

def tensor_export():
    return {"kernel": split_qsa(KernelSpec(kind='split_qsa', parameters={'slots': 4, 'chunk': 1, 'pool': 8, 'capacity': 100, 'selected': 67, 'splits': 4}, contract='block-fp8', phase='decode'), {})}
