from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: 1c3e970e7876836ecc20c0fd1eabfd9fd1d9bdb1222c374886304cca1fe0ff17
from qwen4_dense_prototype import vector_recurrent

def tensor_export():
    return {"kernel": vector_recurrent(KernelSpec(kind='vector_recurrent', parameters={'slots': 4, 'pool': 8, 'heads': 4, 'key': 128, 'value': 128, 'state_dtype': 'bfloat16'}, contract='block-fp8', phase='decode'), {})}
