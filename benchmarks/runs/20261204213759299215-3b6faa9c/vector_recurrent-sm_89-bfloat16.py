from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: c19d1cf89ff10c300ffe16f8452ca9dc5c631203c0698053af227321f88456c1
from qwen4_dense_prototype import vector_recurrent

def tensor_export():
    return {"kernel": vector_recurrent(KernelSpec(kind='vector_recurrent', parameters={'slots': 4, 'pool': 8, 'heads': 4, 'key': 128, 'value': 128, 'state_dtype': 'bfloat16'}, contract='block-fp8', phase='decode'), {})}
