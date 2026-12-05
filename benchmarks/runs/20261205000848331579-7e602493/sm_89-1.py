from akas.kernels.spec import KernelSpec
# DSL implementation SHA256: d06f3570716c522f07ccbec2ed427c33d1d423f898cd9d0e3722d0b0d6233e87
from qwen4_dense_prototype import lossless_panel_gemv

def tensor_export():
    return {"kernel": lossless_panel_gemv(KernelSpec(kind='bf16_linear', parameters={'r': 1, 'k': 2048, 'o': 8192, 'spills': 1758}, contract='reference', phase='forward'), {'threads': 128, 'vector': 8})}
