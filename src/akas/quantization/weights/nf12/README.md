# NF12 Weights

Lossless 12-bit encoding of BF16 matrices, following the public NF12
specification: a tiled 16x64 super-atom layout, one exponent base per matrix,
and an escape table for groups outside the 16-exponent window.

| File | Purpose |
| --- | --- |
| [__init__.py](__init__.py) | Public `FORMAT` export. |
| [definition.py](definition.py) | Storage layout and registration. |
| [kernel.py](kernel.py) | TileLang scalar and tile readers. |
| [cuda.py](cuda.py) | CUDA binding and dequantization factory. |
| [webgpu.py](webgpu.py) | Explicit unsupported backend declaration. |
| [hip.py](hip.py) | Explicit unsupported backend declaration. |
| [validation.py](validation.py) | Independent NumPy encoder/decoder and tests. |
