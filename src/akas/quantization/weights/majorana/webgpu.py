"""WebGPU bindings for the native Majorana 1 packed experts."""

from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES

IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "webgpu")


def decode(spec, schedule):
    """Decode native Majorana trellis banks into compact FP16 scratch."""
    from .kernel import decode as implementation

    return implementation(spec, schedule, provider="webgpu")


def bind(shape, **options):
    """Native trellis weights require the decode operation, not scalar reads."""
    from akas.quantization.formats import Codec

    storage = FORMAT.storage(shape, provider="webgpu", **options)

    def read(encoded, row, column):
        raise ValueError("native Majorana weights require majorana_decode_experts")

    return Codec(storage, read)
