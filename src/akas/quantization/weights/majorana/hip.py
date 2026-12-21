"""HIP bindings for native Majorana packed experts."""

from . import kernel as _kernel
from .definition import FORMAT, IMPLEMENTATIONS as _CHOICES


def decode(spec, schedule):
    """Decode native Majorana trellis banks into compact FP16 scratch."""
    return _kernel.decode(spec, schedule, provider="hip")


def bind(shape, **options):
    """Native trellis weights require the decode operation, not scalar reads."""
    from akas.quantization.formats import Codec

    storage = FORMAT.storage(shape, provider="hip", **options)

    def read(encoded, row, column):
        raise ValueError("native Majorana weights require majorana_decode_experts")

    return Codec(storage, read)


AVAILABLE = "hip" in dict(FORMAT.providers)
CAPABILITIES = ("decode",)
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")
