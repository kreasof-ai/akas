"""CUDA specializations and shared bindings for SealKV K4V4."""

from akas.quantization.kv.sealkv.definition import FORMAT, IMPLEMENTATIONS as _CHOICES
from akas.quantization.kv.sealkv import kernel as _kernel


def bind(shape, *, chunk=1, value_offset=0, **options):
    from akas.quantization.formats import Codec
    from akas.quantization.kv.sealkv.definition import FORMAT

    if len(shape) != 4:
        raise ValueError("KV access requires [slots, heads, capacity, channels]")
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("KV access requires a positive chunk")
    import tilelang.language as T

    storage = FORMAT.storage(shape, provider="cuda")
    raw = _kernel._read_macro(shape[2], shape[3])

    @T.macro
    def read(encoded, slot, head, position, channel):
        return raw(encoded[0], encoded[1], slot, head, position, channel, 0)

    return Codec(storage, read)


def rht(spec, schedule):
    return _kernel.rht(spec, schedule)


def cache_write(spec, schedule):
    return _kernel.cache_write(spec, schedule)


def seal(spec, schedule):
    return _kernel.seal(spec, schedule)


def attention(spec, schedule):
    return _kernel.attention(spec, schedule)


def attention_dense(spec, schedule):
    return _kernel.attention_dense(spec, schedule)


def attention_blocked(spec, schedule):
    return _kernel.attention_blocked(spec, schedule)


def attention_mixed(spec, schedule):
    return _kernel.attention_mixed(spec, schedule)


def stage(spec, schedule):
    return _kernel.stage(spec, schedule)


def attention_staged(spec, schedule):
    return _kernel.attention_staged(spec, schedule)


def _split_bounds(kernel):
    # Inlining split * ceildiv(length, splits) into every compressed-cache
    # access makes TileLang repeatedly prove the same non-affine inequalities.
    from tensor.compiler.frontend.bindings import materialize_indices

    return materialize_indices(kernel, ("length", "span", "begin", "end", "tiles"))


def attention_partial(spec, schedule):
    return _split_bounds(_kernel.attention_partial(spec, schedule))


def attention_mma(spec, schedule):
    return _split_bounds(_kernel.attention_mma(spec, schedule))


AVAILABLE = "cuda" in dict(FORMAT.providers)
CAPABILITIES = ("read",)
IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "cuda")
