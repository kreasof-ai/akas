"""Storage contract for the released Majorana 1 native packed experts."""

from akas.memory.state import BufferSpec
from akas.quantization.formats import Format, Storage


def layout(
    shape,
    *,
    native_bytes=None,
    description_count=None,
    fp4_shape=None,
    **options,
):
    """Describe the native source banks without expanding them on the host."""
    if len(shape) != 3 or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("Majorana experts require (experts, rows, depth)")
    if options.get("encoding", "native") != "native":
        raise ValueError("Majorana supports only its native packed encoding")
    if type(native_bytes) is not int or native_bytes <= 0:
        raise ValueError("invalid native Majorana payload size")
    if type(description_count) is not int or description_count <= 0:
        raise ValueError("invalid native Majorana descriptor size")
    metadata = [BufferSpec((description_count,), "int32")]
    names = ["descriptions"]
    if fp4_shape is not None:
        if len(fp4_shape) != 3 or any(
            type(size) is not int or size <= 0 for size in fp4_shape
        ):
            raise ValueError("invalid native Majorana FP4 exception shape")
        metadata.append(BufferSpec(tuple(fp4_shape), "float16"))
        names.append("fp4")
    return Storage(
        BufferSpec(((native_bytes + 3) // 4,), "uint32"),
        tuple(metadata),
        tuple(names),
    )


FORMAT = Format(
    "majorana",
    layout,
    (
        ("webgpu", "akas.quantization.weights.majorana.webgpu"),
        ("hip", "akas.quantization.weights.majorana.hip"),
    ),
)
OUTPUT_ARGUMENTS = {"*": {}}
VALIDATIONS = {}
IMPLEMENTATIONS = ()


# HIP registers portable implementations from kernel.py and keeps provider-
# specific codec bindings in hip.py.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {}


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        if source == "webgpu":
            factory = HIP_DIRECT_KERNELS.get(item.factory)
            if factory is None:
                continue
        elif source == "kernel":
            shared = SHARED_KERNELS.get(item.factory, item.factory)
            factory = f"_kernel_{shared}"
        else:
            continue
        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += _hip_implementations()
