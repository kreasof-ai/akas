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
    (("webgpu", "akas.quantization.weights.majorana.webgpu"),),
)
OUTPUT_ARGUMENTS = {"*": {}}
VALIDATIONS = {}
IMPLEMENTATIONS = ()
