"""Independent numerical and state qualification for ggml."""


def reference(options, shape, storage, *, seed=31):
    """Sample encoded storage and expose bounded independently decoded rows."""
    from akas.quantization.storage.ggml import ENCODINGS

    encoding, depth = options["encoding"], shape[-1]
    _, block, size = ENCODINGS[encoding]
    payload = size - 2
    sample_weight(storage, encoding, seed=seed, decode=False)
    planar = options.get("layout", "raw") == "planar"
    if planar:
        from .kernel import repack_host

        raw = storage.view("uint8").reshape(-1)
        raw[:] = repack_host(raw, encoding=encoding)

    def read(start, stop):
        if not planar:
            return decode_rows(storage, encoding, depth, start, stop)
        # Rebuild only the requested rows; never decode an entire expert bank.
        import numpy as np
        from math import prod
        from .kernel import decode_host

        raw = storage.view("uint8").reshape(-1)
        if not 0 <= start < stop <= prod(shape[:-1]):
            raise ValueError("invalid planar weight row range")
        total = prod(shape) // block
        begin, end = start * (depth // block), stop * (depth // block)
        blocks = np.empty((end - begin, size), dtype="uint8")
        blocks[:, 2:] = raw[: total * payload].reshape(total, payload)[begin:end]
        blocks[:, :2] = raw[total * payload :].reshape(total, 2)[begin:end]
        return decode_host(blocks.reshape(-1), encoding).reshape(stop - start, depth)

    return read


def sample_weight(storage, kind, *, seed=31, decode=True):
    """Fill resident bytes, including signed payloads and finite block scales."""
    import numpy as np
    from akas.quantization.storage.ggml import ENCODINGS as TYPES
    from akas.quantization.weights.ggml.kernel import decode_host

    rng = np.random.default_rng(seed)
    if kind == 30:
        raw = storage.view("uint8").reshape(-1)
        bits = raw[: raw.size // 2 * 2].view("uint16")
        tile = (
            rng.normal(0, 0.15, min(bits.size, 262144)).astype("float32").view("uint32")
            >> 16
        ).astype("uint16")
        for start in range(0, bits.size, tile.size):
            bits[start : start + tile.size] = tile[: min(tile.size, bits.size - start)]
        return decode_host(raw, kind) if decode else None
    if kind in (0, 1):
        if storage.size <= 1_048_576:
            storage[:] = rng.normal(0, 0.15, storage.shape)
        else:
            tile = rng.normal(0, 0.15, 262_144).astype(storage.dtype)
            flat = storage.reshape(-1)
            for start in range(0, storage.size, len(tile)):
                count = min(len(tile), storage.size - start)
                flat[start : start + count] = tile[:count]
        return storage.astype("float32").reshape(-1) if decode else None
    raw = storage.view("uint8").reshape(-1)
    # Word storage can contain up to three tail padding bytes.
    raw = raw[: raw.size // TYPES[kind][2] * TYPES[kind][2]]
    num_blocks = raw.size // TYPES[kind][2]
    if num_blocks <= 4096:
        raw[:] = rng.integers(0, 256, raw.shape, dtype="uint8")
        blocks = raw.reshape(-1, TYPES[kind][2])
        scale_offset = 208 if kind == 14 else 0
        scales = rng.uniform(0.001, 0.004, (len(blocks), 1)).astype("float16")
        blocks[:, scale_offset : scale_offset + 2] = scales.view("uint8")
        if kind in (3, 12, 13):
            minimum = rng.uniform(0.001, 0.003, (len(blocks), 1)).astype("float16")
            blocks[:, 2:4] = minimum.view("uint8")
        return decode_host(raw, kind) if decode else None
    tile_blocks = rng.integers(0, 256, (4096, TYPES[kind][2]), dtype="uint8")
    scale_offset = 208 if kind == 14 else 0
    scales = rng.uniform(0.001, 0.004, (4096, 1)).astype("float16")
    tile_blocks[:, scale_offset : scale_offset + 2] = scales.view("uint8")
    if kind in (3, 12, 13):
        minimum = rng.uniform(0.001, 0.003, (4096, 1)).astype("float16")
        tile_blocks[:, 2:4] = minimum.view("uint8")
    destination = raw.reshape(num_blocks, TYPES[kind][2])
    for start in range(0, num_blocks, len(tile_blocks)):
        count = min(len(tile_blocks), num_blocks - start)
        destination[start : start + count] = tile_blocks[:count]
    if not decode:
        return None
    decoded_tile = decode_host(tile_blocks.reshape(-1), kind)
    return np.resize(decoded_tile, num_blocks * TYPES[kind][1])


def decode_rows(storage, kind, depth, start, stop):
    """Decode only complete logical rows, keeping validation memory tile bounded."""
    from akas.quantization.storage.ggml import ENCODINGS
    from .kernel import decode_host

    _, block, size = ENCODINGS[kind]
    if depth % block or not 0 <= start < stop:
        raise ValueError("invalid decoded weight row range")
    stride = depth // block * size
    raw = storage.view("uint8").reshape(-1)
    return decode_host(raw[start * stride : stop * stride], kind).reshape(
        stop - start, depth
    )


def validation(kind, parameters, signature):
    from akas.validation import ValidationCase, sample_arguments

    values = sample_arguments(signature)
    decoded = sample_weight(values["w"], parameters["type"])
    expected = {name: value.copy() for name, value in values.items()}
    expected["out"][:] = decoded.reshape(expected["out"].shape)
    if parameters.get("weight_layout", "raw") == "planar":
        from .kernel import repack_host

        raw = values["w"].view("uint8").reshape(-1)
        raw[:] = repack_host(raw, encoding=parameters["type"])
        expected["w"] = values["w"].copy()
    return ValidationCase(values, expected, rtol=1e-6, atol=1e-6)
