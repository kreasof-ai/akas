"""Explicit resident storage conversion preserves values and grouped offsets."""

import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest

from akas.checkpoints.upload import convert_storage
from akas.checkpoints.upload import upload_shards


def test_shard_read_ahead_handles_short_reads_and_truncation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import os
    from akas.checkpoints.upload import _read_ahead

    if not hasattr(os, "preadv"):
        pytest.skip("requires positional reads")
    read = os.preadv
    monkeypatch.setattr(
        os, "preadv", lambda fd, dest, offset: read(fd, [dest[0][:65537]], offset)
    )
    path = tmp_path / "shard"
    raw = bytes(range(251)) * 5000
    path.write_bytes(raw)
    tensors = {0: SimpleNamespace(offset=7, nbytes=len(raw) - 7)}
    with path.open("rb") as stream, ThreadPoolExecutor(3) as pool:
        ((_, data),) = _read_ahead(pool, stream, tensors, [0])
        assert data.tobytes() == raw[7:]
        tensors[0].nbytes += 1
        with pytest.raises(ValueError, match="truncated"):
            list(_read_ahead(pool, stream, tensors, [0]))


def test_e4m3_resident_conversion_is_exact_for_signed_normal_and_subnormal_values():
    raw = np.array([0, 1, 7, 8, 56, 64, 126, 128, 184, 254], dtype="uint8")
    expected = np.array([0, 1/512, 7/512, 1/64, 1, 2, 448, -0., -1, -448], dtype="float16")
    actual = convert_storage(raw, "F8_E4M3", "float16").view("float16")
    np.testing.assert_array_equal(actual.view("uint16"), expected.view("uint16"))
    with pytest.raises(ValueError, match="finite"):
        convert_storage(np.array([127], dtype="uint8"), "F8_E4M3", "float16")


@pytest.mark.parametrize("bad", [False, True])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_grouped_conversion_scales_offsets_and_cleans_up_partial_failure(tmp_path, bad, order):
    path = tmp_path / "shard"
    path.write_bytes(bytes([56, 184, 64, 127 if bad else 192]))
    tensors = {name: SimpleNamespace(dtype="F8_E4M3", shard=path, nbytes=2, offset=order[index]*2)
               for index, name in enumerate(("one", "two"))}
    layouts = {name: ("experts", index*2, (2, 2)) for index, name in enumerate(tensors)}
    allocated = []
    def empty(shape, dtype):
        storage = ct.create_string_buffer(int(np.prod(shape)) * np.dtype(dtype).itemsize)
        value = SimpleNamespace(pointer=ct.addressof(storage), storage=storage, released=False)
        def release():
            value.released = True
        value.release = release
        allocated.append(value)
        return value
    def call(name, *arguments):
        if name == "cuMemcpyHtoD_v2":
            ct.memmove(*arguments)
    device = SimpleNamespace(empty=empty, _check=lambda: None, driver=SimpleNamespace(call=call))
    if bad:
        with pytest.raises(ValueError, match="finite"):
            upload_shards(device, tensors, list(tensors), layouts, conversions={"experts": "float16"})
        assert all(value.released for value in allocated)
    else:
        weights = upload_shards(device, tensors, list(tensors), layouts, conversions={"experts": "float16"})
        actual = np.frombuffer(weights["experts"].storage.raw[:8], dtype="float16")
        expected = np.array([[1, -1], [2, -2]], dtype="float16")[list(order)].reshape(-1)
        np.testing.assert_array_equal(actual, expected)
