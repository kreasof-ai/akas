"""Shape mapping and lifecycle tests for isolated communication profiling."""

from tools import communication_profile as profile
import tensor as tx
from tensor.runtime.communication import BoundCommunicator, Communicator
from tensor.runtime.dtypes import dtype as dtype_info


class FakeBuffer:
    def __init__(self, nbytes, dtype):
        self.nbytes = nbytes
        self.dtype = dtype
        self._released = False

    def release(self):
        self._released = True


class FakeDevice:
    def __init__(self, ordinal):
        self.ordinal = ordinal
        self.open = False

    def __enter__(self):
        self.open = True
        return self

    def __exit__(self, *exc):
        self.open = False

    def empty(self, shape, dtype):
        return FakeBuffer(shape * dtype_info(dtype).itemsize, dtype)


class FakeBoundCommunicator(BoundCommunicator):
    def all_reduce(self, buffer, out=None, *, op="sum"):
        pass

    def all_gather(self, buffer, out):
        pass

    def reduce_scatter(self, buffer, out):
        pass

    def all_to_all(self, buffer, out, *, split_bytes=()):
        pass

    def send(self, buffer, destination):
        pass

    def recv(self, buffer, source):
        pass

    def send_recv(self, send, recv, *, source, destination):
        pass


class FakeCommunicator(Communicator):
    def __init__(self, devices):
        super().__init__(devices=devices)
        self.closed = False

    def bind(self, device):
        return FakeBoundCommunicator(self, device)

    def close(self):
        self.closed = True


def test_compare_profiles_uses_same_shape(monkeypatch):
    seen = []

    def fake_profile(world_size, shape, *, provider, **kwargs):
        seen.append((world_size, shape, provider))
        return {"provider": provider, "phases": {}}

    monkeypatch.setattr(profile, "profile", fake_profile)
    shape = profile.Shape(prefill_tokens=8, decode_tokens=4)
    result = profile.compare_profiles(
        2, shape, providers=("nccl", "p2p"), phases=("decode",)
    )
    assert [entry[2] for entry in seen] == ["nccl", "p2p"]
    assert all(entry[0] == 2 and entry[1] is shape for entry in seen)
    assert result["providers"]["nccl"]["provider"] == "nccl"
    assert result["providers"]["p2p"]["provider"] == "p2p"


def test_phase_shape_mapping_covers_prefill_and_decode():
    shape = profile.Shape()
    prefill = profile.phase_movements(shape, "prefill", 4)
    activation = 2048 * 4096 * 2
    expert = activation * shape.top_k
    assert prefill["DP"]["state_all_reduce"].bytes == 64 << 20
    assert prefill["TP"]["all_reduce"].bytes == activation
    assert prefill["TP"]["all_gather"].bytes == activation
    assert prefill["TP"]["reduce_scatter"].bytes == activation
    assert prefill["EP"]["dispatch"].bytes == expert
    assert prefill["EP"]["dispatch"].split_bytes == (expert // 4,) * 4
    assert prefill["PP"]["send_recv"].source == 0

    decode = profile.phase_movements(shape, "decode", 4)
    assert decode["TP"]["all_reduce"].bytes == 16 * 4096 * 2
    assert (
        decode["EP"]["combine"].split_bytes == (16 * 4096 * 2 * shape.top_k // 4,) * 4
    )


def test_calls_use_backend_and_rank_local_send_recv(monkeypatch):
    devices = [FakeDevice(0), FakeDevice(1)]
    communicator = FakeCommunicator(devices)
    endpoints = [communicator.bind(device) for device in devices]
    monkeypatch.setattr(
        profile,
        "_allocate",
        lambda device, nbytes, dtype: FakeBuffer(nbytes, dtype),
    )
    movement = profile.Movement("send_recv", 64, "float32", 2, source=0, destination=1)
    calls = profile._calls(endpoints, movement, devices, backend="p2p")
    assert [call.plan.backend for call in calls] == ["p2p", "p2p"]
    assert [call.movement.source for call in calls] == [1, 0]
    assert [call.movement.destination for call in calls] == [1, 0]
    assert all(call.movement.bytes == 64 for call in calls)
    assert all(len(call.buffers) == 2 for call in calls)


def test_profile_enters_devices_once_and_closes_communicator(monkeypatch):
    entered, exits = [], []

    class Device(FakeDevice):
        def __enter__(self):
            entered.append(self.ordinal)
            return super().__enter__()

        def __exit__(self, *exc):
            exits.append(self.ordinal)
            return super().__exit__(*exc)

    monkeypatch.setattr(tx, "Device", Device)
    monkeypatch.setattr(
        profile,
        "_measure",
        lambda devices, calls, *, warmup, samples: [1e-6, 2e-6],
    )
    shape = profile.Shape(prefill_tokens=8, decode_tokens=4)
    result = profile.profile(
        2,
        shape,
        provider="p2p",
        phases=("decode",),
        communicator_factory=FakeCommunicator,
    )
    assert entered == [0, 1]
    assert sorted(exits) == [0, 1]
    assert result["provider"] == "p2p"
    assert result["phases"]["decode"]["PP"]["send_recv"]["status"] == "measured"


def test_profile_reports_provider_unsupported_operations(monkeypatch):
    monkeypatch.setattr(tx, "Device", FakeDevice)
    monkeypatch.setattr(
        profile,
        "_measure",
        lambda devices, calls, *, warmup, samples: [1e-6],
    )

    class LocalOnly(FakeCommunicator):
        supported_movements = frozenset({"all_reduce", "all_gather", "reduce_scatter"})

    result = profile.profile(
        2,
        profile.Shape(prefill_tokens=8, decode_tokens=4),
        provider="p2p",
        phases=("decode",),
        communicator_factory=LocalOnly,
    )
    operations = result["phases"]["decode"]
    assert operations["EP"]["dispatch"]["status"] == "unsupported"
    assert operations["PP"]["send_recv"]["status"] == "unsupported"
    assert operations["TP"]["all_reduce"]["status"] == "measured"
