import asyncio
import base64
from contextlib import contextmanager
from io import BytesIO
import json
from threading import get_ident
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image
import pytest

from akas.models.sensenova_decision.interface import _Decisions, _patches, _rgb
from akas.serving.systemone import create_app


class TextExecutor:
    capacity = 4
    context = 512
    program = {"phases": [dict(phase="prefill", rows=4, chunk=512)]}

    def __init__(self):
        self.slots = set()
        self.groups = []

    def prefill_geometry(self, requested):
        return 512

    def admit(self):
        slot = len(self.slots)
        self.slots.add(slot)
        return slot

    def release(self, slot):
        self.slots.remove(slot)

    def prefill(self, slots, prompts, *, chunk):
        assert self.slots == set(slots)
        assert len(prompts) == len(slots) <= 4 and chunk == 512
        self.groups.append(len(prompts))
        logits = np.zeros((len(prompts), 255))
        logits[:, 0] = [p[0] for p in prompts]
        return logits


@pytest.fixture
def decisions(tmp_path):
    def encode(prompt, *, add_bos, parse_special):
        assert not add_bos and parse_special
        assert prompt.startswith("<|im_start|>system\n")
        assert prompt.endswith("<|fim_suffix|>")
        if "overlong" in prompt:
            return [1] * 513
        return [1 if "first" in prompt else 0]

    path = tmp_path / "sensenova_decision"
    path.mkdir()
    config = dict(codes=["A", "B"], backbone=dict(image_token_id=100))
    (path / "config.json").write_text(json.dumps(config))
    checkpoint = SimpleNamespace(
        directory=tmp_path, tokenizer=SimpleNamespace(encode=encode)
    )
    return _Decisions(checkpoint, TextExecutor(), None)


def test_shared_image_batches_stay_within_request(decisions):
    vision = TextExecutor()
    vision.program = vision.program | {
        "model_options": dict(shared_image=True, image_size=32)
    }
    vision.batch = lambda count, chunk: count
    decisions.vision = vision
    decisions.decode = lambda asset, size: object()
    uploads = []
    decisions.upload = SimpleNamespace(
        upload=lambda count, images: uploads.append((count, len(images), images[0][1]))
    )

    def request(n):
        return dict(
            state="photo",
            images=["/9j/AAAA"],
            questions={str(i): dict(type="noul") for i in range(n)},
        )

    decisions.predict_many([request(5), request(2)])
    assert [(n, m) for n, m, _ in uploads] == [(4, 1), (1, 1), (2, 1)]
    assert uploads[0][2] is uploads[1][2] and uploads[1][2] is not uploads[2][2]


def test_decisions_are_independent_and_release_slots(decisions):
    payload = dict(
        state="first",
        questions={
            "value": dict(type="score", criteria=["low", "high"]),
            "check": dict(type="noul", criteria={"false": "no", "true": "yes"}),
            "item": dict(type="choice", criteria={"a": None, "b": "other"}),
        },
    )
    result, bad, other = decisions.predict_many(
        [payload, {}, payload | {"state": "second"}]
    )
    assert isinstance(bad, ValueError)
    assert decisions.text.groups == [4, 2]
    assert not decisions.text.slots
    assert result["usage"] == dict(input_tokens=3, output_tokens=0)
    assert result["answers"]["item"]["choice"] == "a"
    assert result["answers"]["check"]["noul"] == pytest.approx(1 / (1 + np.e))
    assert result["answers"]["value"]["score"] == pytest.approx(1 / (1 + np.e))
    assert other["answers"]["value"]["score"] == 0.5


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_image_patch_order(fmt):
    image = Image.new("RGB", (64, 64), "blue")
    image.paste("red", (0, 0, 32, 32))
    data = BytesIO()
    image.save(data, format=fmt)
    asset = dict(
        format=fmt.lower(), data_base64=base64.b64encode(data.getvalue()).decode()
    )
    patches = _patches(asset, 64).reshape(16, 3, 2, 16, 16)
    np.testing.assert_array_equal(patches[:, :, 0], patches[:, :, 1])
    assert (patches[:4, 0, 0, 8, 8] > 0.9).all()
    assert (patches[4:, 2, 0, 8, 8] > 0.9).all()


def test_native_png_decode_matches_pillow():
    codecs = pytest.importorskip("imagecodecs")
    pixels = np.random.default_rng(19).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    data = BytesIO()
    Image.fromarray(pixels).save(data, format="PNG")
    asset = dict(format="png", data_base64=base64.b64encode(data.getvalue()).decode())
    decoded = _rgb(asset, 64, png_decode=codecs.spng_decode)
    np.testing.assert_array_equal(decoded, pixels)
    np.testing.assert_array_equal(decoded, _rgb(asset, 64))


@pytest.mark.parametrize("mode,size", [("RGBA", 64), ("L", 64), ("RGB", 32)])
def test_conversion_and_resize_use_pillow(mode, size):
    data = BytesIO()
    Image.new(mode, (64, 64), "white").save(data, format="PNG")
    asset = dict(format="png", data_base64=base64.b64encode(data.getvalue()).decode())

    def unexpected(*args, **kwargs):
        pytest.fail("incompatible image sent to RGB decoder")

    pixels = _rgb(asset, size, png_decode=unexpected)
    assert pixels.shape == (size, size, 3) and pixels.dtype == np.uint8
    assert (pixels == 255).all()


def test_patch_program_geometry_and_independent_reference():
    from akas.models.sensenova_decision import SenseNovaDecision
    from akas.models.elephant1.config import Elephant1VisionConfig
    from akas.ops.vision.validation import validation
    from tensor.runtime.dtypes import encode_bfloat16

    reader = SimpleNamespace(config=SimpleNamespace(vision=Elephant1VisionConfig()))
    with pytest.raises(ValueError):
        SenseNovaDecision.forward_phases(reader, provider="cuda", image_size=33)
    _, phases = SenseNovaDecision.forward_phases(
        reader, provider="cuda", image_size=64, batches=[1, 4]
    )
    for _, rows, graph in phases:
        (call,) = graph.calls
        case = validation(call.kind, call.parameters, ())
        assert (
            graph.buffers["rgb"].shape
            == case.arguments["rgb"].shape
            == (rows, 64, 64, 3)
        )
        assert (
            graph.buffers["pixels"].shape
            == case.expected["out"].shape
            == (rows * 16, 1536)
        )
        for i, rgb in enumerate(case.arguments["rgb"]):
            data = BytesIO()
            Image.fromarray(rgb).save(data, format="PNG")
            asset = dict(
                format="png", data_base64=base64.b64encode(data.getvalue()).decode()
            )
            actual = encode_bfloat16(_patches(asset, 64))
            expected = encode_bfloat16(case.expected["out"][i * 16 : (i + 1) * 16])
            np.testing.assert_array_equal(actual, expected)


def test_connector_images(decisions):
    from akas.models.sensenova_decision.interface import _connector_asset

    uri = "data:image/jpeg;base64,/9j/AAAA"
    assert _connector_asset(uri) == {"format": "jpeg", "data_base64": "/9j/AAAA"}
    assert _connector_asset({"data": uri}) == _connector_asset(uri)
    payload = dict(
        model="sensenova-decision-4B",
        state="first",
        images=[],
        questions={"q": dict(type="noul")},
    )
    assert "answers" in decisions.predict_many([payload])[0]
    for extra in (
        dict(images=["https://example.org"]),
        dict(images=[uri, uri]),
        dict(assets={}),
    ):
        with pytest.raises(ValueError):
            decisions._prepare(payload | extra)


def test_systemone_http(decisions):
    threads = []

    @contextmanager
    def factory():
        threads.append(get_ident())
        yield decisions
        threads.append(get_ident())

    async def run():
        async with TestClient(TestServer(create_app(factory))) as client:
            assert (await client.get("/health")).status == 200
            models = await (await client.get("/v1/models")).json()
            assert models["data"][0]["id"] == "SenseNova-Decision"
            path = "/v1/systemone"
            q = dict(questions={"q": dict(type="noul")})
            payloads = [
                dict(q, state=state) for state in ("first", "overlong", "second")
            ]
            responses = await asyncio.gather(
                *(client.post(path, json=p) for p in payloads)
            )
            assert [r.status for r in responses] == [200, 400, 200]
            assert (await responses[0].json())["answers"]["q"]["noul"] > 0.5
            assert (await responses[2].json())["answers"]["q"]["noul"] == 0.5
            for value in ([], {}, dict(q, state="x", assets={"image": {}})):
                assert (await client.post(path, json=value)).status == 400
            assert (
                await client.post(
                    path, data="{", headers={"Content-Type": "application/json"}
                )
            ).status == 400

    asyncio.run(run())
    assert threads[0] == threads[1] != get_ident()
