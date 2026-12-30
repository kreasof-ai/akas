"""SenseNova's published BF16 Predictor, timed like the OneJev decision worker."""

import json
from pathlib import Path
import time

from tools.baselines.common import main, measurements


def _request(processor, config, image_id):
    import numpy as np
    from PIL import Image

    images = []
    if config["multimodal"]:
        size = config["image_size"]
        pixels = np.random.default_rng(17).integers(
            0, 256, (size, size, 3), dtype=np.uint8
        )
        images.append(Image.fromarray(pixels))
    target = config["shapes"][0][1]
    words = 64
    for _ in range(12):
        payload = dict(
            state="alpha " * words,
            images=images,
            questions={"q": dict(type="noul", instructions="Is this request valid?")},
        )
        ((_, question),) = processor.encode(payload)
        ids = question.inputs["input_ids"]
        if (ids == image_id).sum().item() != config["image_tokens"]:
            raise ValueError("Unexpected merged image token count")
        if ids.numel() == target:
            return payload
        words = max(0, words + target - ids.numel())
    raise ValueError(f"Cannot render {target} tokens")


def run(config):
    import transformers
    from sensenova_decision import load_model, processing

    path = Path(config["checkpoint"])
    if config["multimodal"]:
        # The default system instruction alone leaves too little room for 128 tokens.
        processing.SYSTEM = "Use the image and State to assess the proposition under the false and true definitions."
    engine = load_model(
        path, device="cuda:0", cuda_graph="lazy" if config["optimized"] else "off"
    )
    image_id = json.loads((path / "native/config.json").read_text())["image_token_id"]
    template = _request(engine.processor, config, image_id)

    def invoke(batch, prefix):
        started = time.perf_counter()
        answers = []
        for _ in range(batch):
            response = engine.predict(dict(template))
            if response["usage"]["input_tokens"] != prefix:
                raise ValueError("Unexpected rendered prompt length")
            answers.append([response["answers"]["q"]["noul"]])
        elapsed = time.perf_counter() - started
        return answers, dict(
            phase_protocol="decision-forward-v1",
            forward_seconds=elapsed,
            prefill_tokens_per_second=batch * prefix / elapsed,
            decode_tokens_per_second=0.0,
            ttft_seconds=elapsed,
            rendered_tokens=prefix,
        )

    report = dict(
        runtime="sensenova",
        version=transformers.__version__,
        settings=dict(
            decision=True,
            multimodal=config["multimodal"],
            system=processing.SYSTEM,
            status=engine.runtime_status(),
        ),
        cases=[],
    )
    measurements(config, invoke, report)
    return report


if __name__ == "__main__":
    main(run)
