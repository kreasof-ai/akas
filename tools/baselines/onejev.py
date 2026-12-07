"""OneJev decision-engine baseline: one non-autoregressive forward per request."""

import time


def _question():
    from qev.schema import NoulQuestion

    return NoulQuestion(type="noul", instructions="Is this request valid?")


def _rendered(question):
    from qev.prompt import render_question

    return render_question("q", question)


def _total_tokens(engine, state, rendered, media, multimodal):
    if multimodal:
        engine._set_media(media)
        prepared = engine._prepare(state, [rendered])
        return len(prepared.prefix_ids) + sum(len(s) for s in prepared.suffixes)
    prefix, suffixes = engine._prefix_and_suffix_ids(state, [rendered])
    return len(prefix) + sum(len(s) for s in suffixes)


def _state_with_tokens(engine, rendered, media, multimodal, target, image):
    """Tune a text field until the rendered request has exactly target tokens."""
    marker = "alpha"

    def state_for(count):
        text = (marker + " ") * count
        if image is None:
            return {"document": text}
        return {"image": "<image:1>", "document": text}

    state = state_for(0)
    base = _total_tokens(engine, state, rendered, media, multimodal)
    state = state_for(64)
    sample = _total_tokens(engine, state, rendered, media, multimodal)
    per_word = max(1, (sample - base) // 64)
    count = max(0, 64 + (target - sample) // per_word)
    best = None
    for _ in range(24):
        state = state_for(count)
        total = _total_tokens(engine, state, rendered, media, multimodal)
        if best is None or abs(total - target) < abs(best[0] - target):
            best = (total, count)
        if total == target:
            return state, total
        delta = target - total
        step = max(1, abs(delta) // per_word)
        count = max(0, count + (step if delta > 0 else -step))
    total, count = best
    if total != target:
        raise ValueError(
            f"could not render exactly {target} tokens; nearest is {total} with {count} words"
        )
    return state_for(count), total


def run(config):
    import numpy as np
    from PIL import Image

    from qev.engine import DecisionEngine

    multimodal = config.get("multimodal", False)
    model_path = config["checkpoint"]
    image = None
    media = None
    if multimodal:
        from qev.mm_engine import MMDecisionEngine

        engine = MMDecisionEngine(
            model_path,
            device="cuda:0",
            cuda_graphs=config.get("optimized", False),
            gpu_preprocess=True,
        )
        pixels = np.random.default_rng(17).integers(
            0, 256, (config["image_size"], config["image_size"], 3), dtype=np.uint8
        )
        image = Image.fromarray(pixels)
        media = [{"type": "image", "image": image}]
    else:
        engine = DecisionEngine(model_path, device="cuda:0")
    question = _question()
    rendered = _rendered(question)
    target = config["shapes"][0][1]
    state, total = _state_with_tokens(
        engine, rendered, media, multimodal, target, image
    )
    if total != target:
        raise ValueError("decision prompt token count differs from the workload")
    template = state

    def invoke(batch, prefix):
        from qev.schema import SystemOneRequest

        started = time.perf_counter()
        answers = []
        for _ in range(batch):
            # Distinct state containers exercise per-request rendering while
            # preserving identical model inputs.
            state = dict(template)
            request = SystemOneRequest(state=state, questions={"q": question})
            if multimodal:
                response, _ = engine.decide(request, media=media)
            else:
                response, _ = engine.decide(request)
            if response.usage.input_tokens != prefix:
                raise ValueError(
                    f"rendered {response.usage.input_tokens} tokens, expected {prefix}"
                )
            answers.append(response.answers["q"].noul)
        elapsed = time.perf_counter() - started
        return [[value] for value in answers], dict(
            phase_protocol="decision-forward-v1",
            forward_seconds=elapsed,
            prefill_tokens_per_second=batch * prefix / elapsed,
            decode_tokens_per_second=0.0,
            ttft_seconds=elapsed,
            rendered_tokens=prefix,
        )

    from tools.baselines.common import measurements

    report = dict(
        runtime="onejev",
        version=getattr(engine, "info", None) and engine.info.torch_version,
        revision=getattr(engine, "info", None)
        and getattr(engine.info, "transformers_version", None),
        settings=dict(
            model=model_path,
            multimodal=multimodal,
            fork_mode=getattr(getattr(engine, "info", None), "fork_mode", None),
            decision=True,
        ),
        cases=[],
    )
    measurements(config, invoke, report)
    return report


if __name__ == "__main__":
    from tools.baselines.common import main

    main(run)
