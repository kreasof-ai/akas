"""Expose the compiled Qwen3 ASR model as a transcription service."""

from contextlib import contextmanager
import json
from pathlib import Path

from akas.models.qwen3_asr.model import Qwen3ASR


@contextmanager
def service(checkpoint, projector, bundle, *, device=0, cache=None):
    """Open transcription resources on the calling thread."""
    from akas.benchmarking.provenance import digest
    from akas.serving.speech import TranscriptionService
    from akas.tensor.device import provider_device

    provider = json.loads(
        (Path(bundle) / Qwen3ASR.forward_index[0]).read_text(encoding="utf-8")
    )["provider"]
    loaded = Qwen3ASR.checkpoint_type(checkpoint, projector)
    with (
        provider_device(provider, device) as adapter,
        Qwen3ASR(loaded, bundle, adapter, cache=cache) as model,
    ):
        yield TranscriptionService(
            model.transcribe,
            dict(
                device=dict(
                    adapter.info,
                    name=adapter.info.get("adapter", {}).get(
                        "device", adapter.info["name"]
                    ),
                ),
                program_sha256=digest(Path(bundle) / model.forward_index[0]),
                **model.runtime_metadata(),
            ),
        )
