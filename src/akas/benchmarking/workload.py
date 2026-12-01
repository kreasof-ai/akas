"""The versioned default workload, available in checkouts and installed wheels."""

import hashlib
from importlib.resources import files
import json
from pathlib import Path


ENHANCEMENT_PROTOCOL = "warm-voice-enhancement-v1"
VISION_PROTOCOL = "native-image-forward-v1"


def load(value):
    """Read a packaged workload by ID or a user-supplied JSON path."""
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if path.name != str(value) or path.suffix:
        raise ValueError(f"workload file does not exist: {value}")
    resource = files("akas.benchmarking").joinpath(f"workloads/{value}.json")
    if not resource.is_file():
        raise ValueError(f"unknown workload: {value}")
    return json.loads(resource.read_text(encoding="utf-8"))


_encoded = (
    files("akas.benchmarking").joinpath("workloads/standard-v1.json").read_bytes()
)
STANDARD = json.loads(_encoded)
STANDARD_SHA256 = hashlib.sha256(_encoded).hexdigest()


def prompt_seed(batch, prefix):
    """Shared synthetic-input seed for native, serving and baseline workloads."""
    return 17 + batch * 4099 + prefix


def synthetic_prompts(vocab, batch, prefix):
    import numpy as np

    rng = np.random.default_rng(prompt_seed(batch, prefix))
    return rng.integers(0, vocab, (batch, prefix), dtype="int32").astype(int).tolist()


def prompt_digest(rows):
    """Fingerprint request boundaries and token IDs without retaining long prompts."""
    import numpy as np

    digest = hashlib.sha256()
    for row in rows:
        values = np.asarray(row, dtype="<i4")
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values.tobytes())
    return digest.hexdigest()
