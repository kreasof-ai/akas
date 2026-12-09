"""Majorana 1 text geometry, sharing the fixed-pass Inkling 2 Mini topology."""

import json

from akas.models.inkling2.config import Inkling2MiniConfig


class Majorana1Config(Inkling2MiniConfig):
    """The released Majorana 1 text checkpoint uses the Inkling 2 Mini graph."""

    @classmethod
    def from_gguf(cls, metadata):
        if metadata.get("general.architecture") == "inkling2_loop":
            return super().from_gguf(metadata)
        if metadata.get("general.architecture") != "majorana1":
            raise ValueError("requires a Majorana 1 GGUF")
        text = json.loads(metadata["majorana1.text_config"])
        return cls.from_huggingface(
            {"model_type": "inkling2_loop", "text_config": text}
        )
