"""Load the classification path; localization heads are independent."""

from functools import cached_property

from akas.models.elephant1.weights import Elephant1Checkpoint
from akas.models.sensenova_decision.config import parse_config


class SenseNovaCheckpoint(Elephant1Checkpoint):
    config_reader = staticmethod(parse_config)
    tensor_prefix = "model."
    direct_head = True

    @cached_property
    def tokenizer(self):
        from akas.text.tokenizer import Tokenizer

        return Tokenizer.from_pretrained(self.directory / "native")
