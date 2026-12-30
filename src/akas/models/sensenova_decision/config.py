"""SenseNova-Decision-4B backbone and classification head."""

from dataclasses import dataclass

from akas.models.elephant1.config import (
    Elephant1Config,
    Elephant1VisionConfig,
    expected_tensors,
    parse_decision_backbone,
)


@dataclass(frozen=True)
class SenseNovaConfig(Elephant1Config):
    classes: int = 255

    def expected_tensors(self):
        shapes = expected_tensors(self)
        shapes["lm_head.weight"] = (self.classes, self.width)
        return {"model." + k: v for k, v in shapes.items()}


def parse_config(value):
    if (
        value.get("model_type") != "sensenova_decision"
        or value.get("num_classes") != 255
    ):
        raise ValueError("Expected SenseNova Decision with 255 answer codes")
    tower = Elephant1VisionConfig(
        depth=24, width=1024, intermediate=4096, out_width=2560
    )
    return parse_decision_backbone(
        value["backbone_config"], SenseNovaConfig, tower, 9216
    )
