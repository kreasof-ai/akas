"""Geometry of the twelve official LoopDVR v1.0 checkpoints."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LoopDVRConfig:
    model_id: str
    task: str
    embed_dim: int
    vit_heads: int
    vit_ffn: int
    width: int
    encoder_ffn: int
    fusion_width: int
    fusion_depth: int
    decoder_ffn: int
    queries: int
    classes: int
    image_size: int = 640
    group_sizes: tuple = (2, 2, 2, 3, 2, 1)
    decoder_groups: tuple = (2, 2)
    interaction_indexes: tuple = (10, 11)
    feature_strides: tuple = (8, 16, 32)
    decoder_heads: int = 8
    reg_max: int = 32
    reg_scale: float = 4.0
    joints: int = 17
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    @classmethod
    def from_id(cls, model_id):
        try:
            family, size = model_id.lower().split("-")
            task = {"loopdet": "det", "loopseg": "seg", "looppose": "pose"}[family]
            embed, heads, ratio, width, enc_ffn, expansion, depth, dec_ffn = {
                "s": (192, 3, 4, 192, 512, 0.34, 0.67, 512),
                "m": (256, 4, 4, 256, 512, 0.75, 0.67, 1024),
                "l": (384, 6, 4, 256, 1024, 0.75, 1, 1024),
                "x": (384, 6, 6, 256, 2048, 1.5, 1, 2048),
            }[size]
        except (AttributeError, ValueError, KeyError) as exc:
            raise ValueError(f"unknown LoopDVR model: {model_id!r}") from exc
        canonical = {"det": "LoopDet", "seg": "LoopSeg", "pose": "LoopPose"}[task]
        # The v1.0 LoopPose-M state dict has a 512-wide decoder FFN;
        # upstream's accompanying YAML incorrectly declares 1024.
        if task == "pose" and size == "m":
            dec_ffn = 512
        return cls(
            canonical + "-" + size.upper(),
            task,
            embed,
            heads,
            embed * ratio,
            width,
            enc_ffn,
            round(expansion * width // 2),
            round(3 * depth),
            dec_ffn,
            60 if task == "pose" else 300,
            2 if task == "pose" else 80,
        )

    @property
    def feature_sizes(self):
        return tuple(self.image_size // stride for stride in self.feature_strides)

    @property
    def activation(self):
        return "relu" if self.task == "pose" else "silu"

    @property
    def sample_points(self):
        return (4, 4, 4) if self.task == "pose" else (3, 6, 3)

    @property
    def decoder_route(self):
        return tuple(
            group
            for group, count in enumerate(self.decoder_groups)
            for _ in range(count)
        )

    def output_shapes(self):
        shapes = {"pred_logits": (self.queries, self.classes)}
        if self.task == "pose":
            shapes["pred_keypoints"] = (self.queries, self.joints * 2)
        else:
            shapes["pred_boxes"] = (self.queries, 4)
            if self.task == "seg":
                side = self.image_size // 4
                shapes["pred_masks"] = (self.queries, side, side)
        return shapes
