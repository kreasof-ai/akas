"""Image preprocessing, task-specific postprocessing and model opening."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

from akas.models.loopdvr.model import LoopDVR
from akas.tensor.device import provider_device


class ImagePredictor:
    def __init__(self, model):
        self._model = model
        self.config = model.config

    def predict(self, images):
        return self._model.predict(images)

    def predict_image(self, path):
        from PIL import Image

        with Image.open(path) as image:
            raw = self.predict(prepare(image, self.config))
            return postprocess(raw, image.size, self.config.task)


def prepare(image, config):
    from PIL import Image

    image = image.convert("RGB").resize(
        (config.image_size, config.image_size), Image.Resampling.BILINEAR
    )
    rgb = np.asarray(image, dtype="float32") / 255.0
    return (rgb - np.asarray(config.mean, dtype="float32")) / np.asarray(
        config.std, dtype="float32"
    )


def postprocess(outputs, size_wh, task):
    scores = 1 / (1 + np.exp(-np.clip(outputs["pred_logits"], -88, 88)))
    count, classes = scores.shape
    index = np.argsort(-scores.reshape(-1), kind="stable")[:count]
    labels, queries = index % classes, index // classes
    sizes = np.asarray(size_wh, dtype="float32")
    result = {"scores": scores.reshape(-1)[index], "labels": labels}
    if task == "pose":
        points = outputs["pred_keypoints"][queries].reshape(count, -1, 2) * sizes
        result["keypoints"] = np.concatenate(
            (points, np.ones_like(points[..., :1])), axis=-1
        ).reshape(count, -1)
    else:
        boxes = outputs["pred_boxes"][queries]
        result["boxes"] = np.concatenate(
            (boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), axis=1
        ) * np.tile(sizes, 2)
        if task == "seg":
            from PIL import Image

            result["masks"] = np.stack(
                [
                    np.asarray(
                        Image.fromarray(mask).resize(
                            tuple(map(int, size_wh)), Image.Resampling.BILINEAR
                        )
                    )
                    > 0
                    for mask in outputs["pred_masks"][queries]
                ]
            )[:, None]
    return result


@contextmanager
def service(checkpoint, bundle, *, device=0):
    provider = json.loads(
        (Path(bundle) / LoopDVR.forward_index[0]).read_text(encoding="utf-8")
    )["provider"]
    with (
        provider_device(provider, device) as adapter,
        LoopDVR(LoopDVR.checkpoint_type(checkpoint), bundle, adapter) as model,
    ):
        yield ImagePredictor(model)
