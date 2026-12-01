"""Optional independent upstream PyTorch reference for numerical qualification."""

from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

from akas.models.loopdvr.config import LoopDVRConfig


@contextmanager
def service(checkpoint, source, *, threads=4):
    import torch

    source = str(Path(source).resolve(strict=True))
    sys.path.insert(0, source)
    try:
        from loopdvr.models.looped_vit import LoopedViT
        from loopdvr.models.encoder import HybridEncoder
        from loopdvr.models.detection import DetectionDecoder
        from loopdvr.models.pose import PoseDecoder

        torch.set_num_threads(threads)
        archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
        c = LoopDVRConfig.from_id(archive["model_id"])
        model = torch.nn.Module()
        boundaries = []
        start = 0
        for count in c.group_sizes:
            boundaries.append((start, start + count))
            start += count
        model.looped_vit = LoopedViT(
            group_boundaries=boundaries,
            interaction_indexes=c.interaction_indexes,
            embed_dim=c.embed_dim,
            num_heads=c.vit_heads,
            ffn_ratio=c.vit_ffn / c.embed_dim,
            proj_dim=None if c.embed_dim == c.width else c.width,
            adapter_hidden_dim=c.embed_dim,
        )
        # Select the exact released CSP inner widths and repetition counts.
        expansion = (2 * c.fusion_width + 0.25) / c.width
        model.encoder = HybridEncoder(
            in_channels=[c.width] * 3,
            feat_strides=c.feature_strides,
            hidden_dim=c.width,
            nhead=8,
            dim_feedforward=c.encoder_ffn,
            use_encoder_idx=[2],
            num_encoder_layers=1,
            expansion=expansion,
            depth_mult=c.fusion_depth / 3,
            act="silu",
            eval_spatial_size=[c.image_size] * 2,
        )
        options = dict(
            hidden_dim=c.width,
            dim_feedforward=c.decoder_ffn,
            adapter_hidden_dim=c.width,
            num_queries=c.queries,
            eval_spatial_size=[c.image_size] * 2,
            num_classes=c.classes,
            num_points=4 if c.task == "pose" else c.sample_points,
            group_sizes=c.decoder_groups,
            feat_strides=c.feature_strides,
            nhead=c.decoder_heads,
            reg_max=c.reg_max,
            reg_scale=c.reg_scale,
            activation=c.activation,
        )
        if c.task == "seg":
            options["mask_downsample_ratio"] = 4
        model.decoder = (PoseDecoder if c.task == "pose" else DetectionDecoder)(
            **options
        )
        model.load_state_dict(archive["state_dict"], strict=True)
        model.eval()

        def predict(image):
            x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
            with torch.inference_mode():
                features = model.encoder(model.looped_vit(x))
                outputs = (
                    model.decoder(features, spatial_feat=features[0])
                    if c.task == "seg"
                    else model.decoder(features)
                )
            return {
                key: value[0].detach().numpy()
                for key, value in outputs.items()
                if value is not None
            }

        yield predict
    finally:
        sys.path.remove(source)
