"""Optional reduced-resolution parity check against the upstream PyTorch model.

This fixture uses randomly initialized upstream weights, not a release checkpoint.
It proves complete model graph execution without asserting release-model quality.
"""

from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(
    os.environ.get("AKAS_LOOPDVR_REFERENCE") != "1",
    reason="local upstream source and Vulkan adapter required",
)
def test_reduced_segmentation_graph_matches_upstream(tmp_path):
    import torch
    from loopdvr.models.looped_vit import LoopedViT
    from loopdvr.models.encoder import HybridEncoder
    from loopdvr.models.detection import DetectionDecoder

    from akas.compilation.compile import compile_forwards
    from akas.compilation.tuning import SearchSettings
    from akas.models.loopdvr import LoopDVR
    from akas.models.loopdvr.config import LoopDVRConfig
    from akas.tensor.device import vulkan_device

    torch.set_num_threads(1)
    torch.manual_seed(13)
    c = replace(LoopDVRConfig.from_id("LoopSeg-S"), image_size=64, queries=16)
    model = torch.nn.Module()
    model.looped_vit = LoopedViT(
        group_boundaries=[(0, 2), (2, 4), (4, 6), (6, 9), (9, 11), (11, 12)],
        interaction_indexes=[10, 11],
        embed_dim=192,
        num_heads=3,
        ffn_ratio=4,
        proj_dim=None,
        adapter_hidden_dim=192,
    )
    model.encoder = HybridEncoder(
        in_channels=[192] * 3,
        feat_strides=[8, 16, 32],
        hidden_dim=192,
        nhead=8,
        dim_feedforward=512,
        use_encoder_idx=[2],
        num_encoder_layers=1,
        expansion=0.34,
        depth_mult=0.67,
        act="silu",
        eval_spatial_size=[64, 64],
    )
    model.decoder = DetectionDecoder(
        hidden_dim=192,
        dim_feedforward=512,
        adapter_hidden_dim=192,
        num_queries=16,
        eval_spatial_size=[64, 64],
        num_classes=80,
        num_points=[3, 6, 3],
        group_sizes=[2, 2],
        feat_strides=[8, 16, 32],
        nhead=8,
        reg_max=32,
        reg_scale=4,
        activation="silu",
        mask_downsample_ratio=4,
    )
    model.eval()
    reused = os.environ.get("AKAS_LOOPDVR_REUSE_FIXTURE")
    fixture = Path(reused) if reused else tmp_path
    checkpoint_file = fixture / "synthetic.pth"
    if reused:
        model.load_state_dict(
            torch.load(checkpoint_file, map_location="cpu", weights_only=True)[
                "state_dict"
            ],
            strict=True,
        )
    else:
        torch.save(
            dict(model_id=c.model_id, state_dict=model.state_dict()), checkpoint_file
        )
    checkpoint = LoopDVR.checkpoint_type(checkpoint_file)
    checkpoint.config = c
    image = np.random.default_rng(13).normal(0, 0.4, (64, 64, 3)).astype("float32")
    with torch.inference_mode():
        feats = model.encoder(
            model.looped_vit(torch.from_numpy(image).permute(2, 0, 1)[None])
        )
        reference = {
            key: value[0].detach().numpy()
            for key, value in model.decoder(feats, spatial_feat=feats[0]).items()
        }
    bundle = fixture / "bundle"
    with vulkan_device() as device:
        if not reused:
            compile_forwards(
                checkpoint,
                bundle,
                definition=LoopDVR,
                device=device,
                search_settings=SearchSettings(budget=1, samples=1, repeats=1),
            )
        with LoopDVR(checkpoint, bundle, device) as engine:
            actual = engine.predict(image)
            repeated = engine.predict(image)
    for key, value in reference.items():
        np.testing.assert_array_equal(actual[key], repeated[key])
        np.testing.assert_allclose(
            actual[key], value, rtol=2e-3, atol=2e-3, err_msg=key
        )
