"""LoopPose recurrent joint decoder and keypoint-quality head."""

from akas.models.loopdvr import _decoder as d


def _references(b, coords):
    mean = b.reduce(b.transpose(coords, (0, 2, 1)), True).view((coords.shape[0], 1, 2))
    return b.concat(mean, coords, 1)


def _position(b, x, pos):
    return b.concat(b.slice(x, 1, 0, 1), b.binary(b.slice(x, 1, 1, x.shape[1]), pos), 1)


def _layer(b, x, pos, refs, mem, prefix):
    c = b.config
    query = _position(b, x, pos)
    update = b.mha(query, x, prefix + ".within_attn", c.decoder_heads, c.joints + 1)
    x = b.norm(b.binary(x, update), prefix + ".within_norm")
    x = b.transpose(x, (1, 0, 2))
    update = b.mha(x, x, prefix + ".across_attn", c.decoder_heads, c.queries)
    x = b.transpose(b.norm(b.binary(x, update), prefix + ".across_norm"), (1, 0, 2))
    update = d.deformable(b, _position(b, x, pos), refs, mem, prefix + ".cross_attn")
    return d.feed_forward(b, d.gateway(b, x, update, prefix + ".gateway"), prefix)


def pose(b, features):
    c = b.config
    width, q, j = c.width, c.queries, c.joints
    mem, top, anchors = d.proposals(b, features, True)
    offsets = b.mlp(
        top, "decoder.enc_pose_embed", 2 * width, 2 * j, 4, c.activation
    ).view((q, j, 2))
    coords = b.unary(b.binary(offsets, anchors.view((q, 1, 2))), "sigmoid")
    refs = _references(b, coords)
    target = b.weight("decoder.tgt_embed.weight", (q, width)).view((q, 1, width))
    keypoints = b.weight("decoder.keypoint_embedding.weight", (j, width)).view(
        (1, j, width)
    )
    joints = b.binary(target, keypoints)
    person = b.broadcast(
        b.weight("decoder.instance_embedding.weight", (1, width)), (q, 1, width)
    )
    x = b.concat(person, joints, 1)
    frequencies = b.weight("decoder.decoder.dim_t", (width // 2,))
    radix = d.bins(b)
    base, previous, corners = None, None, None
    for layer, group in enumerate(c.decoder_route):
        coords = b.slice(refs, 1, 1, j + 1)
        pos = b.op(
            "vision_pose_position",
            dict(r=q * j, d=width),
            (q * j, width),
            coords.view((q * j, 2)),
            frequencies,
        ).view((q, j, width))
        pos = b.mlp(
            pos,
            "decoder.decoder.half_pose_ref_point_head",
            width,
            width,
            2,
            c.activation,
        )
        x = _layer(b, x, pos, refs, mem, f"decoder.decoder.layers.{group}")
        x = b.adapter(x, f"decoder.decoder.loop_adapters.{layer}", width)
        joints = b.slice(x, 1, 1, j + 1)
        if layer == 0:
            logits = b.mlp(joints, "decoder.pre_pose_embed", width, 2, 3, c.activation)
            base = b.unary(
                b.binary(logits, b.unary(coords, "logit", eps=1e-3)), "sigmoid"
            )
        residual = joints if previous is None else b.binary(joints, previous)
        update = b.mlp(
            residual,
            f"decoder.pose_embed.{group}",
            width,
            2 * (c.reg_max + 1),
            3,
            c.activation,
        )
        corners = update if corners is None else b.binary(corners, update)
        delta = b.unary(
            d.expectation(b, corners, 2, radix), "affine", scale=1 / c.reg_scale
        )
        coords = b.binary(base, delta)
        refs = _references(b, coords)
        previous = joints
    logits = b.linear(
        b.slice(x, 1, 0, 1).view((q, width)), f"decoder.class_embed.{group}", c.classes
    )
    h, w, _ = features[0].shape
    samples = b.op(
        "vision_sample",
        dict(r=q * j, h=h, w=w, c=width),
        (q * j, width),
        features[0],
        coords.view((q * j, 2)),
    )
    stats = d.stats(b, samples, False).view((q, j * 5))
    quality = b.mlp(stats, f"decoder.lqe_embed.{group}.reg_conf", 256, 1, 2, "relu")
    return {
        "pred_logits": b.binary(logits, quality),
        "pred_keypoints": coords.view((q, 2 * j)),
    }
