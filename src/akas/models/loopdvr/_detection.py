"""LoopDet and LoopSeg share the same recurrent box decoder."""

from akas.models.loopdvr import _decoder as d


def _layer(b, x, pos, refs, mem, prefix):
    query = b.binary(x, pos)
    update = b.mha(query, x, prefix + ".self_attn", b.config.decoder_heads, x.shape[0])
    x = b.norm(b.binary(x, update), prefix + ".norm1")
    update = d.deformable(b, b.binary(x, pos), refs, mem, prefix + ".cross_attn")
    return d.feed_forward(b, d.gateway(b, x, update, prefix + ".gateway"), prefix)


def _mask(b, spatial, queries):
    c = b.config.width
    side = b.config.image_size // 4
    prefix = "decoder.decoder.segmentation_head"
    spatial = b.resize(spatial, side)
    update = b.conv(spatial, prefix + ".blocks.0.dwconv", c, kernel=3, depthwise=True)
    update = b.linear(
        b.norm(update, prefix + ".blocks.0.norm", 1e-6),
        prefix + ".blocks.0.pwconv1",
        c,
        "gelu",
    )
    spatial = b.conv(b.binary(spatial, update), prefix + ".spatial_features_proj", c)
    prefix_q = prefix + ".query_features_block"
    update = b.linear(
        b.norm(queries, prefix_q + ".norm_in"), prefix_q + ".layers.0", 4 * c, "gelu"
    )
    update = b.linear(update, prefix_q + ".layers.2", c)
    queries = b.linear(b.binary(queries, update), prefix + ".query_features_proj", c)
    bias = b.broadcast(b.weight(prefix + ".bias", (1,)), (queries.shape[0],))
    masks = b.affine(spatial.view((side * side, c)), queries, bias)
    return b.transpose(masks.view((side, side, queries.shape[0])), (2, 0, 1))


def detection(b, features):
    c = b.config
    width = c.width
    mem, x, anchors = d.proposals(b, features)
    refs = b.unary(
        b.binary(b.mlp(x, "decoder.enc_bbox_head", width, 4, 3, c.activation), anchors),
        "sigmoid",
    )
    pos = b.unary(
        b.mlp(refs, "decoder.query_pos_head", width, width, 3, c.activation),
        "clamp",
        lo=-10.0,
        hi=10.0,
    )
    radix = d.bins(b)
    base, previous, corners = None, None, None
    for layer, group in enumerate(c.decoder_route):
        prefix = f"decoder.decoder.layers.{group}"
        x = _layer(b, x, pos, refs, mem, prefix)
        x = b.adapter(x, f"decoder.decoder.loop_adapters.{layer}", width)
        if layer == 0:
            logits = b.mlp(x, "decoder.pre_bbox_head", width, 4, 3, c.activation)
            base = b.unary(
                b.binary(logits, b.unary(refs, "logit", eps=1e-5)), "sigmoid"
            )
        residual = x if previous is None else b.binary(x, previous)
        update = b.mlp(
            residual,
            "decoder.dec_bbox_head.0",
            width,
            4 * (c.reg_max + 1),
            3,
            c.activation,
        )
        corners = update if corners is None else b.binary(corners, update)
        b.decoder_layer = layer
        delta = d.expectation(b, corners, 4, radix)
        refs = b.op(
            "vision_refine_boxes",
            dict(r=c.queries, scale=c.reg_scale),
            base.shape,
            base,
            delta,
        )
        previous = x
    scores = b.linear(x, f"decoder.dec_score_head.{group}", c.classes)
    stats = d.stats(b, corners.view((c.queries, 4, c.reg_max + 1)), True).view(
        (c.queries, 20)
    )
    quality = b.mlp(
        stats, f"decoder.decoder.lqe_layers.{group}.reg_conf", 64, 1, 2, c.activation
    )
    result = {"pred_logits": b.binary(scores, quality), "pred_boxes": refs}
    if c.task == "seg":
        result["pred_masks"] = _mask(b, features[0], x)
    return result
