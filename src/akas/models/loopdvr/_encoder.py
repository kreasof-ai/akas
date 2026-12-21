"""Compose the shared looped ViT and feature-pyramid encoder."""


def _block(b, x, prefix, layer, rope):
    _, c = x.shape
    heads = b.config.vit_heads
    qkv = b.linear(b.norm(x, prefix + ".norm1"), prefix + ".attn.qkv", 3 * c)
    q, k, v = b.split_rotary(qkv, heads, rope)
    update = b.linear(b.attention(q, k, v, heads, x.shape[0]), prefix + ".attn.proj", c)
    x = b.scaled_residual(x, update, b.weight(prefix + ".ls1.gamma", (c,)))
    update = b.linear(
        b.norm(x, prefix + ".norm2"), prefix + ".mlp.fc1", b.config.vit_ffn, "gelu"
    )
    update = b.linear(update, prefix + ".mlp.fc2", c)
    x = b.scaled_residual(x, update, b.weight(prefix + ".ls2.gamma", (c,)))
    return b.adapter(x, f"{prefix}.loop_adapters.{layer}", c)


def backbone(b, images):
    c = b.config.embed_dim
    prefix = "looped_vit.patch_embed"
    x = images
    for i, channels in enumerate((c // 8, c // 4, c // 2)):
        x = b.conv(
            x,
            f"{prefix}.convs.{i}",
            channels,
            kernel=3,
            stride=2,
            normalized=True,
            activation="relu",
        )
    x = b.conv(x, prefix + ".proj", c, kernel=3, stride=2)
    side = x.shape[0]
    register = b.weight("looped_vit.register_token", (1, 1, c)).view((1, c))
    x = b.concat(register, x.view((side * side, c)))
    rope = b.checkpoint.rope(b.graph, side)
    selected = []
    layer = 0
    for group, count in enumerate(b.config.group_sizes):
        for index in range(count):
            x = _block(b, x, f"looped_vit.blocks.{group}", index, rope)
            if layer in b.config.interaction_indexes:
                selected.append(b.slice(x, 0, 1, side * side + 1))
            layer += 1
    x = b.unary(b.binary(*selected), "affine", scale=0.5).view((side, side, c))
    features = [b.resize(x, s) for s in b.config.feature_sizes]
    if c == b.config.width:
        features[-1] = b.conv(
            features[-1], "looped_vit.projector.0", c, normalized=True
        )
    else:
        features = [
            b.conv(f, f"looped_vit.projector.{i}", b.config.width, normalized=True)
            for i, f in enumerate(features)
        ]
    return features


def _coarse(b, x):
    side, _, width = x.shape
    x = x.view((side * side, width))
    prefix = "encoder.encoder.0.layers.0"
    query = b.binary(x, b.checkpoint.encoder_position(b.graph, side, width))
    update = b.mha(query, x, prefix + ".self_attn", 8, side * side, bias_last=True)
    x = b.norm(b.binary(x, update), prefix + ".norm1")
    update = b.linear(x, prefix + ".linear1", b.config.encoder_ffn, "silu")
    update = b.linear(update, prefix + ".linear2", width)
    return b.norm(b.binary(x, update), prefix + ".norm2").view((side, side, width))


def _csp(b, x, prefix):
    c = b.config.fusion_width
    x = b.conv(x, prefix + ".conv1", 2 * c, normalized=True, activation="silu")
    skip, x = b.slice(x, 2, 0, c), b.slice(x, 2, c, 2 * c)
    for i in range(b.config.fusion_depth):
        x = b.conv(
            x,
            f"{prefix}.bottlenecks.{i}",
            c,
            kernel=3,
            reparameterize=True,
            activation="silu",
        )
    return b.binary(skip, x)


def _fusion(b, x, prefix):
    c = b.config.width
    x = b.conv(x, prefix + ".cv1", 2 * c, normalized=True, activation="silu")
    start = b.slice(x, 2, c, 2 * c)
    second = _csp(b, start, prefix + ".cv2.0")
    third = _csp(b, second, prefix + ".cv3.0")
    return b.conv(
        b.concat(b.concat(x, second, 2), third, 2),
        prefix + ".cv4",
        c,
        normalized=True,
        activation="silu",
    )


def encoder(b, features):
    c = b.config.width
    inner = [_coarse(b, features[-1])]
    for i, low in enumerate(reversed(features[:-1])):
        inner[0] = b.conv(inner[0], f"encoder.lateral_convs.{i}", c, normalized=True)
        inner.insert(
            0,
            _fusion(
                b,
                b.binary(b.resize(inner[0], low.shape[0], True), low),
                f"encoder.fpn_blocks.{i}",
            ),
        )
    outputs = [inner[0]]
    for i, high in enumerate(inner[1:]):
        prefix = f"encoder.downsample_convs.{i}.0"
        x = b.conv(outputs[-1], prefix + ".cv1", c, normalized=True)
        x = b.conv(
            x, prefix + ".cv2", c, kernel=3, stride=2, normalized=True, depthwise=True
        )
        outputs.append(_fusion(b, b.binary(x, high), f"encoder.pan_blocks.{i}"))
    return outputs
