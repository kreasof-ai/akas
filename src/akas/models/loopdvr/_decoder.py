"""Shared proposal and distribution-refinement helpers."""

from math import prod


def memory(b, features):
    c = b.config.width
    levels = [f.view((prod(f.shape[:-1]), c)) for f in features]
    return b.concat(b.concat(levels[0], levels[1]), levels[2])


def proposals(b, features, pose=False):
    mem = memory(b, features)
    sites, width = mem.shape
    valid = b.weight("decoder.valid_mask", (1, sites, 1)).view((sites, 1))
    if pose:
        valid = b.unary(valid, "affine", scale=-1.0, offset=1.0)
    x = b.binary(mem, valid, "multiply")
    if pose:
        x = b.norm(b.linear(x, "decoder.enc_output", width), "decoder.enc_output_norm")
    prefix = "decoder.enc_out_class_embed" if pose else "decoder.enc_score_head"
    score = b.reduce(b.linear(x, prefix, b.config.classes))
    indices = b.topk(score, b.config.queries)
    x = b.gather(x, indices)
    ref_dim = 2 if pose else 4
    anchor = b.gather(
        b.weight("decoder.anchors", (1, sites, ref_dim)).view((sites, ref_dim)), indices
    )
    return mem, x, anchor


def gateway(b, x, update, prefix):
    width = x.shape[-1]
    gate = b.unary(
        b.linear(b.concat(x, update, len(x.shape) - 1), prefix + ".gate", 2 * width),
        "sigmoid",
    )
    a = b.slice(gate, len(gate.shape) - 1, 0, width)
    c = b.slice(gate, len(gate.shape) - 1, width, 2 * width)
    return b.norm(
        b.binary(b.binary(x, a, "multiply"), b.binary(update, c, "multiply")),
        prefix + ".norm",
    )


def feed_forward(b, x, prefix):
    update = b.linear(x, prefix + ".linear1", b.config.decoder_ffn, b.config.activation)
    update = b.linear(update, prefix + ".linear2", x.shape[-1])
    return b.norm(b.unary(b.binary(x, update), "clamp"), prefix + ".norm2")


def deformable(b, q, refs, mem, prefix):
    width = q.shape[-1]
    heads = b.config.decoder_heads
    points = b.config.sample_points
    count = sum(points)
    rows = prod(q.shape[:-1])
    total = heads * count
    offsets = b.linear(q, prefix + ".sampling_offsets", 2 * total)
    logits = b.linear(q, prefix + ".attention_weights", total)
    scale = (
        (b.weight(prefix + ".num_points_scale", (count,)),)
        if refs.shape[-1] == 4
        else ()
    )
    kind = "vision_deformable"
    if scale:
        occurrence_key = prefix.rsplit(".cross_attn", 1)[0]
        occurrences = getattr(b, "_deformable_occurrences", {})
        occurrence = occurrences.get(occurrence_key, 0)
        occurrences[occurrence_key] = occurrence + 1
        b._deformable_occurrences = occurrences
        reference = (
            b.decoder_arithmetic
            in (
                "reference",
                "deformable_reference",
                "deformable_bins_reference",
                "deformable_expectation_reference",
            )
            or (
                b.decoder_arithmetic
                in (
                    "group1_deformable_reference",
                    "expectation_group1_deformable_reference",
                    "deformable_second_bins_reference",
                )
                and ".layers.1." in prefix
            )
            or (
                b.decoder_arithmetic in ("deformable_first_bins_reference",)
                and ".layers.0." in prefix
            )
            or (
                b.decoder_arithmetic
                in (
                    "deformable_first_occurrence_bins_reference",
                    "deformable_first_occurrence_bins_expectation_reference",
                    "deformable_first_occurrence_expectation_reference",
                )
                and ".layers.0." in prefix
                and occurrence == 0
            )
            or (
                b.decoder_arithmetic
                in (
                    "deformable_layer0_second_occurrence_bins_reference",
                    "deformable_second_occurrence_bins_expectation_reference",
                    "deformable_second_occurrence_expectation_reference",
                )
                and ".layers.0." in prefix
                and occurrence == 1
            )
        )
        kind = (
            "vision_deformable_reference" if reference else "vision_deformable_scaled"
        )
    out = b.op(
        kind,
        dict(
            r=rows,
            h=heads,
            d=width // heads,
            n=count,
            refs=refs.shape[-1],
            sizes=b.config.feature_sizes,
            points=points,
        ),
        (rows, heads, width // heads),
        mem.view((mem.shape[0], heads, width // heads)),
        offsets.view((rows, heads, count, 2)),
        logits.view((rows, heads, count)),
        refs.view((rows, refs.shape[-1])),
        *scale,
    )
    return out.view(q.shape)


def bins(b):
    return b.checkpoint.regression_bins(
        b.graph,
        reference_order=b.decoder_arithmetic
        in (
            "reference",
            "expectation_reference",
            "bins_reference",
            "deformable_bins_reference",
            "deformable_first_bins_reference",
            "deformable_first_occurrence_bins_reference",
            "deformable_first_occurrence_bins_expectation_reference",
            "deformable_layer0_second_occurrence_bins_reference",
            "deformable_second_occurrence_bins_expectation_reference",
            "deformable_second_bins_reference",
            "bins_expectation_reference",
            "expectation_group1_deformable_reference",
        ),
    )


def expectation(b, corners, coordinates, radix):
    n = prod(corners.shape[:-1]) * coordinates
    return b.op(
        "vision_expectation_reference"
        if b.decoder_arithmetic
        in (
            "reference",
            "expectation_reference",
            "deformable_expectation_reference",
            "deformable_second_occurrence_bins_expectation_reference",
            "deformable_second_occurrence_expectation_reference",
            "deformable_first_occurrence_bins_expectation_reference",
            "deformable_first_occurrence_expectation_reference",
            "bins_expectation_reference",
            "expectation_group1_deformable_reference",
        )
        else "vision_expectation",
        dict(r=n, c=radix.shape[0]),
        (n,),
        corners.view((n, radix.shape[0])),
        radix,
    ).view((*corners.shape[:-1], coordinates))


def stats(b, values, softmax):
    rows, width = prod(values.shape[:-1]), values.shape[-1]
    return b.op(
        "vision_topstats",
        dict(r=rows, c=width, softmax=softmax),
        (rows, 5),
        values.view((rows, width)),
    )
