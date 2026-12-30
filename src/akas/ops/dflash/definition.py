"""Contracts and HIP implementations for DFlash2 draft-head primitives."""

from akas.kernels.spec import Implementation, OutputABI
from akas.ops.dflash.validation import VALIDATIONS as VALIDATIONS


OUTPUT_ARGUMENTS = {
    "reference": {
        "dflash_dynamic_conv": OutputABI((-1,), ("out",)),
        "dflash_topk": OutputABI((-3, -2, -1), ("candidates", "unary", "mass")),
        "dflash_path": OutputABI((-1,), ("out",)),
        "dflash_path_lattice": OutputABI((-1,), ("out",)),
        "dflash_sample_path": OutputABI((-1,), ("out",)),
        "dflash_lattice": OutputABI((-1,), ("out",)),
        "dflash_tree_lattice": OutputABI((-1,), ("packed",)),
        "dflash_ze_lattice": OutputABI((-1,), ("out",)),
        "dflash_certificate": OutputABI((-3, -2, -1), ("accepted", "count", "emitted")),
        "dflash_sampler": OutputABI((-1,), ("adjusted",)),
        "dflash_gumbel": OutputABI((-1,), ("sampled",)),
        "dflash_gumbel_stateful": OutputABI((-2, -1), ("sampled", "history")),
        "dflash_vocab_map": OutputABI((-1,), ("out",)),
        "dflash_context_gather": OutputABI((-1,), ("out",)),
        "dflash_conv_verify_tree": OutputABI((3, 4), ("journal", "out")),
        "dflash_conv_commit_tree": OutputABI((0,), ("state",)),
        "dflash_tree_attention": OutputABI((-1,), ("out",)),
        "dflash_tree_positions": OutputABI((-1,), ("out",)),
        "dflash_cache_commit_tree": OutputABI((0, 1), ("kc", "vc")),
    }
}

IMPLEMENTATIONS = tuple(
    Implementation(
        kind,
        "akas.ops.dflash.hip",
        "reference",
        provider="hip",
        factory=factory,
        space=(("queries_per_block", (4, 1, 2, 8, 16)),)
        if kind == "dflash_tree_attention"
        else (),
        name="dflash.hip." + factory,
    )
    for kind, factory in (
        ("dflash_dynamic_conv", "dynamic_conv"),
        ("dflash_topk", "topk"),
        ("dflash_path", "path"),
        ("dflash_path_lattice", "path_lattice"),
        ("dflash_sample_path", "sample_path"),
        ("dflash_lattice", "lattice"),
        ("dflash_tree_lattice", "tree_lattice"),
        ("dflash_ze_lattice", "ze_lattice"),
        ("dflash_certificate", "certificate"),
        ("dflash_sampler", "sampler"),
        ("dflash_gumbel", "gumbel_sample"),
        ("dflash_gumbel_stateful", "gumbel_stateful"),
        ("dflash_vocab_map", "vocab_map"),
        ("dflash_context_gather", "context_gather"),
        ("dflash_conv_verify_tree", "conv_verify_tree"),
        ("dflash_conv_commit_tree", "conv_commit_tree"),
        ("dflash_tree_attention", "tree_attention"),
        ("dflash_tree_positions", "tree_positions"),
        ("dflash_cache_commit_tree", "cache_commit_tree"),
    )
)


def tree_commit(graph, commit, *, accepted="tree_accepted"):
    """Compose accepted-path convolution and KV-cache repair for a tree verify."""
    for call in graph.calls:
        if call.kind == "dflash_conv_verify_tree":
            fields = (
                dict(call.bindings)
                if call.bindings
                else dict(
                    zip(
                        ("x", "w", "state", "journal", "out", "parent"),
                        call.arguments,
                    )
                )
            )
            commit(
                "dflash_conv_commit_tree",
                call.parameters,
                state=commit.buffers[fields["state"]],
                journal=commit.buffers[fields["journal"]],
                accepted=commit.buffers[accepted],
            )
        elif call.kind == "dflash_tree_attention":
            fields = (
                dict(call.bindings)
                if call.bindings
                else dict(
                    zip(
                        (
                            "q",
                            "kc",
                            "vc",
                            "positions",
                            "depth_positions",
                            "parent",
                            "out",
                        ),
                        call.arguments,
                    )
                )
            )
            commit(
                "dflash_cache_commit_tree",
                call.parameters,
                kc=commit.buffers[fields["kc"]],
                vc=commit.buffers[fields["vc"]],
                positions=commit.buffers[fields["positions"]],
                parent=commit.buffers[fields["parent"]],
                accepted=commit.buffers[accepted],
            )
