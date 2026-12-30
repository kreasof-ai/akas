"""HIP bindings for DFlash2 draft-head primitives."""

from akas.ops.dflash import kernel as _kernel
from akas.ops.dflash.definition import IMPLEMENTATIONS as _CHOICES


_BINDINGS = {
    "dynamic_conv": "_dynamic_conv",
    "topk": "_topk",
    "path": "_path",
    "path_lattice": "_path_lattice",
    "sample_path": "_sample_path",
    "lattice": "_lattice",
    "tree_lattice": "_tree_lattice",
    "ze_lattice": "_ze_lattice",
    "certificate": "_certificate",
    "sampler": "_sampler",
    "gumbel_sample": "_gumbel_sample",
    "gumbel_stateful": "_gumbel_stateful",
    "vocab_map": "_vocab_map",
    "context_gather": "_context_gather",
    "conv_verify_tree": "_conv_verify_tree",
    "conv_commit_tree": "_conv_commit_tree",
    "tree_attention": "_tree_attention",
    "tree_positions": "_tree_positions",
    "cache_commit_tree": "_cache_commit_tree",
}


IMPLEMENTATIONS = tuple(choice for choice in _CHOICES if choice.provider == "hip")


def __getattr__(name):
    target = _BINDINGS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def factory(spec, schedule):
        return getattr(_kernel, target)(spec, schedule)

    return factory
