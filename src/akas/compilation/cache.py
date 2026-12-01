"""Reuse immutable content-addressed compiler and schedule caches."""

import os
from pathlib import Path
import shutil


def copy_immutable(source, target):
    target = Path(target)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def seed(
    destination, sources, *, include_search_cache=True, qualified_operations=False
):
    def link(source, target):
        if not Path(target).exists():
            copy_immutable(source, target)

    names = (
        ("search-cache", "search-kernels", "compiler-cache")
        if include_search_cache
        else ("search-kernels", "compiler-cache")
    )
    for previous in sources:
        if qualified_operations and not include_search_cache:
            # Only final operation evidence is portable. qualify() matches the
            # full operation, compiler, source, settings and device identity.
            for record in (Path(previous) / "search-cache").glob("*.op.json"):
                target = Path(destination) / "search-cache" / record.name
                target.parent.mkdir(parents=True, exist_ok=True)
                link(record, target)
        for name in names:
            cache = Path(previous) / name
            if cache.is_dir():
                shutil.copytree(
                    cache,
                    Path(destination) / name,
                    copy_function=link,
                    dirs_exist_ok=True,
                )
