"""Atomic artifact publication and content checksums."""

import json
import shutil
from akas.artifacts.read import artifacts
from akas.benchmarking.provenance import digest as checksum
from pathlib import Path


def publish(path, value):
    """Expose a manifest only after every referenced artifact exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _bundle_paths(source, out, relative):
    relative = Path(relative)
    if relative.is_absolute() or not (out / relative).resolve().is_relative_to(out):
        raise ValueError("source artifact must use a relative bundle path")
    path = (source / relative).resolve()
    if not path.is_relative_to(source):
        raise ValueError("source artifact path or checksum mismatch")
    return path, out / relative


def _checked_files(source, out, rows):
    for row in rows:
        relative = Path(row.get("path", row.get("artifact", "")))
        path, destination = _bundle_paths(source, out, relative)
        if checksum(path) != row["sha256"]:
            raise ValueError("source artifact path or checksum mismatch")
        yield path, destination
        entry = relative.with_suffix(".py")
        if (source / entry).is_file():
            yield _bundle_paths(source, out, entry)


def _install_region(files):
    """Reject collisions across all paths before adding any regional binaries."""
    destinations = {dst.resolve() for _, dst in files}
    if len(destinations) != len(files) or any(dst.exists() for dst in destinations):
        raise ValueError("region artifact path collision")
    for path, destination in files:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def copy(source, out, filename=None, *, kernels=None):
    """Copy a phase for rewriting, or append only the specified regional kernels."""
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("output must be separate from the input bundle")
    if kernels is not None:
        if filename is not None or not kernels:
            raise ValueError("expected a phase filename or a nonempty kernel selection")
        _install_region(list(_checked_files(source, out, artifacts(kernels))))
        return
    if filename is None:
        filename = "prefill.json"
    path, target = _bundle_paths(source, out, filename)
    manifest = json.loads(path.read_text())
    # Validate everything before changing the destination.
    files = list(_checked_files(source, out, artifacts(manifest["kernels"])))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    for path, destination in files:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        shutil.copyfile(path, destination)
    return manifest
