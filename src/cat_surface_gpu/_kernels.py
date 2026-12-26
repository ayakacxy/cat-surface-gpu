"""Shared loader for packaged CUDA (.cuh/.cu) and Metal (.metal) kernel sources."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import Iterable


@lru_cache(maxsize=256)
def load_kernel(package: str, filename: str, *, subdir: str = "kernels") -> str:
    """Read a UTF-8 kernel source file packaged alongside a backend module."""
    resource = files(package)
    if subdir:
        resource = resource.joinpath(subdir)
    return resource.joinpath(filename).read_text(encoding="utf-8")


def compose_kernel_sources(
    package: str,
    filenames: Iterable[str],
    *,
    subdir: str = "kernels",
    separator: str = "\n",
) -> str:
    """Concatenate multiple kernel source files in caller order."""
    return separator.join(
        load_kernel(package, name, subdir=subdir) for name in filenames
    )


__all__ = ["compose_kernel_sources", "load_kernel"]
