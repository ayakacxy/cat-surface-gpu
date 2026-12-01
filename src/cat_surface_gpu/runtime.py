"""Standalone package task cache and device selection without FlashCHARM dependencies."""

from contextlib import nullcontext
import os
from pathlib import Path
import sys


def cache_directory(name: str) -> Path:
    """Write target cache to the caller-specified location, defaulting to a task subdirectory in cwd."""
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Cache name must be a single directory component")
    root = Path(
        os.environ.get("CAT_SURFACE_CACHE_ROOT", Path.cwd() / ".work/cat-surface/cache")
    )
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_device(device: str) -> str:
    """Explicit devices never silently fall back; auto mode prefers an available local GPU."""
    if device != "auto":
        return device
    if sys.platform == "darwin":
        try:
            from .backends.metal.surf2sphere import _mlx

            _mlx()
            return "metal"
        except (ImportError, RuntimeError):
            return "cpu"
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            return "cuda"
    except (ImportError, RuntimeError):
        pass
    return "cpu"


def host_device_context(device: str):
    """Check CPU or Metal availability; CUDA context is managed by the original CLI."""
    if device == "metal":
        from .backends.metal.surf2sphere import _mlx

        _mlx()
    elif device != "cpu":
        raise ValueError("Device must be auto, cpu, metal, cuda or cuda:N")
    return nullcontext()
