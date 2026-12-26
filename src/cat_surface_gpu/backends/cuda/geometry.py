"""Lightweight CUDA vector operations shared by CAT geometry kernels."""

from __future__ import annotations

from cat_surface_gpu._kernels import load_kernel

HEADER = load_kernel(__package__, "geometry.cuh")

__all__ = ["HEADER"]
