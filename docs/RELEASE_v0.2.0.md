# CAT-Surface GPU v0.2.0

[English](RELEASE_v0.2.0.md) · [简体中文](RELEASE_v0.2.0.zh-CN.md)

Released on 2026-10-13.

v0.2.0 rewrites spherical inflation and registration as a standalone Python package using NumPy, Numba, and CuPy, replacing the v0.1 PyTorch/Triton implementation and bundled CAT executables.

## Key changes

- Implemented spherical inflation, sulcal depth features, initial rigid rotation, spherical resampling, DARTEL registration, pole averaging, and GIFTI I/O in Python.
- Added `Surf2SphereParameters`, `SurfWarpParameters`, `surf_to_sphere_cupy()`, and `surfwarp_cupy()`.
- Retained the `cat-surf2sphere-gpu` and `cat-surfwarp-gpu` CLI tools with progress reporting and streamlined options.
- Added GIFTI metadata preservation and degenerate-triangle validation.
- Fixed division by zero when fixed-iteration PCG reaches an exact zero residual.
- Distributed a pure-Python wheel, source archive, pinned upstream CAT-Surface source, CycloneDX inventory, and SHA-256 checksums.

## Compatibility

Requires Python 3.11+, an NVIDIA GPU, and a matching CuPy installation; PyTorch, Triton, and bundled CAT helpers are no longer needed. See the [v0.2.0 migration guide](https://github.com/ayakacxy/cat-surface-gpu/blob/v0.2.0/docs/MIGRATION.md) for CLI and API changes.

The algorithm reference is CAT-Surface `b0c2aa2395ea4957a331b9444fb54c7716b6572d`. Registration defaults to 40-iteration FP64 PCG (with FMG also available).

## Verification and benchmarks

All 57 tests (including 8 CUDA tests) passed on an RTX 2080 Ti, and both CLI commands completed end-to-end on 163,842-vertex `fsaverage` meshes with exact triangle preservation and valid finite geometry.

In post-release fresh-process benchmarks with warm caches, GPU medians were **10.340 s** for sphere generation (20.96× faster than the 216.722 s CAT-Surface C CPU reference), **32.550 s** for PCG registration (5.60× faster than the 182.182 s C reference), and **164.697 s** for FMG registration. See [v0.2.0 Benchmarks](BENCHMARKS_v0.2.0.md) and [validation-v0.2.0.json](validation-v0.2.0.json).

[Download v0.2.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.2.0) · [Installation](https://github.com/ayakacxy/cat-surface-gpu/blob/v0.2.0/README.md)
