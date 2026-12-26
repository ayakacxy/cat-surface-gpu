# CAT-Surface GPU v0.5.0

[English](RELEASE_v0.5.0.md) · [简体中文](RELEASE_v0.5.0.zh-CN.md)

Released on 2026-12-26.

v0.5.0 reorganizes the GPU backend codebase by separating all CUDA and Metal kernel sources from Python modules into dedicated kernel subpackages and extracting CUDA DARTEL routines into their own backend module, making GPU kernels easier to inspect, maintain, and extend.

## Codebase structure and packaging

- **Standalone GPU kernel sources**: moved all 11 CUDA kernels (`.cuh`) and 22 Metal kernels (`.metal`) out of inline Python string literals into `src/cat_surface_gpu/backends/cuda/kernels/` and `src/cat_surface_gpu/backends/metal/kernels/`.
- **Unified kernel loader**: added `cat_surface_gpu._kernels` (`load_kernel` and `compose_kernel_sources`) backed by `importlib.resources` and `functools.lru_cache` to load packaged kernel sources on demand.
- **CUDA DARTEL separation**: moved the CUDA DARTEL kernels and fused PCG solver from `src/cat_surface_gpu/dartel.py` into `src/cat_surface_gpu/backends/cuda/dartel.py`, keeping shared/CPU DARTEL code isolated from CUDA-specific orchestration.
- **Packaging and verification**: updated `pyproject.toml` (`package-data`), `MANIFEST.in`, `scripts/verify_release.py`, and CI wheel verification so every `.cuh` and `.metal` file is packaged in wheels and source archives and checked during release verification.
- **Documentation**: updated [Implementation](IMPLEMENTATION.md) and [Building from Source](BUILDING.md) in English and Simplified Chinese to match the modular layout.

## Compatibility and numerical equivalence

Requires Python 3.11+. All CLI options, Python APIs, numerical algorithms, and runtime performance remain unchanged from v0.4.0 (see [Benchmarks v0.4.0](BENCHMARKS_v0.4.0.md)). Verified against the CPU and Apple Silicon Metal test suite on Apple M5, along with static kernel-reference checks across all 33 CUDA and Metal kernel files and clean wheel installation checks.

[Download v0.5.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.5.0)
