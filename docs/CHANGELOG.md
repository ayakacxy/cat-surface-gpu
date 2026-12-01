# Changelog

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

## [0.3.0] - 2026-10-18

### Added

- Cross-platform CPU backend (NumPy / Numba) for Linux, Windows, and macOS.
- Apple Silicon Metal backend powered by MLX.
- Unified device selection (`cuda`, `cuda:N`, `metal`, `cpu`, `auto`) in both CLI commands and `surf_to_sphere()`.
- Cross-platform CPU CI across Linux, Windows, and macOS.

### Changed

- Accelerated CUDA area smoothing with shared-memory tiles while keeping the ordered update schedule and 4,999 default sweeps.
- Switched GPU feature solves and DARTEL updates to FP32 while keeping geometry assembly and final velocity exponentiation in FP64.
- Added fixed-topology and target-feature caching and eliminated redundant validation passes during multi-run registration.
- Refreshed English and Simplified Chinese documentation.

[Release notes](RELEASE_v0.3.0.md) · [Benchmarks](BENCHMARKS_v0.3.0.md)

## [0.2.0] - 2026-10-13

### Added

- Pure-Python implementations of surface geometry, sulcal depth features, initial rotation, spherical resampling, and DARTEL registration.
- Parameter dataclasses and array-oriented Python APIs for inflation and registration.
- Degenerate-triangle validation and GIFTI metadata preservation.

### Changed

- Replaced PyTorch, Triton, and bundled C helper binaries with NumPy, Numba, and CuPy.
- Updated the upstream CAT-Surface reference to `b0c2aa23`.
- Set the default registration linear solver to 40-iteration FP64 PCG.
- Moved to a platform-independent `py3-none-any` wheel and streamlined CLI flags.

### Fixed

- Division by zero when a fixed-iteration PCG solve reaches an exact zero residual.

[Release notes](RELEASE_v0.2.0.md) · [Benchmarks](BENCHMARKS_v0.2.0.md)

## [0.1.0] - 2026-08-21

### Added

- PyTorch/Triton spherical inflation and FP64 DARTEL registration.
- Initial rotation, spherical resampling, pole averaging, and GIFTI output.
- Linux x86-64 CPU reference and helper binaries built from CAT-Surface `628b6851`, with source archives and build scripts.
- CLI tools, Conda environment definition, CPU/CUDA test suites, and benchmark scripts.
- Platform wheel, Linux bundle, source archives, CycloneDX dependency inventory, and SHA-256 checksums.

[Release notes](RELEASE_v0.1.0.md) · [Benchmarks](BENCHMARKS.md)

[0.3.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.3.0
[0.2.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.2.0
[0.1.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0
