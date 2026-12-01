# CAT-Surface GPU v0.3.0

[English](RELEASE_v0.3.0.md) · [简体中文](RELEASE_v0.3.0.zh-CN.md)

Released on 2026-10-18.

v0.3.0 introduces cross-platform CPU and Apple Silicon Metal backends and substantially speeds up CUDA spherical inflation and registration.

## New features

- **CPU backend**: NumPy/Numba execution across Linux, Windows, and macOS.
- **Apple Silicon Metal backend**: GPU acceleration on macOS `arm64` via MLX.
- **Unified device selection**: `--device {cuda,cuda:N,metal,cpu,auto}` in both CLI commands, plus `surf_to_sphere(..., device=...)` in Python.
- **Cross-platform CI**: automated CPU test and packaging checks on Linux, Windows, and macOS.

## Performance highlights

- Shared-memory tiled CUDA area smoothing, preserving ordered vertex updates and all 4,999 default sweeps.
- Mixed-precision GPU registration: FP32 feature solves and DARTEL updates with FP64 geometry assembly and final velocity exponentiation (40 PCG iterations by default).
- Reusable topology and target-feature caches, avoiding redundant validation across repeated passes.

End-to-end single-hemisphere medians on 163,842-vertex `fsaverage` meshes (3 warm fresh-process runs):

| Platform | Backend | Sphere generation | Registration | Speedup vs. CAT C CPU |
| --- | --- | ---: | ---: | ---: |
| Linux (RTX 2080 Ti) | CUDA (CuPy) | **2.612 s** | **4.983 s** | **83.0× / 36.6×** |
| macOS (Apple M5) | Metal (MLX) | **2.183 s** | **2.963 s** | **16.9× / 13.8×** |
| macOS (Apple M5) | CPU (Numba) | **10.511 s** | **11.076 s** | **3.5× / 3.7×** |

Compared with v0.2.0 CUDA on the same RTX 2080 Ti host, v0.3.0 is **3.05×** faster for sphere generation and **4.11×** faster for registration. Full details, cold-start timings, and numerical comparisons are in the [v0.3.0 benchmark report](BENCHMARKS_v0.3.0.md).

## Compatibility

Requires Python 3.11+. Existing CLI command names, arguments, and CUDA array APIs remain backward-compatible, with `--device cuda` as the default (use `--device auto` for automatic backend selection).

`surfwarp_cupy()` accepts `backend="cpu"`, `"cupy"`, or `"metal"`. Metal uses PCG with `pcg_check_interval=0`; CPU and CUDA also support FMG. See the [migration guide](MIGRATION.md) for API details and the [README](../README.md) for installation.

[Download v0.3.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.3.0)
