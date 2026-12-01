# Benchmarks: v0.4.0

[English](BENCHMARKS_v0.4.0.md) · [简体中文](BENCHMARKS_v0.4.0.zh-CN.md)

This report compares `cat-surface-gpu` v0.4.0 against both the upstream [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) C CPU reference and `cat-surface-gpu` v0.3.0 on the same 163,842-vertex `fsaverage` surfaces.

Raw measurements are archived in:

- macOS Apple M5 v0.4.0 Metal: [benchmark-v0.4.0-macos-metal.json](benchmark-v0.4.0-macos-metal.json) (paired CAT-Surface C & v0.3.0 baseline in [benchmark-v0.3.0-macos-metal.json](benchmark-v0.3.0-macos-metal.json))
- Linux RTX 2080 Ti v0.3.0 & C CPU baseline: [benchmark-v0.3.0.json](benchmark-v0.3.0.json) and [benchmark-v0.2.0.json](benchmark-v0.2.0.json)

## Shared inputs and protocol

All single-hemisphere benchmarks use identical public `fsaverage` GIFTI surfaces (163,842 vertices, 327,680 triangles):

- **Sphere generation**: `lh.white.gii`, `stop_at=10` (all 4,999 area-smoothing sweeps).
- **Spherical registration**: `lh.white.gii` / `lh.sphere.gii` registered to `rh.white.gii` / `rh.sphere.gii` (`steps=2`, `runs=2`, initial rotation and pole averaging enabled, `512 × 256` grid, 40 PCG iterations; upstream CAT-Surface C uses FMG).

End-to-end timings spawn fresh processes and measure wall-clock time from process launch to exit over three warm-cache repetitions.

## macOS (Apple M5: Metal vs. v0.3.0 vs. CAT-Surface C CPU)

Measured on 2026-12-01 (Apple M5, macOS `arm64`, Python 3.11.14, MLX 0.32.2, NumPy 2.3.0, SciPy 1.17.1, Numba 0.64.0, nibabel 5.3.3, 8 CPU threads). Upstream CAT-Surface `b0c2aa23` was compiled natively for `arm64` with Apple Clang `-O2 -fPIC`.

| Command | CAT-Surface C CPU (`arm64`) | v0.3.0 Metal | v0.4.0 Metal | vs. v0.3.0 | vs. C CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sphere generation | 36.785 s | 2.183 s | **1.446 s** (1.443–1.467 s) | **1.51×** | **25.44×** |
| Spherical registration | 40.942 s | 2.963 s | **2.421 s** (2.295–2.431 s) | **1.22×** | **16.91×** |

Stage-level compute breakdown on Apple M5 Metal:

- **Sphere generation compute**: `1.403 s → 0.815 s` (**1.72×**), with 4,999-sweep `areal_smoothing` dropping from `1.086 s` to **`0.585 s`** (**1.86×**).
- **Registration compute**: `2.162 s → 1.554 s` (**1.39×**), with `initial_rotation` dropping from `0.772 s` to **`0.369 s`** (**2.09×**).

### Numerical consistency (Apple M5 Metal)

All outputs preserve triangle indices exactly, have finite coordinates, and contain zero degenerate triangles (GIFTI coordinate units; ~72 mm sphere radius for inflation, unit sphere for registration):

| Comparison | Max vertex distance | Mean vertex distance | p99 vertex distance | Max angular diff |
| --- | ---: | ---: | ---: | ---: |
| Sphere — v0.4.0 vs. v0.3.0 | 0.000035 | 0.000008 | — | 0.000028° |
| Sphere — v0.4.0 vs. CAT-Surface C | 0.062320 | 0.036486 | 0.061291 | — |
| Registration — v0.4.0 vs. v0.3.0 | 0.002432 | 0.000489 | — | 0.139329° |
| Registration — v0.4.0 vs. CAT-Surface C | 0.166636 | 0.027541 | 0.122127 | — |

## Linux (Intel Xeon Gold 6230 + NVIDIA RTX 2080 Ti)

On the RTX 2080 Ti host (Linux x86-64, CuPy 14.2.0, 8 CPU threads), all 60 CPU + CUDA tests passed. Because the server had elevated background CPU load during the v0.4.0 check, we report pure GPU compute stage comparisons alongside the clean v0.3.0 end-to-end CLI baseline:

| Stage / metric | v0.3.0 CUDA | v0.4.0 CUDA | v0.4.0 vs. v0.3.0 max vertex dist |
| --- | ---: | ---: | ---: |
| Sphere generation compute (`areal_smoothing`) | 0.784 s (0.297 s) | **0.684 s** (**0.260 s**) | 0.000033 |
| Initial rotation (`initial_rotation`) | 1.633 s | **1.001 s** | 0.002358 (full warp) |

For the clean-host end-to-end Linux CLI comparison against CAT-Surface C CPU (`216.722 s` sphere / `182.182 s` registration vs. `2.612 s` / `4.983 s` in v0.3.0, **83.0× / 36.6×** speedup), see [Benchmarks v0.3.0](BENCHMARKS_v0.3.0.md).

[Documentation](README.md) · [Project README](../README.md)
