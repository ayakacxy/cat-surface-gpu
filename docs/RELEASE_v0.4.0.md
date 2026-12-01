# CAT-Surface GPU v0.4.0

[English](RELEASE_v0.4.0.md) · [简体中文](RELEASE_v0.4.0.zh-CN.md)

Released on 2026-12-01.

v0.4.0 accelerates both spherical inflation and spherical registration across Metal, CUDA, and CPU, eliminates redundant topology construction during registration, and standardizes all source comments, docstrings, and runtime messages in English.

## Performance improvements

- **Metal spherical inflation**: switched threadgroup coordinate storage to `packed_float3` (25% lower shared-memory footprint), tuned threadgroup size to 96, factored `/ 3.0f` out of the inner triangle loop, and raised the compiled batch size to 500 sweeps. On Apple M5, end-to-end `cat-surf2sphere-gpu` drops from **2.183 s** to **1.446 s** (**1.51× faster** than v0.3.0, **25.44× faster** than upstream CAT-Surface `b0c2aa23` C CPU), with 4,999-sweep area smoothing dropping from 1.086 s to **0.585 s**.
- **CUDA spherical inflation**: factored `/ 3.0f` out of the tiled smoothing inner loop (`areal_smoothing`: 0.297 s → **0.260 s**, total compute 0.784 s → **0.684 s** on RTX 2080 Ti).
- **Spherical registration (CUDA, Metal, and CPU)**:
  - Reused shared source/target resampling topologies, target resampler, and smoothing topology across initial rotation and main registration passes, with binary topology caching enabled on all backends.
  - Added speculative Nelder–Mead batching (`[reflected, expanded, contracted]` and shrink steps evaluated in a single GPU batch) to halve CPU–GPU synchronization round-trips while keeping the exact same optimization trajectory.
  - Added in-kernel threadgroup `simd_sum` reduction for Metal rotation cost evaluation, removing global error-buffer writes.
  - Reduced the 81,920-face rotation spatial grid from `256³` to `128³` (8× lower memory footprint, faster grid build).
  - Removed redundant `SurfaceTopology` construction from CLI paired-mesh validation and optimized `GiftiSurface` degenerate-triangle checks with a float32 fast path and exact float64 fallback.
  - On Apple M5 Metal, `initial_rotation` drops from 0.772 s to **0.369 s** (**2.09× faster**) and end-to-end `cat-surfwarp-gpu` drops from **2.963 s** to **2.421 s** (**1.22× faster** than v0.3.0, **16.91× faster** than upstream CAT-Surface C CPU).

## Summary benchmarks (163,842-vertex `fsaverage`, warm caches)

| Platform | Backend | Sphere generation | Registration | Speedup vs. CAT C CPU |
| --- | --- | ---: | ---: | ---: |
| macOS (Apple M5) | Metal (MLX) | **1.446 s** | **2.421 s** | **25.4× / 16.9×** |
| Linux (RTX 2080 Ti) | CUDA (CuPy) | **0.684 s** compute* | **3.729 s** compute* | **83.0× / 36.6×** (v0.3.0 CLI baseline) |

*Linux server had elevated background CPU load during v0.4.0 verification; pure GPU compute timings improved over v0.3.0 (`0.784 s → 0.684 s` for inflation; `1.633 s → 1.001 s` for initial rotation). Full methodology and numerical comparisons are in [Benchmarks v0.4.0](BENCHMARKS_v0.4.0.md).

## Codebase and documentation

- Translated all source comments, docstrings, GPU kernel comments, and runtime error/log messages across `src/`, `scripts/`, `tools/`, and `tests/` into English.
- Updated `CONTRIBUTING.md` / `CONTRIBUTING.zh-CN.md` to reflect English as the source-code language.
- Refined all English and Simplified Chinese user documentation.

## Compatibility and verification

Requires Python 3.11+. All CLI options and Python APIs remain fully backward-compatible with v0.3.0. Verified with 60/60 passing CPU + CUDA tests on Linux RTX 2080 Ti and 51/51 passing CPU + Metal tests on Apple M5, with `max_dist = 0.000035` (sphere) and `max_dist = 0.0024` (registration) against v0.3.0.

[Download v0.4.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.4.0)
