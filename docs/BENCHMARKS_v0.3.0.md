# Benchmarks: v0.3.0

[English](BENCHMARKS_v0.3.0.md) · [简体中文](BENCHMARKS_v0.3.0.zh-CN.md)

This report compares `cat-surface-gpu` v0.3.0 against both the upstream [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) C CPU reference and `cat-surface-gpu` v0.2.0 across Linux (NVIDIA CUDA) and macOS (Apple Silicon Metal and CPU).

Raw measurements, commands, input hashes, and geometry checks are archived in:

- Linux CUDA / v0.2.0 comparison: [benchmark-v0.3.0.json](benchmark-v0.3.0.json) (upstream C baseline from [benchmark-v0.2.0.json](benchmark-v0.2.0.json))
- macOS Apple M5 Metal / CPU / CAT-Surface C comparison: [benchmark-v0.3.0-macos-metal.json](benchmark-v0.3.0-macos-metal.json)

## Shared inputs and protocol

All single-hemisphere benchmarks use the same four public `fsaverage` GIFTI surfaces (163,842 vertices and 327,680 triangles each, verified by identical SHA-256 hashes):

- **Sphere generation**: `lh.white.gii` with `stop_at=10` (all 4,999 area-smoothing sweeps).
- **Spherical registration**: `lh.white.gii` / `lh.sphere.gii` registered to `rh.white.gii` / `rh.sphere.gii` (`steps=2`, `runs=2`, initial rotation and pole averaging enabled, `512 × 256` grid).
- **Solver**: upstream CAT-Surface uses FMG; `cat-surface-gpu` defaults to 40-iteration PCG (`pcg_check_interval=0`).

Each timed run spawns a fresh process and measures wall-clock time from process start to exit, covering imports, GIFTI reading, validation, cache loading, computation, and compressed GIFTI output. Tables report the median and range over three warm-cache runs; cold-start first runs are reported separately.

## Linux (Intel Xeon Gold 6230 + NVIDIA RTX 2080 Ti)

Measured on 2026-10-18 (Linux x86-64, Python 3.11.15, CuPy 14.2.0, NumPy 2.3.0, SciPy 1.17.1, Numba 0.64.0, nibabel 5.3.3, 8 CPU threads, `rotation_point_chunk=12288`). The upstream CAT-Surface C reference (`b0c2aa23`, GCC 9.4.0 `-O2 -fPIC`) was measured on the same machine and identical input files in the v0.2.0 session.

| Command | CAT-Surface C CPU | v0.2.0 CUDA | v0.3.0 CUDA | Speedup vs. C CPU | Speedup vs. v0.2.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sphere generation | 216.722 s | 7.968 s | **2.612 s** (2.601–2.648 s) | **83.0×** | **3.05×** |
| Spherical registration | 182.182 s | 20.479 s | **4.983 s** (4.967–5.116 s) | **36.6×** | **4.11×** |

Cold-start first runs on v0.3.0 CUDA (starting from empty application caches) took **14.050 s** for sphere generation and **11.700 s** for registration.

The gain from v0.2.0 to v0.3.0 comes from shared-memory tiled CUDA smoothing, FP32 feature and DARTEL kernels (retaining FP64 geometry assembly and final velocity exponentiation), and cached topology and target features.

### Numerical comparison (v0.3.0 CUDA vs. v0.2.0 CUDA)

Both versions preserve triangle indices exactly, produce finite coordinates with no zero-area triangles, and are bit-reproducible across repeated runs.

| Metric (v0.3.0 vs. v0.2.0) | Sphere generation | Registration |
| --- | ---: | ---: |
| Max absolute coordinate difference | 0.000244141 | 0.001388580 |
| Max Euclidean vertex distance | 0.000286091 | 0.001632973 |
| Max angular difference | 0.000227° | 0.093562° |
| 99th-percentile angular difference | 0.000195° | 0.048106° |
| Corresponding face normals with negative dot product | 0 | 34 |

Coordinate and distance metrics are in GIFTI coordinate units; angular differences compare normalized vertex directions. These metrics quantify numerical consistency across releases rather than anatomical alignment accuracy.

## macOS (Apple M5: Metal, CPU, and CAT-Surface C CPU)

Measured on 2026-12-01 on Apple M5 (macOS `arm64`, Python 3.11.14, MLX 0.32.2, NumPy 2.3.0, SciPy 1.17.1, Numba 0.64.0, nibabel 5.3.3, 8 CPU threads). The upstream CAT-Surface `b0c2aa23` C reference was compiled natively for `arm64` with Apple Clang `-O2 -fPIC` and benchmarked in the same session on the identical `fsaverage` inputs.

| Command | CAT-Surface C CPU (`arm64`) | v0.3.0 CPU (Numba) | v0.3.0 Metal (MLX) | Metal vs. C CPU | CPU vs. C CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sphere generation | 36.785 s (36.590–36.846 s) | 10.511 s (10.471–11.321 s) | **2.183 s** (2.164–2.332 s) | **16.85×** | **3.50×** |
| Spherical registration | 40.942 s (37.712–42.087 s) | 11.076 s (9.986–12.707 s) | **2.963 s** (2.901–3.543 s) | **13.82×** | **3.70×** |

Cold-start first runs on Apple M5 took **5.967 s** (Metal sphere), **5.287 s** (Metal registration), **10.462 s** (CPU sphere), and **13.324 s** (CPU registration).

### Numerical comparison against CAT-Surface C CPU (`b0c2aa23`)

All Metal and CPU outputs preserve triangle indices exactly, have finite coordinates, and contain zero degenerate triangles. Differences below are in GIFTI coordinate units (sphere radius ~72 mm for inflation, unit sphere for registration):

| Comparison vs. CAT-Surface C CPU | Coord abs. diff (max / mean / p99) | Vertex distance (max / mean / p99) |
| --- | ---: | ---: |
| Sphere generation — Metal (MLX) | 0.0578 / 0.0187 / 0.0501 | 0.0623 / 0.0365 / 0.0613 |
| Sphere generation — CPU (Numba) | 0.0578 / 0.0188 / 0.0501 | 0.0623 / 0.0365 / 0.0613 |
| Registration — Metal (MLX, PCG) | 0.1663 / 0.0128 / 0.0965 | 0.1668 / 0.0276 / 0.1224 |
| Registration — CPU (Numba, PCG) | 0.1662 / 0.0128 / 0.0965 | 0.1666 / 0.0276 / 0.1222 |

Differences from the C reference are consistent across CPU, CUDA, and Metal and reflect parallel color-group vertex updates during inflation and the PCG vs. FMG solver choice during registration. Directly comparing Metal (FP32) against CPU (FP64) within v0.3.0 yields a maximum angular difference of **0.000053°** (p99 `0.000040°`, max vertex distance `0.000067`) for sphere generation and **0.0761°** (p99 `0.0445°`, max vertex distance `0.001328`) for registration.

## Bilateral workflow timing (Linux RTX 2080 Ti)

To evaluate a typical two-hemisphere pipeline, public `fsaverage` white surfaces were resampled to 61,442 vertices per hemisphere, then serially inflated, upsampled to 245,762 vertices, and registered in a single Python process with inputs, templates, and fixed topology preloaded.

| Timing scope | Median (3 warm runs) |
| --- | ---: |
| Both hemispheres end-to-end (including writing 4 compressed GIFTI files) | 9.731 s |
| Sum of internal inflation and registration timers | 5.771 s |

The end-to-end figure includes mesh upsampling, validation, and GIFTI output, while excluding process startup and initial input loading.

## Reproducing the version comparison

After installing the CUDA dependencies from the [README](../README.md), run the benchmark script from the repository root against `fsaverage` surfaces (or any valid source/target pair). The example below exports v0.2.0 as the baseline:

```bash
mkdir -p .work/version-benchmark/{tmp,cache,baseline}
export TMPDIR="$PWD/.work/version-benchmark/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$PWD/.work/version-benchmark/cache"
export PYTHONDONTWRITEBYTECODE=1

git archive v0.2.0 src | tar -x -C .work/version-benchmark/baseline

python tools/benchmark_versions.py \
  --baseline-source .work/version-benchmark/baseline/src \
  --candidate-source src \
  --source-surface /path/to/fsaverage/lh.white.gii \
  --source-sphere /path/to/fsaverage/lh.sphere.gii \
  --target-surface /path/to/fsaverage/rh.white.gii \
  --target-sphere /path/to/fsaverage/rh.sphere.gii \
  --work-dir .work/version-benchmark/results \
  --device cuda --repeats 3 --threads 8
```

Point `--work-dir` to a new directory. The script isolates caches per version, runs one cold pass followed by three timed passes, checks repeatability and output geometry, and writes `report.json`, logs, and output surfaces.
