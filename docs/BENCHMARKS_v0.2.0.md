# Benchmarks: v0.2.0

[English](BENCHMARKS_v0.2.0.md) · [简体中文](BENCHMARKS_v0.2.0.zh-CN.md)

Measured on 2026-10-13 comparing the v0.2.0 wheel against the unmodified CAT-Surface C CPU reference (`b0c2aa2395ea4957a331b9444fb54c7716b6572d`). Individual runs, parameters, input hashes, and geometry comparisons are archived in [benchmark-v0.2.0.json](benchmark-v0.2.0.json).

## Test environment and inputs

| Item | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2080 Ti (11 GiB) |
| CPU | Dual-socket Intel Xeon Gold 6230 @ 2.10 GHz |
| Python / CuPy | 3.11.15 / 14.2.0 |
| NumPy / SciPy / Numba / nibabel | 2.3.0 / 1.17.1 / 0.64.0 / 5.3.3 |
| CUDA runtime | 12.6 |
| Numba CPU threads | 8 |
| C reference build | GCC 9.4.0, `-O2 -fPIC`, static libraries |
| Input meshes | Public `fsaverage` surfaces (163,842 vertices, 327,680 triangles each) |
| Inflation settings | `stop_at=10` (all 4,999 area-smoothing sweeps) |
| Registration settings | `steps=2`, `runs=2`, pole averaging and rotation enabled, `512 × 256` grid, type-5 features |
| GPU solver | Default PCG (40 iterations); FMG measured separately |

Sphere generation runs on `lh.white.gii`; registration maps `lh.white.gii` / `lh.sphere.gii` to `rh.white.gii` / `rh.sphere.gii`. The C reference uses its default internal threading.

## End-to-end CLI timings

Medians and ranges over three fresh-process runs with warm caches, alternating execution order between rounds. Timings span process launch to exit, including imports, GIFTI reading, CUDA setup, computation, and GIFTI output.

| Component | CAT-Surface C CPU median | GPU v0.2.0 median | Speedup | CPU range | GPU range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sphere generation | 216.722 s | 10.340 s | 20.96× | 212.922–263.969 s | 9.907–13.642 s |
| Registration (default PCG) | 182.182 s | 32.550 s | 5.60× | 180.606–186.225 s | 28.075–35.514 s |
| Registration (FMG) | 182.182 s | 164.697 s | 1.11× | 180.606–186.225 s | 129.926–179.939 s |

The C reference uses FMG, so the default PCG row reflects both GPU acceleration and the solver change. Cold-start first GPU runs (sharing a newly initialized cache in sequence) took **17.766 s** for sphere generation, **48.985 s** for PCG registration, and **130.208 s** for FMG registration.

## Numerical comparison

All outputs preserve triangle indices exactly, with finite coordinates and no zero-area triangles. Each cell reports the largest value across the three paired comparisons in GIFTI coordinate units.

| Component | Coordinate abs. diff (max / mean / p99) | Vertex Euclidean distance (max / mean / p99) |
| --- | ---: | ---: |
| Sphere generation | 0.057757 / 0.018752 / 0.050117 | 0.062416 / 0.036491 / 0.061337 |
| Registration (PCG) | 0.166157 / 0.012807 / 0.096529 | 0.166649 / 0.027569 / 0.122179 |
| Registration (FMG) | 0.165802 / 0.012483 / 0.095415 | 0.166345 / 0.026878 / 0.122087 |

Small coordinate differences stem from parallel color-group vertex updates on GPU (versus serial updates in C) and solver differences.

## Reproducing the comparison

Install v0.2.0 and use `tools/benchmark_cat_surface.py` from this repository. The Linux example below builds the pinned CAT-Surface C reference under `.work/performance`:

```bash
mkdir -p .work/performance/{tmp,cache/pip,cache/numba,cache/cupy,cache/cuda,source}
export TMPDIR="$PWD/.work/performance/tmp" TMP="$PWD/.work/performance/tmp" TEMP="$PWD/.work/performance/tmp"
export XDG_CACHE_HOME="$PWD/.work/performance/cache"
export PIP_CACHE_DIR="$PWD/.work/performance/cache/pip"
export NUMBA_CACHE_DIR="$PWD/.work/performance/cache/numba"
export CUPY_CACHE_DIR="$PWD/.work/performance/cache/cupy"
export CUDA_CACHE_PATH="$PWD/.work/performance/cache/cuda"
export PYTHONPYCACHEPREFIX="$PWD/.work/performance/cache/pycache"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMBA_NUM_THREADS=8

gh release download v0.2.0 --repo ayakacxy/cat-surface-gpu \
  --pattern 'CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d.tar.gz' \
  --dir .work/performance/source

tar -xf .work/performance/source/CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d.tar.gz \
  -C .work/performance/source
CAT_REFERENCE_ROOT="$PWD/.work/performance/source/CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d"
(
  cd "$CAT_REFERENCE_ROOT"
  NOCONFIGURE=1 ./autogen.sh
  CFLAGS='-O2 -fPIC' ./configure --disable-shared --enable-static
  make -j8 libCAT.la
  make -C Progs -j8 CAT_Surf2Sphere CAT_SurfWarp
)
```

Then run the paired benchmark:

```bash
python tools/benchmark_cat_surface.py \
  --reference-sphere "$CAT_REFERENCE_ROOT/Progs/CAT_Surf2Sphere" \
  --reference-warp "$CAT_REFERENCE_ROOT/Progs/CAT_SurfWarp" \
  --source-surface /path/to/fsaverage/lh.white.gii \
  --source-sphere /path/to/fsaverage/lh.sphere.gii \
  --target-surface /path/to/fsaverage/rh.white.gii \
  --target-sphere /path/to/fsaverage/rh.sphere.gii \
  --work-dir .work/performance/results \
  --repeats 3 --threads 8 --include-fmg
```
