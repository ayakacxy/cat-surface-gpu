# Version Migration Guide

[English](MIGRATION.md) · [简体中文](MIGRATION.zh-CN.md)

For fresh installations, see the [README](../README.md#install). This guide summarizes the API, CLI, and dependency changes to account for when upgrading from earlier versions.

## Upgrading from v0.2 to v0.3

CLI command names, file arguments, and existing CUDA array APIs remain backward-compatible. `--device cuda` is still the default, so existing CUDA commands continue to work unchanged.

v0.3 adds full-workflow CPU and Apple Silicon Metal backends:

| Backend | Install command | CLI option |
| --- | --- | --- |
| CPU | `python -m pip install .` | `--device cpu` |
| NVIDIA CUDA | `python -m pip install ".[cuda]"` | `--device cuda` or `--device cuda:N` |
| Apple Metal | `python -m pip install ".[metal]"` | `--device metal` |

Pass `--device auto` to pick an available GPU automatically and fall back to CPU. Requesting a specific device explicitly fails fast if that backend is unavailable.

### Python API updates

- **Spherical inflation**: prefer `surf_to_sphere(..., device="cuda")`, which accepts `"cpu"`, `"cuda"`, `"metal"`, and `"auto"`. `surf_to_sphere_cupy(...)` remains available for existing CUDA code.
- **Spherical registration**: `surfwarp_cupy(..., backend="cupy")` now supports `"cpu"`, `"cupy"` (CUDA), and `"metal"`. Metal uses PCG with `pcg_check_interval=0` (the default). See [Implementation and Python API](IMPLEMENTATION.md) for full examples.

### Numerical precision and speed

On the default CUDA path, feature solves and DARTEL updates now run in FP32, while geometry assembly and final velocity exponentiation remain in FP64. Combined with shared-memory smoothing and cache reuse, this substantially lowers runtime with small floating-point differences from v0.2.0; see [v0.3.0 Benchmarks](BENCHMARKS_v0.3.0.md).

## Upgrading from v0.1

Starting in v0.2, `cat-surface-gpu` is a standalone Python package built on NumPy, SciPy, Numba, and nibabel, with optional CuPy (`cuda`) or MLX (`metal`) backends. PyTorch, Triton, and bundled CAT-Surface executables are no longer required.

### Command-line changes

The two primary entry points and file arguments are unchanged:

```text
cat-surf2sphere-gpu --input-surface ... --output-surface ...
cat-surfwarp-gpu --source-surface ... --source-sphere ... --target-surface ... --target-sphere ... --output ...
```

- Remove deprecated v0.1 flags: `--kernel`, `--dtype`, `--preprocess-kernel`, `--areal-schedule`, `--areal-arithmetic`, `--rotation-feature-backend`, `--stencil-threads`, `--dartel-dtype`, `--squaring-kernel`, and `--cuda-graph`.
- Use `--device` to choose a backend, `--threads` for CPU thread count, and `--solver-backend` / `--solver-iterations` for the registration solver.
- Initial rotation and pole averaging are enabled by default (disable with `--no-rotate` / `--no-average`; `--avg` aliases `--average`). Initial rotation is integrated into `cat-surfwarp-gpu`, replacing the separate rotation command.

### Python API and reference updates

The file-based v0.1 functions (`run_cat_surf2sphere_gpu`, `run_cat_surface_gpu_pipeline`) were replaced by the array API: load meshes with `load_gifti_surface`, call `surf_to_sphere` or `surfwarp_cupy`, and write outputs with `save_gifti_surface`.

The upstream reference moved from CAT-Surface `628b6851` to `b0c2aa23`, and the default registration solver changed from FMG to PCG. See [Changelog](CHANGELOG.md) for the complete version history.

[Documentation](README.md) · [Project README](../README.md)
