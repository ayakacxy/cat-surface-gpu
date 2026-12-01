# Reproducibility and Provenance

[English](REPRODUCIBILITY.md) · [简体中文](REPRODUCIBILITY.zh-CN.md)

Reliable comparisons across backends or releases require matching input surfaces, templates, registration parameters, and solver configurations. The published v0.3.0 results are summarized in [Benchmarks](BENCHMARKS_v0.3.0.md), with full per-run timings, input hashes, and geometry metrics in [benchmark-v0.3.0.json](benchmark-v0.3.0.json).

## Recording a run

Save the exact command and its JSON output alongside the following metadata:

- Package version or Git commit hash
- OS, Python version, and backend dependency versions
- CPU/GPU model, CPU thread count, and selected compute device
- SHA-256 hashes and vertex/triangle counts of all input meshes
- Registration parameters, linear solver, and iteration limits

Both CLI tools print progress to `stderr` and a machine-readable JSON summary to `stdout`:

```bash
cat-surf2sphere-gpu --input-surface white.gii --output-surface sphere.gii --device cuda --threads 8 > sphere.json 2> sphere.log
cat-surfwarp-gpu --source-surface white.gii --source-sphere sphere.gii --target-surface template.white.gii --target-sphere template.sphere.gii --output sphere.reg.gii --device cuda --threads 8 > registration.json 2> registration.log
```

Read the active compute device from the JSON `device` field (the `backend` field records the static package label). When comparing versions, use separate checkouts or environments so package imports and compilation caches remain isolated.

## Comparing surface outputs

Verify mesh integrity first: matching vertex counts, identical triangle arrays, finite coordinates, and no zero-area triangles. Then compare vertex-wise geometry using mean, 95th-percentile, and maximum Euclidean distance, as well as angular difference in degrees for spherical meshes.

Always report the metric and unit explicitly—per-coordinate absolute difference and per-vertex Euclidean distance are distinct quantities. Vertex-wise metrics evaluate numerical consistency; evaluating anatomical registration accuracy requires landmark or parcellation correspondence benchmarks.

The algorithmic reference is the CAT-Surface commit pinned in [UPSTREAM.lock](../UPSTREAM.lock). Upstream CAT-Surface uses full multigrid (FMG), while `cat_surface_gpu` defaults to preconditioned conjugate gradients (PCG) and also provides FMG on CPU and CUDA. Record the solver alongside backend and precision whenever comparing outputs.

## Measuring runtime

Keep the following timing scopes distinct when reporting performance:

- **End-to-end CLI wall time**: measured from process launch to exit, covering Python startup, imports, GIFTI reading, backend initialization, computation, and file output.
- **CLI `wall_seconds`**: starts after command-line argument parsing.
- **Python API stage timings**: measure compute stages only, excluding GIFTI I/O.

Report cold-start (first run) and warm-cache timings separately, since the first run includes Numba/CuPy/MLX kernel compilation and topology/template cache generation. For repeated timings, note whether each repetition uses a fresh process or reuses a single Python interpreter, and report the median and range over at least three runs.

For bilateral workflows, state whether timings cover one or both hemispheres, serial or concurrent execution, and whether file writes are complete. Synchronize the GPU before stopping any manual timer.

`tools/benchmark_versions.py` automates end-to-end comparisons between two source trees, recording cold and warm timings, source/input hashes, and output geometry differences:

```bash
python tools/benchmark_versions.py --help
```

## Caches and test meshes

- `CAT_SURFACE_CACHE_ROOT` sets the topology and template cache directory (default: `.work/cat-surface/cache`).
- `NUMBA_CACHE_DIR` and `CUPY_CACHE_DIR` control Numba and CuPy compilation caches.

Using fresh cache directories isolates cold-start overhead cleanly. See [Building from source](BUILDING.md#prepare-the-environment) for project-local environment setups on Linux, macOS, and Windows.

Synthetic meshes are convenient for smoke tests and I/O checks. For full inflation and registration benchmarks, use realistic cortical meshes, as overly coarse synthetic meshes behave differently during inflation and do not reflect cortical runtimes.

[Documentation](README.md) · [Project README](../README.md)
