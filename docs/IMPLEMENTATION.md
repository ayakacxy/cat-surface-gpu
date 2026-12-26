# Implementation and Python API

[English](IMPLEMENTATION.md) · [简体中文](IMPLEMENTATION.zh-CN.md)

`cat_surface_gpu` provides array-based Python APIs for cortical spherical inflation and spherical registration across CPU, NVIDIA CUDA, and Apple Metal, together with GIFTI file I/O. For installation and CLI examples, see the [project README](../README.md).

## Surface representation and GIFTI I/O

Each surface is represented by an `(N, 3)` floating-point vertex array and an `(M, 3)` zero-based integer triangle array. Input meshes should be closed, topologically spherical surfaces with finite coordinates and non-degenerate triangles.

Registration takes an anatomical surface and its corresponding sphere for both source and template. Within each pair, vertex order and triangle indices must match; source and template meshes can have different resolutions. The registered sphere preserves the source vertex order and triangle connectivity.

- `load_gifti_surface(path)` reads the point-set and triangle arrays from a GIFTI file into a `GiftiSurface`.
- `save_gifti_surface(surface, path)` writes `float32` vertices and `int32` triangles. When `surface.reference` is provided, image metadata, labels, array metadata, and coordinate-system transforms are preserved.

Coordinates are processed directly in their input space without applying external MRI affines or coordinate transforms.

## Spherical inflation

```python
from cat_surface_gpu import (
    GiftiSurface,
    Surf2SphereParameters,
    load_gifti_surface,
    save_gifti_surface,
    surf_to_sphere,
)

surface = load_gifti_surface("white.gii")
vertices, timings = surf_to_sphere(
    surface.vertices,
    surface.faces,
    parameters=Surf2SphereParameters(stop_at=10),
    device="cuda",
)
save_gifti_surface(
    GiftiSurface(vertices, surface.faces, surface.reference),
    "sphere.gii",
)
```

Function signature:

```text
surf_to_sphere(
    vertices, faces, parameters=None, topology=None,
    *, device="cuda", progress=None,
)
```

`surf_to_sphere` returns `(vertices, timings)`. Setting `stop_at=10` runs the full inflation schedule; smaller values stop at earlier stages, with values below `5` returning an intermediate inflated surface. When processing multiple meshes with identical connectivity, a precomputed `SurfaceTopology` can be passed via `topology` to avoid rebuilding mesh adjacency.

`device` accepts `"cpu"`, `"cuda"`, `"metal"`, or `"auto"`. With `"auto"`, the package selects Metal on Apple Silicon macOS, CUDA when an NVIDIA GPU is available, and CPU otherwise. Explicitly requesting an unavailable backend raises an error.

`surf_to_sphere_cupy(...)` is also exposed as a CUDA-specific entry point. To target a specific NVIDIA GPU from Python, run either CUDA entry point inside a `cupy.cuda.Device(index)` context.

## Surface registration

```python
from cat_surface_gpu import (
    GiftiSurface,
    SurfWarpParameters,
    load_gifti_surface,
    save_gifti_surface,
    surfwarp_cupy,
)

source = load_gifti_surface("white.gii")
source_sphere = load_gifti_surface("sphere.gii")
target = load_gifti_surface("template.white.gii")
target_sphere = load_gifti_surface("template.sphere.gii")

result = surfwarp_cupy(
    source.vertices,
    source_sphere.vertices,
    source.faces,
    target.vertices,
    target_sphere.vertices,
    target.faces,
    parameters=SurfWarpParameters(),
    backend="cupy",
)
save_gifti_surface(
    GiftiSurface(result.vertices, source.faces, source_sphere.reference),
    "sphere.reg.gii",
)
```

The registration entry point `surfwarp_cupy` retains its original name for backward compatibility and supports all three backends via `backend="cupy"` (CUDA), `"cpu"`, or `"metal"`. Device auto-detection (`--device auto`) is handled at the CLI layer before dispatching to this function.

`SurfWarpResult` exposes:

| Field | Description |
| --- | --- |
| `vertices` | Final registered source sphere (including pole averaging when enabled) |
| `velocity` | Velocity field from the last main registration pass |
| `deformation` | Deformation field from the last main registration pass |
| `timings` | Per-stage timings and rotation settings |
| `objectives` | Objective values recorded during optimization |

Use `result.vertices` as the registered output sphere; `velocity` and `deformation` capture only the final main pass when multi-run registration or pole averaging is active.

Both `surf_to_sphere` and `surfwarp_cupy` accept an optional `progress` callback receiving stage status strings. Because file I/O is separate from the array APIs, GIFTI read/write time is excluded from the returned `timings` dictionaries.

### Registration parameters

Core options are defined in [`SurfWarpParameters`](../src/cat_surface_gpu/parameters.py):

| Parameter | Default | Description |
| --- | --- | --- |
| `steps` | `2` | Number of type-5 sulcal depth feature scales (`1` or `2`) |
| `runs` | `2` | Number of successive registration passes |
| `rotate` | `True` | Enable initial rigid rotation search |
| `average` | `True` | Run a pole-rotated pass and average the resulting spheres |
| `map_size` | `(512, 256)` | Spherical grid dimensions `(width, height)` |
| `loop` | `6` | Number of DARTEL schedule levels |
| `iterations` | `3` | DARTEL updates per schedule level |
| `curvature_fwhm` | `5.0` | Initial feature smoothing FWHM |
| `mu` / `mu_rate` / `mu_change` | `0.125` / `1.25` / `4` | Membrane regularization schedule |
| `lm_regularization` | `0.001` | Levenberg–Marquardt damping parameter |

Solver and rotation batching options are passed as keyword arguments to `surfwarp_cupy`:

| Argument | Default | Description |
| --- | --- | --- |
| `solver_backend` | `"pcg"` | Linear solver: `"pcg"` or `"fmg"` (Metal supports `"pcg"`) |
| `solver_iterations` | `40` | Maximum PCG iterations per solve (ignored by FMG) |
| `pcg_check_interval` | `0` | Residual check interval; `0` runs a fixed iteration count |
| `rotation_point_chunk` | `16384` | Vertices processed per batch during rotation search |
| `rotation_refine` | `True` | Refine the initial rigid rotation estimate |
| `rotation_max_iter` | `500` | Maximum iterations for rotation refinement |

Metal requires `solver_backend="pcg"` and `pcg_check_interval=0`. Lowering `rotation_point_chunk` reduces temporary memory usage during rotation search without altering the mesh.

The current implementation supports the type-5 depth-feature model with membrane regularization, fixing `code=1`, `regularization_type=1`, `multires_levels=0`, `resampled_triangles=81920`, `lambda_value=0`, `surface_fwhm=0`, and `cycles=3`. Passing unsupported values raises `ValueError`.

## Algorithm and backend architecture

- **Spherical inflation**: smooths the anatomical mesh, projects vertices onto a sphere, and runs area-preserving smoothing sweeps.
- **Spherical registration**: estimates an initial rigid rotation, resamples sulcal depth features onto a spherical grid, optimizes a DARTEL velocity field, and maps the deformation back to the source vertices (with multi-pass refinement and pole averaging enabled by default).

CPU routines use NumPy and Numba. CUDA and Metal kernel sources are packaged as standalone `.cuh` and `.metal` files under `backends/cuda/kernels/` and `backends/metal/kernels/`, loaded on demand via `cat_surface_gpu._kernels` and JIT-compiled by CuPy and MLX respectively; CUDA DARTEL kernels and the fused PCG solver live in `backends/cuda/dartel.py`. On the default CUDA and Metal registration paths, feature solves and DARTEL updates run in FP32, while geometry assembly and final velocity exponentiation run in FP64.

The algorithmic reference is [CAT-Surface revision `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d). Upstream CAT-Surface uses full multigrid (FMG), whereas `cat_surface_gpu` defaults to preconditioned conjugate gradients (PCG) for GPU efficiency while also supporting FMG on CPU and CUDA. See [Reproducibility](REPRODUCIBILITY.md) for comparison practices and [Benchmarks](BENCHMARKS_v0.4.0.md) for measured performance.

[Documentation](README.md) · [Project README](../README.md)
