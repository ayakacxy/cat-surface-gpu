<div align="center">

# CAT-Surface GPU

Python implementations of `CAT_Surf2Sphere` and `CAT_SurfWarp` for CPU, CUDA, and Metal.

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/ayakacxy/cat-surface-gpu?display_name=tag&sort=semver)](https://github.com/ayakacxy/cat-surface-gpu/releases/latest)
[![CI](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/codeql.yml/badge.svg)](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/codeql.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CUDA / Metal](https://img.shields.io/badge/GPU-CUDA%20%7C%20Metal-76B900.svg)](docs/IMPLEMENTATION.md)
[![Linux / Windows / macOS](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey.svg)](docs/IMPLEMENTATION.md)

[简体中文](README.zh-CN.md) · [Documentation](docs/README.md) · [Benchmarks](docs/BENCHMARKS_v0.4.0.md) · [Build from source](docs/BUILDING.md) · [Upstream credits](THIRD_PARTY_NOTICES.md)

⚡ **GPU-accelerated** · 🧠 **Surface registration** · 🖥️ **Cross-platform** · 📦 **Python package**

</div>

CAT-Surface GPU is a standalone Python package for spherical inflation and spherical registration of cortical surface meshes in GIFTI format. It provides two command-line tools and matching Python APIs:

- **`cat-surf2sphere-gpu`** inflates a closed cortical surface and projects it onto a sphere.
- **`cat-surfwarp-gpu`** registers a subject sphere to a template sphere using sulcal depth features, initial rigid rotation, and DARTEL.

## ⚡ Performance

End-to-end single-hemisphere CLI runtimes on 163,842-vertex `fsaverage` meshes (8 CPU threads, 40 PCG iterations), compared against the upstream [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) C CPU reference:

| Platform & hardware | Backend | Sphere generation | Registration | Speedup vs. CAT C CPU |
| --- | --- | ---: | ---: | ---: |
| Linux (Xeon Gold 6230 + RTX 2080 Ti) | CAT-Surface C CPU | 216.722 s | 182.182 s | 1.0× |
| Linux (Xeon Gold 6230 + RTX 2080 Ti) | **CUDA (CuPy)** | **2.612 s** | **4.983 s** | **83.0× / 36.6×** |
| macOS (Apple M5) | CAT-Surface C CPU | 36.785 s | 40.942 s | 1.0× |
| macOS (Apple M5) | **CPU (Numba)** | **10.511 s** | **11.076 s** | **3.5× / 3.7×** |
| macOS (Apple M5) | **Metal (MLX)** | **1.446 s** | **2.421 s** | **25.4× / 16.9×** |

Values are medians across three fresh-process runs with warm caches, covering Python startup, GIFTI reading, computation, and compressed GIFTI output. Upstream CAT-Surface uses FMG for registration, whereas `cat-surface-gpu` defaults to 40-iteration PCG (FMG is also available on CPU and CUDA). Full methodology, cold-start timings, and numerical comparisons are in the [v0.4.0 benchmark report](docs/BENCHMARKS_v0.4.0.md).

## 🧩 Requirements

- Python 3.11 or newer (a dedicated virtual environment is recommended)
- **CPU**: Linux, Windows, or macOS
- **CUDA**: Linux or Windows with an NVIDIA GPU
- **Metal**: Apple Silicon macOS with a native `arm64` Python environment

<a id="install"></a>

## 🐍 Installation

Clone the repository and install the backend for your hardware:

```bash
git clone https://github.com/ayakacxy/cat-surface-gpu.git
cd cat-surface-gpu
```

| Platform | Backend | Install command |
| --- | --- | --- |
| Linux or Windows (NVIDIA GPU) | CUDA / CuPy | `python -m pip install ".[cuda]"` |
| Apple Silicon macOS | Metal / MLX | `python -m pip install ".[metal]"` |
| Linux, Windows, or macOS | CPU / NumPy / Numba | `python -m pip install .` |

The `cuda` extra installs CuPy for CUDA 12.x. If you use a different CUDA runtime, install the base package alongside a matching CuPy package.

Prebuilt wheels and source archives are also available on the [Releases page](https://github.com/ayakacxy/cat-surface-gpu/releases/latest). See [Building from source](docs/BUILDING.md) for wheel installation, development setup, and source builds.

<a id="run"></a>

## 🌐 Quick start: `CAT_Surf2Sphere`

The examples below run on CUDA. Pass `--device metal` or `--device cpu` to use another backend.

```bash
cat-surf2sphere-gpu \
  --input-surface white.gii \
  --output-surface sphere.gii \
  --device cuda
```

The input should be a closed triangular mesh suitable for spherical mapping. The output sphere preserves the original triangle connectivity.

## 🧭 Quick start: `CAT_SurfWarp`

```bash
cat-surfwarp-gpu \
  --source-surface white.gii \
  --source-sphere sphere.gii \
  --target-surface template.white.gii \
  --target-sphere template.sphere.gii \
  --output sphere.reg.gii \
  --device cuda
```

Within each pair (subject or template), the anatomical surface and its sphere must share the same vertex order and triangle array, while the subject and template themselves may have different mesh resolutions. `sphere.reg.gii` is written on the subject's original mesh topology.

### Device and runtime options

| Option | Behavior |
| --- | --- |
| `--device cuda` | Default NVIDIA GPU (command default) |
| `--device cuda:1` | Specific NVIDIA GPU by index |
| `--device metal` | Apple Silicon Metal via MLX |
| `--device cpu` | CPU via NumPy and Numba |
| `--device auto` | Automatically select an available GPU, falling back to CPU |

Both commands also accept `--threads` (1–8, default `8`) and `--quiet`. Progress logs are written to `stderr`, and a JSON summary is written to `stdout`. Run either command with `--help` to view all options.

On the first run, backend kernels are compiled and cached. Topology and template caches are stored under `.work/cat-surface/cache` by default and can be redirected with `CAT_SURFACE_CACHE_ROOT`.

## 🎯 Python API

```python
from cat_surface_gpu import (
    GiftiSurface,
    load_gifti_surface,
    save_gifti_surface,
    surf_to_sphere,
)

surface = load_gifti_surface("white.gii")
vertices, timings = surf_to_sphere(surface.vertices, surface.faces, device="cuda")
save_gifti_surface(
    GiftiSurface(vertices, surface.faces, surface.reference),
    "sphere.gii",
)
```

See [Implementation and Python API](docs/IMPLEMENTATION.md) for registration calls, parameter configuration, return fields, and precision details.

## 🗂️ Repository layout

```text
src/cat_surface_gpu/          Python API, CLI, and CPU/CUDA/Metal backends
tools/                        Benchmark and synthetic GIFTI fixture utilities
scripts/                      Release packaging and verification scripts
tests/                        CPU, CUDA, and Metal test suites
upstream/                     Upstream provenance records and license
docs/                         Guides, benchmarks, and release notes
```

## 🛠️ Documentation and support

- [Documentation index](docs/README.md)
- [Implementation and Python API](docs/IMPLEMENTATION.md)
- [Benchmarks](docs/BENCHMARKS_v0.4.0.md) and [Reproducibility](docs/REPRODUCIBILITY.md)
- [Migration guide](docs/MIGRATION.md) and [Changelog](docs/CHANGELOG.md)
- [Contributing](docs/CONTRIBUTING.md), [Support](docs/SUPPORT.md), and [Security](docs/SECURITY.md)

## 🙏 Credits and license

To cite this software, see [CITATION.cff](CITATION.cff). The algorithms follow Christian Gaser's [CAT-Surface](https://github.com/ChristianGaser/CAT-Surface), including DARTEL registration originally developed by John Ashburner. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution and upstream source references.

CAT-Surface GPU is licensed under [GPL-3.0-or-later](LICENSE).
