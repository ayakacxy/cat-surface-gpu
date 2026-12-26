# Building from Source

[English](BUILDING.md) · [简体中文](BUILDING.zh-CN.md)

CAT-Surface GPU is packaged with `setuptools` for Python 3.11+. The wheel ships pure Python modules together with standalone CUDA (`.cuh`) and Metal (`.metal`) kernel source files, which CuPy and MLX compile at runtime—building a wheel requires neither a GPU nor a C/C++ toolchain.

Prebuilt wheels and source archives are published on the [Releases page](https://github.com/ayakacxy/cat-surface-gpu/releases/latest).

## Installing a release wheel

Download the wheel from Releases and install it into your Python environment:

```bash
python -m pip install ./cat_surface_gpu-0.5.0-py3-none-any.whl
```

The base wheel includes CPU support. For GPU acceleration, also install `cupy-cuda12x>=13` (NVIDIA CUDA 12) or `mlx>=0.31` (Apple Silicon Metal); see [Installation](../README.md#install) for details.

## Prepare the environment

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/ayakacxy/cat-surface-gpu.git
cd cat-surface-gpu
python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
mkdir -p .work/build/{tmp,cache,dist}
export TMPDIR="$PWD/.work/build/tmp" TMP="$PWD/.work/build/tmp" TEMP="$PWD/.work/build/tmp"
export XDG_CACHE_HOME="$PWD/.work/build/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export CUPY_CACHE_DIR="$XDG_CACHE_HOME/cupy"
export CAT_SURFACE_CACHE_ROOT="$XDG_CACHE_HOME/cat-surface"
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$buildDir = Join-Path (Get-Location) ".work/build"
New-Item -ItemType Directory -Force "$buildDir/tmp", "$buildDir/cache", "$buildDir/dist" | Out-Null
$env:TMPDIR = $env:TMP = $env:TEMP = "$buildDir/tmp"
$env:XDG_CACHE_HOME = "$buildDir/cache"
$env:PIP_CACHE_DIR = "$buildDir/cache/pip"
$env:NUMBA_CACHE_DIR = "$buildDir/cache/numba"
$env:CUPY_CACHE_DIR = "$buildDir/cache/cupy"
$env:CAT_SURFACE_CACHE_ROOT = "$buildDir/cache/cat-surface"
```

This keeps temporary files, caches, and build artifacts under `.work/build`. Next, install in editable mode with development dependencies:

```bash
python -m pip install -e ".[test]"
```

Add `.[cuda]` for NVIDIA CUDA (Linux/Windows) or `.[metal]` for Apple Silicon macOS.

## Build and verify the package

These commands work identically across Linux, macOS, and Windows:

```bash
python -m build --outdir .work/build/dist
python scripts/verify_release.py --wheel .work/build/dist/cat_surface_gpu-0.5.0-py3-none-any.whl
```

`python -m build` produces a platform-independent `py3-none-any` wheel and a source archive (including tests, tools, docs, and license notices). Platform-specific native libraries are provided by NumPy, Numba, CuPy, and MLX.

To verify the installed CLI entry points:

```bash
python -m pip install --force-reinstall --no-deps .work/build/dist/cat_surface_gpu-0.5.0-py3-none-any.whl
cat-surf2sphere-gpu --help
cat-surfwarp-gpu --help
```

## Running checks and tests

```bash
python scripts/verify_release.py
python -m ruff check src tests tools scripts setup.py
python -m ruff format --check src tests tools scripts setup.py
python -m pytest -q --basetemp .work/build/pytest -o cache_dir=.work/build/cache/pytest
```

GPU tests run automatically when the matching hardware and backend are installed, and are skipped otherwise. GitHub Actions CI runs CPU tests, package checks, and CLI checks across Linux, Windows, and macOS.

## Assembling release assets

Place the pinned CAT-Surface source archive listed in [UPSTREAM.lock](../UPSTREAM.lock) under `.work/build/source/`, then run:

```bash
python scripts/build_release_artifacts.py \
  --upstream-archive .work/build/source/CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d.tar.gz \
  --dist .work/build/dist
```

The script verifies the upstream archive hash and assembles:

| Asset | Contents |
| --- | --- |
| `cat_surface_gpu-0.5.0-py3-none-any.whl` | Installable Python wheel |
| `cat_surface_gpu-0.5.0.tar.gz` | Project source distribution |
| `CAT-Surface-<commit>.tar.gz` | Pinned upstream CAT-Surface source archive |
| `cat-surface-gpu-0.5.0.cdx.json` | CycloneDX SBOM / dependency inventory |
| `SHA256SUMS` | SHA-256 checksums for all four assets above |

The upstream source archive is distributed alongside releases for source access and GPL attribution; see [Third-party notices](../THIRD_PARTY_NOTICES.md).

[Documentation](README.md) · [Project README](../README.md)
