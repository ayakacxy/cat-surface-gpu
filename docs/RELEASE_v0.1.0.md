# CAT-Surface GPU v0.1.0

[English](RELEASE_v0.1.0.md) · [简体中文](RELEASE_v0.1.0.zh-CN.md)

Released on 2026-08-21.

The initial release provides PyTorch/Triton GPU acceleration for CAT-Surface spherical inflation and registration alongside bundled Linux x86-64 CPU reference and helper binaries.

## Highlights

- `cat-surf2sphere-gpu`, `cat-surfwarp-gpu`, and `cat-surface-rotation-gpu` CLI commands.
- Ordered Triton area smoothing for spherical inflation (with initial stages handled by the bundled CPU reference).
- Surface registration with FP64 DARTEL, initial rotation, resampling, pole averaging, and GIFTI output.
- Linux x86-64 reference and helper binaries built from CAT-Surface `628b6851d8638f3ab773cd25c0ec406d0ec61ede`, with source archives and build scripts.
- Platform wheel, Linux bundle, source archives, CycloneDX inventory, and SHA-256 checksums.

## Release verification

Paired single-run left-hemisphere checks on an RTX 2080 Ti (PyTorch 2.6.0+cu126):

| Component | CPU reference | GPU | Speedup | Max reported error |
| --- | ---: | ---: | ---: | ---: |
| Surf2Sphere | 54.985 s | 10.689 s | 5.144× | 1.144e-5 |
| SurfWarp | 126.658 s | 35.061 s | 3.613× | 5.481e-5 |

Triangle arrays matched exactly and sphere generation ran all 4,999 smoothing sweeps. A separate bilateral workflow (inflation, topology upsampling, and registration) completed in 55.2573 s. See [v0.1.0 Benchmarks](BENCHMARKS.md) for mesh sizes, timing definitions, and thread-scaling measurements.

All applicable CPU (33 passed) and CUDA host (34 passed) tests passed, along with CI, CodeQL, wheel installation, CLI entry-point, and checksum checks.

[Download v0.1.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0) · [Installation](https://github.com/ayakacxy/cat-surface-gpu/blob/v0.1.0/README.md)
