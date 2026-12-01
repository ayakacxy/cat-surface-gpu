# Third-Party Notices

[English](THIRD_PARTY_NOTICES.md) · [简体中文](THIRD_PARTY_NOTICES.zh-CN.md)

CAT-Surface GPU is licensed under [GPL-3.0-or-later](LICENSE). Upstream projects and external libraries retain their respective copyrights and licenses.

## CAT-Surface and DARTEL

The spherical inflation and registration algorithms derive from [CAT-Surface](https://github.com/ChristianGaser/CAT-Surface) by Christian Gaser (Jena University Hospital), pinned to revision [`b0c2aa2395ea4957a331b9444fb54c7716b6572d`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) in [UPSTREAM.lock](UPSTREAM.lock).

Key reference files include `Progs/CAT_Surf2Sphere.c`, `Progs/CAT_SurfWarp.c`, and `Lib/CAT_SurfWarpDartel.c`. DARTEL originates from John Ashburner's work in SPM and is distributed with CAT-Surface under its applicable GPL terms.

CAT-Surface is licensed under GPL-2.0-or-later (with a separate commercial license option from the copyright holder covering CAT-Surface's own code). The original notice is preserved in [upstream/CAT-Surface-LICENSE.txt](upstream/CAT-Surface-LICENSE.txt).

The wheel ships Python code and inline GPU kernels only; the pinned upstream CAT-Surface source archive is provided alongside release assets, and provenance records are kept in [upstream/](upstream/) (including [SOURCE_MANIFEST.json](upstream/SOURCE_MANIFEST.json)).

## External dependencies

Installed separately under their own licenses:

| Library | Role |
| --- | --- |
| [NumPy](https://github.com/numpy/numpy) | Array computation |
| [SciPy](https://github.com/scipy/scipy) | Scientific routines and spatial queries |
| [Numba](https://github.com/numba/numba) | CPU JIT kernels |
| [nibabel](https://github.com/nipy/nibabel) | GIFTI file I/O |
| [CuPy](https://github.com/cupy/cupy) | NVIDIA CUDA backend |
| [MLX](https://github.com/ml-explore/mlx) | Apple Silicon Metal backend |

[SimNIBS](https://github.com/simnibs/simnibs) also uses CAT-Surface in its cortical registration pipeline and is not redistributed by this package.

## Earlier releases

[v0.1.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0) used PyTorch and Triton and bundled four Linux executables built from CAT-Surface [`628b6851d8638f3ab773cd25c0ec406d0ec61ede`](https://github.com/ChristianGaser/CAT-Surface/tree/628b6851d8638f3ab773cd25c0ec406d0ec61ede) with `-O2 -fPIC`. Those sources and binaries remain archived on the v0.1.0 release page and are not part of current releases.
