# 第三方声明

[English](THIRD_PARTY_NOTICES.md) · [简体中文](THIRD_PARTY_NOTICES.zh-CN.md)

CAT-Surface GPU 采用 [GPL-3.0-or-later](LICENSE) 许可协议，上游组件与外部依赖库保留各自原有的版权和许可证。

## CAT-Surface 与 DARTEL

球面膨胀与配准算法基于耶拿大学医院 Christian Gaser 开发的 [CAT-Surface](https://github.com/ChristianGaser/CAT-Surface)，参考提交固定为 [`b0c2aa2395ea4957a331b9444fb54c7716b6572d`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d)（见 [UPSTREAM.lock](UPSTREAM.lock)）。

主要参考源码包括 `Progs/CAT_Surf2Sphere.c`、`Progs/CAT_SurfWarp.c` 与 `Lib/CAT_SurfWarpDartel.c`。其中的 DARTEL 算法源于 John Ashburner 在 SPM 中的工作，随 CAT-Surface 按适用 GPL 条款分发。

CAT-Surface 原始代码采用 GPL-2.0-or-later 许可（亦提供面向版权持有人自有代码的独立商业许可）。原始许可声明完整保留在 [upstream/CAT-Surface-LICENSE.txt](upstream/CAT-Surface-LICENSE.txt) 中。

本项目的 wheel 仅包含 Python 代码与内嵌 GPU 内核；固定版本的上游 CAT-Surface 源码包作为发行附件单独提供，来源与哈希记录保存在 [upstream/](upstream/)（含 [SOURCE_MANIFEST.json](upstream/SOURCE_MANIFEST.json)）。

## 外部依赖

以下库需单独安装，并遵循各自原有许可协议：

| 库 | 用途 |
| --- | --- |
| [NumPy](https://github.com/numpy/numpy) | 数组计算 |
| [SciPy](https://github.com/scipy/scipy) | 科学计算与空间查询 |
| [Numba](https://github.com/numba/numba) | CPU JIT 编译内核 |
| [nibabel](https://github.com/nipy/nibabel) | GIFTI 文件读写 |
| [CuPy](https://github.com/cupy/cupy) | NVIDIA CUDA 后端 |
| [MLX](https://github.com/ml-explore/mlx) | Apple Silicon Metal 后端 |

[SimNIBS](https://github.com/simnibs/simnibs) 同样在其皮层配准流程中使用了 CAT-Surface 工具，本项目不重新分发 SimNIBS。

## 历史版本说明

[v0.1.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0) 采用 PyTorch 与 Triton 实现，并随包附带 4 个由 CAT-Surface 提交 [`628b6851d8638f3ab773cd25c0ec406d0ec61ede`](https://github.com/ChristianGaser/CAT-Surface/tree/628b6851d8638f3ab773cd25c0ec406d0ec61ede) 以 `-O2 -fPIC` 构建的 Linux 可执行程序。相关源码与二进制文件保留于 v0.1.0 发布页面，不再包含于当前版本。
