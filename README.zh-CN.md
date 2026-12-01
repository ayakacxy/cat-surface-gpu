<div align="center">

# CAT-Surface GPU

`CAT_Surf2Sphere` 与 `CAT_SurfWarp` 的 Python 实现，支持 CPU、CUDA 和 Metal 后端。

[![许可证：GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![正式版本](https://img.shields.io/github/v/release/ayakacxy/cat-surface-gpu?display_name=tag&sort=semver)](https://github.com/ayakacxy/cat-surface-gpu/releases/latest)
[![CI](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/codeql.yml/badge.svg)](https://github.com/ayakacxy/cat-surface-gpu/actions/workflows/codeql.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CUDA / Metal](https://img.shields.io/badge/GPU-CUDA%20%7C%20Metal-76B900.svg)](docs/IMPLEMENTATION.zh-CN.md)
[![Linux / Windows / macOS](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey.svg)](docs/IMPLEMENTATION.zh-CN.md)

[English](README.md) · [文档目录](docs/README.zh-CN.md) · [性能报告](docs/BENCHMARKS_v0.3.0.zh-CN.md) · [源码构建](docs/BUILDING.zh-CN.md) · [上游致谢](THIRD_PARTY_NOTICES.zh-CN.md)

⚡ **GPU 加速** · 🧠 **皮层曲面配准** · 🖥️ **跨平台** · 📦 **纯 Python 分发**

</div>

CAT-Surface GPU 是一个面向 GIFTI 皮层表面网格的独立 Python 软件包，提供球面膨胀与球面配准的命令行工具和 Python 接口：

- **`cat-surf2sphere-gpu`**：对闭合皮层表面进行膨胀并投影至球面。
- **`cat-surfwarp-gpu`**：结合沟回深度特征、初始刚性旋转与 DARTEL 形变场，将个体球面配准到模板球面。

## ⚡ 性能对比

在 163,842 顶点的 `fsaverage` 单半球网格上（8 个 CPU 线程，40 次 PCG 迭代），与官方 [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) C CPU 参考程序的端到端命令行耗时对比：

| 平台与硬件 | 后端 | 球面生成 | 球面配准 | 相对 CAT C CPU 加速比 |
| --- | --- | ---: | ---: | ---: |
| Linux（Xeon Gold 6230 + RTX 2080 Ti） | CAT-Surface C CPU | 216.722 s | 182.182 s | 1.0× |
| Linux（Xeon Gold 6230 + RTX 2080 Ti） | **CUDA（CuPy）** | **2.612 s** | **4.983 s** | **83.0× / 36.6×** |
| macOS（Apple M5） | CAT-Surface C CPU | 36.785 s | 40.942 s | 1.0× |
| macOS（Apple M5） | **CPU（Numba）** | **10.511 s** | **11.076 s** | **3.5× / 3.7×** |
| macOS（Apple M5） | **Metal（MLX）** | **2.183 s** | **2.963 s** | **16.9× / 13.8×** |

以上均为缓存就绪后三次独立进程运行的中位数，涵盖 Python 启动、GIFTI 读取、计算及压缩写出。上游 CAT-Surface 配准使用 FMG 求解器，本项目默认采用 40 次迭代的 PCG（CPU 与 CUDA 后端同样支持 FMG）。完整的测试环境、冷启动耗时与数值一致性对比见 [v0.3.0 性能报告](docs/BENCHMARKS_v0.3.0.zh-CN.md)。

## 🧩 环境要求

- Python 3.11 及以上版本（建议使用独立虚拟环境）
- **CPU**：Linux、Windows 或 macOS
- **CUDA**：配备 NVIDIA GPU 的 Linux 或 Windows
- **Metal**：Apple Silicon macOS（需原生 `arm64` Python 环境）

<a id="install"></a>

## 🐍 安装

克隆仓库后，按硬件平台安装对应后端：

```bash
git clone https://github.com/ayakacxy/cat-surface-gpu.git
cd cat-surface-gpu
```

| 平台 | 后端 | 安装命令 |
| --- | --- | --- |
| Linux / Windows（NVIDIA GPU） | CUDA / CuPy | `python -m pip install ".[cuda]"` |
| Apple Silicon macOS | Metal / MLX | `python -m pip install ".[metal]"` |
| Linux / Windows / macOS | CPU / NumPy / Numba | `python -m pip install .` |

`cuda` 可选依赖默认安装适配 CUDA 12.x 的 CuPy；如使用其他 CUDA 版本，可先安装基础包，再单独安装匹配的 CuPy。

预构建 wheel 与源码包可从 [Releases 页面](https://github.com/ayakacxy/cat-surface-gpu/releases/latest)获取。wheel 安装、开发环境配置和源码打包步骤见[构建与安装说明](docs/BUILDING.zh-CN.md)。

<a id="run"></a>

## 🌐 快速开始：`CAT_Surf2Sphere`

以下示例默认使用 CUDA，切换到其他后端只需将 `--device cuda` 改为 `--device metal` 或 `--device cpu`。

```bash
cat-surf2sphere-gpu \
  --input-surface white.gii \
  --output-surface sphere.gii \
  --device cuda
```

输入网格应为可进行球面映射的闭合三角网格，输出球面保持原有的三角形连接关系。

## 🧭 快速开始：`CAT_SurfWarp`

```bash
cat-surfwarp-gpu \
  --source-surface white.gii \
  --source-sphere sphere.gii \
  --target-surface template.white.gii \
  --target-sphere template.sphere.gii \
  --output sphere.reg.gii \
  --device cuda
```

源数据与模板数据各自内部，解剖表面与其对应球面需具有一致的顶点顺序和三角形索引；源与模板之间允许使用不同的网格分辨率。输出文件 `sphere.reg.gii` 保持源表面的原始拓扑。

### 设备与运行选项

| 选项 | 说明 |
| --- | --- |
| `--device cuda` | 使用默认 NVIDIA GPU（命令行默认项） |
| `--device cuda:1` | 指定编号为 1 的 NVIDIA GPU |
| `--device metal` | 使用 Apple Silicon Metal（MLX） |
| `--device cpu` | 使用 CPU（NumPy / Numba） |
| `--device auto` | 自动优先选择可用 GPU，无可用 GPU 时回退至 CPU |

两条命令均支持 `--threads`（1–8，默认 `8`）和 `--quiet`。运行进度输出至 `stderr`，最终 JSON 摘要输出至 `stdout`。完整参数可通过 `--help` 查看。

首次运行时会自动编译并缓存后端内核。拓扑与模板缓存默认存放在当前工作目录的 `.work/cat-surface/cache`，可通过环境变量 `CAT_SURFACE_CACHE_ROOT` 修改。

## 🎯 Python 接口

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

配准接口、参数说明、返回结构与数值精度详情见[实现说明与 Python 接口](docs/IMPLEMENTATION.zh-CN.md)。

## 🗂️ 仓库结构

```text
src/cat_surface_gpu/          Python API、命令行入口及 CPU/CUDA/Metal 后端
tools/                        性能测试与合成 GIFTI 网格生成脚本
scripts/                      打包与发行校验脚本
tests/                        CPU、CUDA 与 Metal 测试集
upstream/                     上游来源记录与许可证
docs/                         使用指南、性能报告与版本说明
```

## 🛠️ 文档与支持

- [文档目录](docs/README.zh-CN.md)
- [实现说明与 Python 接口](docs/IMPLEMENTATION.zh-CN.md)
- [性能报告](docs/BENCHMARKS_v0.3.0.zh-CN.md)与[复现指南](docs/REPRODUCIBILITY.zh-CN.md)
- [迁移指南](docs/MIGRATION.zh-CN.md)与[更新日志](docs/CHANGELOG.zh-CN.md)
- [参与贡献](docs/CONTRIBUTING.zh-CN.md)、[使用支持](docs/SUPPORT.zh-CN.md)与[安全政策](docs/SECURITY.zh-CN.md)

## 🙏 致谢与许可证

如需引用本软件，请参阅 [CITATION.cff](CITATION.cff)。核心算法基于 Christian Gaser 开发的 [CAT-Surface](https://github.com/ChristianGaser/CAT-Surface)，其中的 DARTEL 配准源自 John Ashburner 在 SPM 中的工作。完整署名与上游参考信息见[第三方声明](THIRD_PARTY_NOTICES.zh-CN.md)。

CAT-Surface GPU 采用 [GPL-3.0-or-later](LICENSE) 许可协议。
