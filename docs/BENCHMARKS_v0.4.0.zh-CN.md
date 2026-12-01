# 性能报告：v0.4.0

[English](BENCHMARKS_v0.4.0.md) · [简体中文](BENCHMARKS_v0.4.0.zh-CN.md)

本报告在相同的 163,842 顶点 `fsaverage` 网格上，将 `cat-surface-gpu` v0.4.0 与官方 [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) C CPU 参考程序及 `cat-surface-gpu` v0.3.0 进行对比。

原始测试记录归档在：

- macOS Apple M5 v0.4.0 Metal：[benchmark-v0.4.0-macos-metal.json](benchmark-v0.4.0-macos-metal.json)（同机官方 C 与 v0.3.0 基线见 [benchmark-v0.3.0-macos-metal.json](benchmark-v0.3.0-macos-metal.json)）
- Linux RTX 2080 Ti v0.3.0 与 C CPU 基线：[benchmark-v0.3.0.json](benchmark-v0.3.0.json) 和 [benchmark-v0.2.0.json](benchmark-v0.2.0.json)

## 统一输入与测试规范

所有单半球基准测试均使用相同的公开 `fsaverage` GIFTI 表面（163,842 顶点，327,680 三角形）：

- **球面生成**：`lh.white.gii`，`stop_at=10`（执行全部 4,999 次面积平滑）。
- **球面配准**：`lh.white.gii` / `lh.sphere.gii` 配准至 `rh.white.gii` / `rh.sphere.gii`（`steps=2`、`runs=2`，开启初始旋转与极点平均，`512 × 256` 网格，40 次 PCG 迭代；官方 CAT-Surface C 使用 FMG）。

端到端耗时均启动独立新进程，记录三次热缓存运行的中位数与范围。

## macOS（Apple M5：Metal 与 v0.3.0、官方 CAT-Surface C 对比）

测试日期：2026-12-01（Apple M5，macOS `arm64`，Python 3.11.14，MLX 0.32.2，NumPy 2.3.0，SciPy 1.17.1，Numba 0.64.0，nibabel 5.3.3，8 CPU 线程）。官方 CAT-Surface `b0c2aa23` 使用 Apple Clang `-O2 -fPIC` 原生编译为 `arm64`。

| 命令 | 官方 CAT-Surface C CPU（`arm64`） | v0.3.0 Metal | v0.4.0 Metal | 相对 v0.3.0 | 相对 C CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 球面生成 | 36.785 s | 2.183 s | **1.446 s**（1.443–1.467 s） | **1.51×** | **25.44×** |
| 球面配准 | 40.942 s | 2.963 s | **2.421 s**（2.295–2.431 s） | **1.22×** | **16.91×** |

Apple M5 Metal 内部计算阶段对比：

- **球面生成计算**：`1.403 s → 0.815 s`（**1.72×**），其中 4,999 次 `areal_smoothing` 从 `1.086 s` 降至 **`0.585 s`**（**1.86×**）。
- **球面配准计算**：`2.162 s → 1.554 s`（**1.39×**），其中 `initial_rotation` 从 `0.772 s` 降至 **`0.369 s`**（**2.09×**）。

### 数值一致性（Apple M5 Metal）

所有输出完整保留三角形索引，坐标有限且无零面积三角形（GIFTI 坐标单位；球面膨胀半径约 72 mm，配准为单位球）：

| 对比项 | 最大顶点距离 | 平均顶点距离 | p99 顶点距离 | 最大角度差 |
| --- | ---: | ---: | ---: | ---: |
| 球面生成 — v0.4.0 vs. v0.3.0 | 0.000035 | 0.000008 | — | 0.000028° |
| 球面生成 — v0.4.0 vs. CAT-Surface C | 0.062320 | 0.036486 | 0.061291 | — |
| 球面配准 — v0.4.0 vs. v0.3.0 | 0.002432 | 0.000489 | — | 0.139329° |
| 球面配准 — v0.4.0 vs. CAT-Surface C | 0.166636 | 0.027541 | 0.122127 | — |

## Linux（Intel Xeon Gold 6230 + NVIDIA RTX 2080 Ti）

在 RTX 2080 Ti 服务器（Linux x86-64，CuPy 14.2.0，8 CPU 线程）上，60 项 CPU + CUDA 测试全部通过。由于本次验证期间服务器后台 CPU 负载较高，此处报告纯 GPU 计算阶段对比，端到端空载基线沿用 v0.3.0 记录：

| 阶段 / 指标 | v0.3.0 CUDA | v0.4.0 CUDA | 相对 v0.3.0 最大顶点距离 |
| --- | ---: | ---: | ---: |
| 球面生成计算（`areal_smoothing`） | 0.784 s（0.297 s） | **0.684 s**（**0.260 s**） | 0.000033 |
| 初始旋转（`initial_rotation`） | 1.633 s | **1.001 s** | 0.002358（完整配准） |

Linux 空载环境下相对官方 CAT-Surface C CPU（球面生成 `216.722 s` / 配准 `182.182 s`，v0.3.0 实测 `2.612 s` / `4.983 s`，提速 **83.0× / 36.6×**）的完整记录见 [v0.3.0 性能报告](BENCHMARKS_v0.3.0.zh-CN.md)。

[文档目录](README.zh-CN.md) · [项目首页](../README.zh-CN.md)
