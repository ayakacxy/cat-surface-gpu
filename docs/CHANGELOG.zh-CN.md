# 更新日志

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

## [0.5.0] - 2026-12-26

### 改进

- 将全部内嵌于 Python 模块中的 CUDA（11 个 `.cuh` 文件）与 Metal（22 个 `.metal` 文件）GPU 内核源码抽离至 `backends/cuda/kernels/` 和 `backends/metal/kernels/` 独立子包，并通过 `cat_surface_gpu._kernels` 按需缓存加载。
- 将 CUDA DARTEL 内核与融合 PCG 求解器从 `dartel.py` 拆分至 `backends/cuda/dartel.py`，进一步分离 CPU 与 CUDA 实现。
- 更新 `pyproject.toml`、`MANIFEST.in`、`scripts/verify_release.py` 与 CI wheel 校验流程，确保发布的 wheel 与源码包完整包含并校核所有内核源码文件。
- 同步更新实现与构建文档以反映新的模块化目录结构；全部命令行参数、Python 接口、算法逻辑与实测性能与 v0.4.0 保持一致。

[版本说明](RELEASE_v0.5.0.zh-CN.md) · [性能报告（v0.4.0）](BENCHMARKS_v0.4.0.zh-CN.md)

## [0.4.0] - 2026-12-01

### 改进

- 优化 Metal 球面膨胀内核：使用 `packed_float3` 压缩共享内存、线程组调整为 96、将 `/ 3.0f` 移出内层循环并提升批步长至 500（Apple M5 端到端由 2.183 s 降至 1.446 s）。
- 优化 CUDA 分块面积平滑内层循环算术（将 `/ 3.0f` 移出内层循环）。
- 在初始旋转与主配准阶段之间复用源/目标重采样拓扑、目标重采样器和平滑拓扑，并为全部后端启用二进制拓扑缓存。
- 在 GPU 初始旋转中引入 Nelder–Mead 批量预计算、Metal 核内 `simd_sum` 融合归约及 `128³` 空间索引网格。
- 移除命令行配对校验中冗余的 `SurfaceTopology` 构建，并优化 `GiftiSurface` 退化面校验路径。
- 将 `src/`、`scripts/`、`tools/` 和 `tests/` 中的全部注释、docstring 及报错/日志统一为英文。

[版本说明](RELEASE_v0.4.0.zh-CN.md) · [性能报告](BENCHMARKS_v0.4.0.zh-CN.md)

## [0.3.0] - 2026-10-18

### 新增

- 面向 Linux、Windows 和 macOS 的跨平台 CPU 后端（NumPy / Numba）。
- 面向 Apple Silicon 的 MLX Metal 后端。
- 命令行工具及 `surf_to_sphere()` 接口的统一设备选择（`cuda`、`cuda:N`、`metal`、`cpu`、`auto`）。
- 覆盖 Linux、Windows 和 macOS 的 CPU CI 流程。

### 改进

- 使用共享内存分块加速 CUDA 面积平滑，保持有序更新与默认 4,999 次迭代。
- GPU 特征求解与 DARTEL 更新切换至 FP32，几何装配和最终速度场指数映射保持 FP64。
- 引入固定拓扑与目标特征缓存，消除多轮配准中的重复校验开销。
- 全面润色并同步中英文文档。

[版本说明](RELEASE_v0.3.0.zh-CN.md) · [性能报告](BENCHMARKS_v0.3.0.zh-CN.md)

## [0.2.0] - 2026-10-13

### 新增

- 曲面几何、沟回深度特征、初始旋转、球面重采样和 DARTEL 配准的纯 Python 实现。
- 面向球面膨胀与配准的参数数据类和数组接口。
- 退化三角形校验与 GIFTI 元数据保留机制。

### 调整

- 以 NumPy、Numba 和 CuPy 替代 PyTorch、Triton 及随包 C 辅助程序。
- 将上游 CAT-Surface 参考提交更新至 `b0c2aa23`。
- 默认配准线性求解器调整为 40 次迭代的 FP64 PCG。
- 改为平台无关的 `py3-none-any` wheel 分发，并精简命令行参数。

### 修复

- 修复固定迭代 PCG 求解在残差精确为零时触发的除零错误。

[版本说明](RELEASE_v0.2.0.zh-CN.md) · [性能报告](BENCHMARKS_v0.2.0.zh-CN.md)

## [0.1.0] - 2026-08-21

### 新增

- 基于 PyTorch 与 Triton 的球面膨胀及 FP64 DARTEL 配准。
- 初始旋转、球面重采样、极点平均与 GIFTI 输出。
- 基于 CAT-Surface `628b6851` 构建的 Linux x86-64 参考程序和辅助程序，附带源码与构建脚本。
- 命令行工具、Conda 环境配置、CPU/CUDA 测试集与性能测试脚本。
- 平台 wheel、Linux 发行包、源码包、CycloneDX 依赖清单及 SHA-256 校验文件。

[版本说明](RELEASE_v0.1.0.zh-CN.md) · [性能报告](BENCHMARKS.zh-CN.md)

[0.5.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.5.0
[0.4.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.4.0
[0.3.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.3.0
[0.2.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.2.0
[0.1.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0
