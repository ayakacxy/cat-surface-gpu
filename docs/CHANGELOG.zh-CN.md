# 更新日志

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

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

[0.3.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.3.0
[0.2.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.2.0
[0.1.0]: https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0
