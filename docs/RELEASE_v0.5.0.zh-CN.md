# CAT-Surface GPU v0.5.0

[English](RELEASE_v0.5.0.md) · [简体中文](RELEASE_v0.5.0.zh-CN.md)

发布日期：2026-12-26。

v0.5.0 重构了 GPU 后端代码组织方式：将全部 CUDA 与 Metal 内核源码从 Python 模块抽离为独立内核子包，并将 CUDA DARTEL 实现拆分至专用后端模块，便于语法高亮、代码维护与后续算子拓展。

## 代码结构与打包改进

- **独立 GPU 内核源码**：将原本内嵌在 Python 字符串中的 11 个 CUDA 内核（`.cuh`）与 22 个 Metal 内核（`.metal`）拆分至 `src/cat_surface_gpu/backends/cuda/kernels/` 与 `src/cat_surface_gpu/backends/metal/kernels/`。
- **统一内核加载器**：新增 `cat_surface_gpu._kernels`（提供 `load_kernel` 与 `compose_kernel_sources`），基于 `importlib.resources` 与 `functools.lru_cache` 按需加载随包分发的内核源码。
- **CUDA DARTEL 模块拆分**：将 CUDA DARTEL 内核与融合 PCG 求解器从 `src/cat_surface_gpu/dartel.py` 移至 `src/cat_surface_gpu/backends/cuda/dartel.py`，使 CPU 与 CUDA 逻辑边界更清晰。
- **打包与校验增强**：更新 `pyproject.toml`（`package-data`）、`MANIFEST.in`、`scripts/verify_release.py` 与 CI wheel 校验流程，确保发布的 wheel 和源码包完整包含并逐一核验全部 `.cuh` 与 `.metal` 文件。
- **文档同步**：同步更新中英文[实现说明](IMPLEMENTATION.zh-CN.md)与[源码构建指南](BUILDING.zh-CN.md)。

## 兼容性与验证

需要 Python 3.11+。全部命令行参数、Python 接口、算法逻辑与运行性能均与 v0.4.0 保持一致（性能基线见 [v0.4.0 性能报告](BENCHMARKS_v0.4.0.zh-CN.md)）。已在 Apple M5 上通过全套 CPU 与 Metal 单元测试，并对全部 33 个 CUDA/Metal 内核文件完成了静态引用检查与隔离 wheel 安装验证。

[下载 v0.5.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.5.0)
