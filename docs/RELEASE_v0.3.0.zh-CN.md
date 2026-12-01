# CAT-Surface GPU v0.3.0

[English](RELEASE_v0.3.0.md) · [简体中文](RELEASE_v0.3.0.zh-CN.md)

发布日期：2026-10-18。

v0.3.0 新增跨平台 CPU 与 Apple Silicon Metal 后端，并大幅提升 CUDA 球面膨胀与球面配准的运行速度。

## 新增功能

- **CPU 后端**：基于 NumPy 和 Numba，支持 Linux、Windows 与 macOS。
- **Apple Silicon Metal 后端**：基于 MLX，为 macOS `arm64` 提供原生 GPU 加速。
- **统一设备选择**：两条命令行工具均支持 `--device {cuda,cuda:N,metal,cpu,auto}`，Python 接口新增 `surf_to_sphere(..., device=...)`。
- **跨平台 CI**：在 Linux、Windows 和 macOS 上持续运行 CPU 测试与打包验证。

## 性能提升

- CUDA 面积平滑采用共享内存分块，保持有序更新与默认的 4,999 次迭代。
- GPU 配准采用混合精度策略：特征求解与 DARTEL 更新使用 FP32，几何装配与最终速度场指数映射保持 FP64（默认 40 次 PCG 迭代）。
- 引入固定拓扑与目标特征缓存，避免多轮配准中的重复校验开销。

在 163,842 顶点的 `fsaverage` 单半球网格上（热缓存三次独立进程中位数）：

| 平台 | 后端 | 球面生成 | 球面配准 | 相对官方 CAT C CPU 加速比 |
| --- | --- | ---: | ---: | ---: |
| Linux（RTX 2080 Ti） | CUDA（CuPy） | **2.612 s** | **4.983 s** | **83.0× / 36.6×** |
| macOS（Apple M5） | Metal（MLX） | **2.183 s** | **2.963 s** | **16.9× / 13.8×** |
| macOS（Apple M5） | CPU（Numba） | **10.511 s** | **11.076 s** | **3.5× / 3.7×** |

在同台 RTX 2080 Ti 上，v0.3.0 较 v0.2.0 球面生成提速 **3.05×**，球面配准提速 **4.11×**。完整测试条件、冷启动耗时与数值对比见 [v0.3.0 性能报告](BENCHMARKS_v0.3.0.zh-CN.md)。

## 兼容性

需要 Python 3.11+。既有命令名称、参数与 CUDA 数组接口均保持兼容，命令行默认设备仍为 `cuda`（可使用 `--device auto` 自动选择可用后端）。

`surfwarp_cupy()` 支持 `backend="cpu"`、`"cupy"` 或 `"metal"`；Metal 使用默认的 PCG 求解器（`pcg_check_interval=0`），CPU 与 CUDA 亦支持 FMG。详见[迁移指南](MIGRATION.zh-CN.md)和[安装说明](../README.zh-CN.md)。

[下载 v0.3.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.3.0)
