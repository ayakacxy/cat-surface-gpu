# CAT-Surface GPU v0.4.0

[English](RELEASE_v0.4.0.md) · [简体中文](RELEASE_v0.4.0.zh-CN.md)

发布日期：2026-12-01。

v0.4.0 进一步优化了 Metal、CUDA 和 CPU 后端的球面膨胀与球面配准性能，消除了配准流程中的重复拓扑构建，并将全部源码注释、docstring 及运行时报错/日志统一为英文。

## 性能优化

- **Metal 球面膨胀**：共享内存坐标改用 `packed_float3`（共享内存占用降低 25%），线程组调整为 96，将 `/ 3.0f` 移出内层三角形循环，编译批处理步长提高至 500。在 Apple M5 上，`cat-surf2sphere-gpu` 端到端耗时由 **2.183 s** 降至 **1.446 s**（较 v0.3.0 提速 **1.51×**，较官方 CAT-Surface `b0c2aa23` C CPU 提速 **25.44×**），其中 4,999 次面积平滑由 1.086 s 降至 **0.585 s**。
- **CUDA 球面膨胀**：将 `/ 3.0f` 移出分块平滑内层循环，RTX 2080 Ti 上 `areal_smoothing` 由 0.297 s 降至 **0.260 s**，总计算耗时由 0.784 s 降至 **0.684 s**。
- **球面配准（CUDA、Metal 与 CPU）**：
  - 在初始旋转与主配准阶段之间复用源/目标重采样拓扑、目标重采样器和平滑拓扑，并为全部后端启用二进制拓扑缓存。
  - 在 Nelder–Mead 旋转细化中引入候选点批量预计算（一次 GPU 提交同时计算 `reflected`/`expanded`/`contracted`，收缩步批量提交 3 个顶点），在保持优化轨迹完全一致的前提下将 CPU–GPU 同步次数减半。
  - Metal 旋转代价核改用线程组内 `simd_sum` 融合归约，消除全局误差缓冲写出。
  - 81,920 面旋转空间索引网格由 `256³` 调整为 `128³`（内存/显存占用降至 1/8，建表更快）。
  - 移除命令行配对校验中冗余的 `SurfaceTopology` 构建，并为 `GiftiSurface` 退化面校验引入 float32 快速路径与精确 float64 回退。
  - 在 Apple M5 Metal 上，`initial_rotation` 由 0.772 s 降至 **0.369 s**（提速 **2.09×**），`cat-surfwarp-gpu` 端到端耗时由 **2.963 s** 降至 **2.421 s**（较 v0.3.0 提速 **1.22×**，较官方 CAT-Surface C CPU 提速 **16.91×**）。

## 性能摘要（163,842 顶点 `fsaverage`，热缓存）

| 平台 | 后端 | 球面生成 | 球面配准 | 相对官方 CAT C CPU 加速比 |
| --- | --- | ---: | ---: | ---: |
| macOS（Apple M5） | Metal（MLX） | **1.446 s** | **2.421 s** | **25.4× / 16.9×** |
| Linux（RTX 2080 Ti） | CUDA（CuPy） | **0.684 s** 纯计算* | **3.729 s** 纯计算* | **83.0× / 36.6×**（v0.3.0 CLI 基线） |

*Linux 服务器验证期间后台 CPU 负载较高；纯 GPU 计算耗时较 v0.3.0 稳定提升（球面生成 `0.784 s → 0.684 s`，初始旋转 `1.633 s → 1.001 s`）。完整测试方法与数值一致性数据见 [v0.4.0 性能报告](BENCHMARKS_v0.4.0.zh-CN.md)。

## 代码与文档规范

- 将 `src/`、`scripts/`、`tools/` 和 `tests/` 中的全部代码注释、docstring、GPU 内核注释以及运行时报错/日志统一为英文。
- 同步更新 `CONTRIBUTING.md` / `CONTRIBUTING.zh-CN.md` 的代码语言规范，并润色全套中英文用户文档。

## 兼容性与验证

需要 Python 3.11+，全部命令行参数与 Python 接口与 v0.3.0 完全兼容。Linux RTX 2080 Ti 上 60/60 项 CPU + CUDA 测试全部通过，Apple M5 上 51/51 项 CPU + Metal 测试全部通过；相对 v0.3.0 最大顶点差为 `0.000035`（球面生成）与 `0.0024`（球面配准）。

[下载 v0.4.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.4.0)
