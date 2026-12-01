# CAT-Surface GPU v0.2.0

[English](RELEASE_v0.2.0.md) · [简体中文](RELEASE_v0.2.0.zh-CN.md)

发布日期：2026-10-13。

v0.2.0 将球面膨胀与球面配准重构为基于 NumPy、Numba 和 CuPy 的独立 Python 软件包，取代了 v0.1 的 PyTorch/Triton 实现以及随包分发的 CAT 可执行程序。

## 主要变化

- 在 Python 中完整实现球面膨胀、沟回深度特征、初始刚性旋转、球面重采样、DARTEL 配准、极点平均与 GIFTI 读写。
- 新增 `Surf2SphereParameters`、`SurfWarpParameters`、`surf_to_sphere_cupy()` 和 `surfwarp_cupy()` 接口。
- 保留 `cat-surf2sphere-gpu` 和 `cat-surfwarp-gpu` 命令，新增进度输出并精简参数选项。
- 支持保留 GIFTI 元数据并校验输入/输出中的退化三角形。
- 修复固定迭代 PCG 残差精确为零时触发的除零错误。
- 提供纯 Python wheel、源码包、固定版本的 CAT-Surface 上游源码、CycloneDX 依赖清单及 SHA-256 校验文件。

## 兼容性

需要 Python 3.11+、NVIDIA GPU 与匹配的 CuPy，不再依赖 PyTorch、Triton 或随包 CAT 辅助程序。CLI 与 API 调整见 [v0.2.0 迁移指南](https://github.com/ayakacxy/cat-surface-gpu/blob/v0.2.0/docs/MIGRATION.zh-CN.md)。

算法参考基线为 CAT-Surface `b0c2aa2395ea4957a331b9444fb54c7716b6572d`，配准默认采用 40 次迭代的 FP64 PCG（同时保留 FMG 选项）。

## 验证与性能

在 RTX 2080 Ti 上 57 项测试（含 8 项 CUDA 测试）全部通过，两条命令在 163,842 顶点的 `fsaverage` 网格上完成端到端运行，三角形索引完全保持且几何有效。

热缓存新进程测试中，GPU 耗时中位数分别为：球面生成 **10.340 s**（较 216.722 s 的 CAT-Surface C 参考程序提速 20.96×）、PCG 配准 **32.550 s**（较 182.182 s 的 C 参考程序提速 5.60×）、FMG 配准 **164.697 s**。详见 [v0.2.0 性能报告](BENCHMARKS_v0.2.0.zh-CN.md)和[验证记录](validation-v0.2.0.json)。

[下载 v0.2.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.2.0) · [安装说明](https://github.com/ayakacxy/cat-surface-gpu/blob/v0.2.0/README.zh-CN.md)
