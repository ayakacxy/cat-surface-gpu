# 版本迁移指南

[English](MIGRATION.md) · [简体中文](MIGRATION.zh-CN.md)

新用户安装请参考[项目首页](../README.zh-CN.md#install)。本文档汇总从旧版本升级时需要注意的接口、命令行与依赖变化。

## 从 v0.2 升级至 v0.3

命令名称、文件参数以及既有 CUDA 数组接口均保持向后兼容。命令行默认设备仍为 `cuda`，现有 CUDA 脚本无需修改。

v0.3 新增完整的 CPU 和 Apple Silicon Metal 后端：

| 后端 | 安装命令 | CLI 选项 |
| --- | --- | --- |
| CPU | `python -m pip install .` | `--device cpu` |
| NVIDIA CUDA | `python -m pip install ".[cuda]"` | `--device cuda` 或 `--device cuda:N` |
| Apple Metal | `python -m pip install ".[metal]"` | `--device metal` |

使用 `--device auto` 可自动优先选择可用 GPU，否则回退至 CPU；显式指定不可用的后端时会直接报错。

### Python 接口变化

- **球面膨胀**：推荐使用 `surf_to_sphere(..., device="cuda")`，支持 `"cpu"`、`"cuda"`、`"metal"` 和 `"auto"`；原有的 `surf_to_sphere_cupy(...)` 继续保留。
- **球面配准**：`surfwarp_cupy(..., backend="cupy")` 现已支持 `"cpu"`、`"cupy"`（CUDA）与 `"metal"`。Metal 后端使用默认的 PCG 求解器（`pcg_check_interval=0`）。完整示例见[实现说明与 Python 接口](IMPLEMENTATION.zh-CN.md)。

### 数值精度与性能变化

默认 CUDA 路径在特征求解和 DARTEL 更新中改用 FP32，几何装配与最终速度场指数映射保持 FP64。配合共享内存分块平滑与缓存复用，运行速度显著提升，与 v0.2.0 的输出存在微小浮点差异，详情见 [v0.3.0 性能报告](BENCHMARKS_v0.3.0.zh-CN.md)。

## 从 v0.1 升级

自 v0.2 起，`cat-surface-gpu` 转为基于 NumPy、SciPy、Numba 和 nibabel 的独立纯 Python 包，GPU 加速通过 CuPy（`cuda`）或 MLX（`metal`）提供，不再依赖 PyTorch、Triton 或随包附带的 CAT 可执行程序。

### 命令行变化

两条主命令及文件路径参数保持不变：

```text
cat-surf2sphere-gpu --input-surface ... --output-surface ...
cat-surfwarp-gpu --source-surface ... --source-sphere ... --target-surface ... --target-sphere ... --output ...
```

- 移除 v0.1 的旧选项：`--kernel`、`--dtype`、`--preprocess-kernel`、`--areal-schedule`、`--areal-arithmetic`、`--rotation-feature-backend`、`--stencil-threads`、`--dartel-dtype`、`--squaring-kernel` 和 `--cuda-graph`。
- 使用 `--device` 选择后端、`--threads` 控制 CPU 线程数，使用 `--solver-backend` 和 `--solver-iterations` 配置配准求解器。
- 初始旋转与极点平均默认开启（可通过 `--no-rotate` / `--no-average` 关闭，`--avg` 为 `--average` 别名）。初始旋转已整合至 `cat-surfwarp-gpu`，不再保留独立旋转命令。

### Python 接口与参考基线变化

v0.1 中面向文件路径的 `run_cat_surf2sphere_gpu` 与 `run_cat_surface_gpu_pipeline` 已替换为数组接口：使用 `load_gifti_surface` 读取网格，调用 `surf_to_sphere` 或 `surfwarp_cupy` 完成计算，再用 `save_gifti_surface` 写出结果。

上游算法参考基线由 CAT-Surface `628b6851` 更新至 `b0c2aa23`，默认配准求解器由 FMG 调整为 PCG。完整历史变更见[更新日志](CHANGELOG.zh-CN.md)。

[文档目录](README.zh-CN.md) · [项目首页](../README.zh-CN.md)
