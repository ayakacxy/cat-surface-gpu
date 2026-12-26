# 实现说明与 Python 接口

[English](IMPLEMENTATION.md) · [简体中文](IMPLEMENTATION.zh-CN.md)

`cat_surface_gpu` 提供基于数组的 Python 接口，用于在 CPU、NVIDIA CUDA 和 Apple Metal 上执行皮层球面膨胀与球面配准，并内置 GIFTI 文件读写支持。安装方式与命令行示例见[项目首页](../README.zh-CN.md)。

## 曲面数据与 GIFTI 读写

单个皮层表面由形状为 `(N, 3)` 的浮点顶点数组与形状为 `(M, 3)` 的整数三角形数组（顶点索引从 0 开始）表示。输入应为闭合、可映射至球面的三角网格，坐标为有限值且不含零面积三角形。

配准需要提供源与模板各自的解剖表面及对应球面。源数据或模板数据内部，表面与球面的顶点顺序和三角形索引必须一致；源与模板之间允许使用不同分辨率的网格。配准输出的球面保持源表面的顶点顺序与三角形拓扑。

- `load_gifti_surface(path)`：读取 GIFTI 文件中的点集和三角形数组，返回 `GiftiSurface`。
- `save_gifti_surface(surface, path)`：以 `float32` 写入顶点、`int32` 写入三角形。传入 `surface.reference` 时，会保留原文件的图像元数据、标签、数组元数据和坐标系变换信息。

计算过程直接使用输入网格的坐标，不额外应用 MRI 仿射矩阵或坐标系转换。

## 球面膨胀

```python
from cat_surface_gpu import (
    GiftiSurface,
    Surf2SphereParameters,
    load_gifti_surface,
    save_gifti_surface,
    surf_to_sphere,
)

surface = load_gifti_surface("white.gii")
vertices, timings = surf_to_sphere(
    surface.vertices,
    surface.faces,
    parameters=Surf2SphereParameters(stop_at=10),
    device="cuda",
)
save_gifti_surface(
    GiftiSurface(vertices, surface.faces, surface.reference),
    "sphere.gii",
)
```

函数签名：

```text
surf_to_sphere(
    vertices, faces, parameters=None, topology=None,
    *, device="cuda", progress=None,
)
```

函数返回 `(vertices, timings)`。`stop_at=10` 执行完整膨胀流程；设置更小的值可提前终止（小于 `5` 时返回中间膨胀表面）。若多次处理拓扑连接相同的网格，可通过 `topology` 传入预先构建的 `SurfaceTopology` 对象以复用邻接信息。

`device` 支持 `"cpu"`、`"cuda"`、`"metal"` 和 `"auto"`。`"auto"` 模式下，Apple Silicon macOS 优先选择 Metal，配备可用 NVIDIA GPU 的平台选择 CUDA，其余回退至 CPU；显式指定不可用的后端时会抛出异常。

此外，`surf_to_sphere_cupy(...)` 作为 CUDA 专用入口保留。在 Python 中如需指定某张 NVIDIA GPU，可将调用置于 `cupy.cuda.Device(index)` 上下文管理器内。

## 曲面配准

```python
from cat_surface_gpu import (
    GiftiSurface,
    SurfWarpParameters,
    load_gifti_surface,
    save_gifti_surface,
    surfwarp_cupy,
)

source = load_gifti_surface("white.gii")
source_sphere = load_gifti_surface("sphere.gii")
target = load_gifti_surface("template.white.gii")
target_sphere = load_gifti_surface("template.sphere.gii")

result = surfwarp_cupy(
    source.vertices,
    source_sphere.vertices,
    source.faces,
    target.vertices,
    target_sphere.vertices,
    target.faces,
    parameters=SurfWarpParameters(),
    backend="cupy",
)
save_gifti_surface(
    GiftiSurface(result.vertices, source.faces, source_sphere.reference),
    "sphere.reg.gii",
)
```

`surfwarp_cupy` 为保持向后兼容沿用了原有命名，实际支持三种后端：`backend="cupy"`（CUDA）、`"cpu"` 和 `"metal"`。自动设备选择（`--device auto`）在命令行层完成解析后再分发至该函数。

`SurfWarpResult` 包含以下字段：

| 字段 | 说明 |
| --- | --- |
| `vertices` | 最终配准后的源球面（启用极点平均时包含平均结果） |
| `velocity` | 最后一轮主配准的速度场 |
| `deformation` | 最后一轮主配准的形变场 |
| `timings` | 各阶段耗时与旋转参数记录 |
| `objectives` | 优化过程中记录的目标函数值 |

最终配准结果请使用 `result.vertices`。当启用多轮配准或极点平均时，`velocity` 和 `deformation` 仅对应最后一轮主配准。

球面膨胀与配准接口均支持 `progress` 回调，用于接收阶段状态字符串。由于文件读写独立于数组接口，返回的 `timings` 字典不包含 GIFTI 读写耗时。

### 配准参数

核心参数由 [`SurfWarpParameters`](../src/cat_surface_gpu/parameters.py) 定义：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `steps` | `2` | type-5 沟回深度特征的尺度数（`1` 或 `2`） |
| `runs` | `2` | 连续配准轮数 |
| `rotate` | `True` | 启用初始刚性旋转搜索 |
| `average` | `True` | 旋转极点后再配准，并对结果取平均 |
| `map_size` | `(512, 256)` | 球面映射网格尺寸 `(宽, 高)` |
| `loop` | `6` | DARTEL 多尺度调度层数 |
| `iterations` | `3` | 每层 DARTEL 的更新次数 |
| `curvature_fwhm` | `5.0` | 初始特征平滑 FWHM |
| `mu` / `mu_rate` / `mu_change` | `0.125` / `1.25` / `4` | 膜正则化调度参数 |
| `lm_regularization` | `0.001` | Levenberg–Marquardt 阻尼正则化参数 |

求解器与旋转分批参数通过 `surfwarp_cupy` 的关键字参数指定：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `solver_backend` | `"pcg"` | 线性求解器：`"pcg"` 或 `"fmg"`（Metal 仅支持 `"pcg"`） |
| `solver_iterations` | `40` | 每次 PCG 求解的最大迭代次数（FMG 忽略此项） |
| `pcg_check_interval` | `0` | 残差检查间隔；`0` 表示执行固定迭代次数 |
| `rotation_point_chunk` | `16384` | 旋转搜索时每批处理的顶点数 |
| `rotation_refine` | `True` | 对初始刚性旋转估计进行细化 |
| `rotation_max_iter` | `500` | 旋转细化的最大迭代次数 |

Metal 后端要求 `solver_backend="pcg"` 且 `pcg_check_interval=0`。调小 `rotation_point_chunk` 可降低旋转阶段的临时显存/内存占用，不影响网格顶点数。

当前实现支持采用 type-5 深度特征与膜正则化的配准模型，以下参数保持固定：`code=1`、`regularization_type=1`、`multires_levels=0`、`resampled_triangles=81920`、`lambda_value=0`、`surface_fwhm=0`、`cycles=3`。传入不支持的取值将抛出 `ValueError`。

## 算法流程与后端架构

- **球面膨胀**：依次完成解剖表面平滑、球面投影与保面积平滑迭代。
- **球面配准**：先估计初始刚性旋转，再将沟回深度特征重采样至球面网格，求解 DARTEL 速度场并将形变映射回源顶点（默认开启多轮配准和极点平均）。

CPU 后端基于 NumPy 和 Numba 实现；CUDA 与 Metal 内核源码分别以独立 `.cuh` 与 `.metal` 文件存放于 `backends/cuda/kernels/` 和 `backends/metal/kernels/`，通过 `cat_surface_gpu._kernels` 按需加载并由 CuPy 和 MLX 即时编译执行，CUDA DARTEL 内核与融合 PCG 求解器位于 `backends/cuda/dartel.py`。默认的 CUDA 与 Metal 配准路径在特征求解和 DARTEL 更新中使用 FP32，在几何装配和最终速度场指数映射中保持 FP64 精度。

算法以 [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) 为参考。上游实现采用全多重网格法（FMG），本项目为适配 GPU 并行计算默认采用预条件共轭梯度法（PCG），同时在 CPU 和 CUDA 后端保留了 FMG 选项。对比规范见[复现指南](REPRODUCIBILITY.zh-CN.md)，实测性能见[性能报告](BENCHMARKS_v0.4.0.zh-CN.md)。

[文档目录](README.zh-CN.md) · [项目首页](../README.zh-CN.md)
