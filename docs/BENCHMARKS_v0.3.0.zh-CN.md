# 性能报告：v0.3.0

[English](BENCHMARKS_v0.3.0.md) · [简体中文](BENCHMARKS_v0.3.0.zh-CN.md)

本报告在 Linux（NVIDIA CUDA）和 macOS（Apple Silicon Metal 与 CPU）两个平台上，将 `cat-surface-gpu` v0.3.0 与官方 [CAT-Surface `b0c2aa23`](https://github.com/ChristianGaser/CAT-Surface/tree/b0c2aa2395ea4957a331b9444fb54c7716b6572d) C CPU 参考程序及 `cat-surface-gpu` v0.2.0 进行系统对比。

原始单次测量、完整命令、输入哈希与几何检验数据分别归档在：

- Linux CUDA 与 v0.2.0 对比：[benchmark-v0.3.0.json](benchmark-v0.3.0.json)（同机官方 C 基线见 [benchmark-v0.2.0.json](benchmark-v0.2.0.json)）
- macOS Apple M5（Metal / CPU / 官方 CAT-Surface C）对比：[benchmark-v0.3.0-macos-metal.json](benchmark-v0.3.0-macos-metal.json)

## 统一输入与测试规范

所有单半球测试均使用相同的 4 份公开 `fsaverage` GIFTI 表面（每份 163,842 顶点、327,680 三角形，SHA-256 哈希完全一致）：

- **球面生成**：输入 `lh.white.gii`，`stop_at=10`（执行全部 4,999 次面积平滑）。
- **球面配准**：以 `lh.white.gii` / `lh.sphere.gii` 为源、以 `rh.white.gii` / `rh.sphere.gii` 为目标（`steps=2`、`runs=2`，开启初始旋转与极点平均，`512 × 256` 映射网格）。
- **线性求解器**：官方 CAT-Surface C 参考程序采用 FMG；`cat-surface-gpu` 默认采用 40 次迭代的 PCG（`pcg_check_interval=0`）。

每次计时均启动独立新进程，覆盖进程启动、导入、GIFTI 读取与校验、缓存加载、计算和压缩 GIFTI 写出。表中数值为 3 次热缓存运行的中位数与范围，冷启动首次运行耗时单独列出。

## Linux（Intel Xeon Gold 6230 + NVIDIA RTX 2080 Ti）

测试日期：2026-10-18（Linux x86-64，Python 3.11.15，CuPy 14.2.0，NumPy 2.3.0，SciPy 1.17.1，Numba 0.64.0，nibabel 5.3.3，8 CPU 线程，`rotation_point_chunk=12288`）。官方 CAT-Surface `b0c2aa23` C 参考程序（GCC 9.4.0，`-O2 -fPIC`）数据来自同一主机的 v0.2.0 同输入基准测试。

| 命令 | 官方 CAT-Surface C CPU | v0.2.0 CUDA | v0.3.0 CUDA | 相对 C CPU 加速比 | 相对 v0.2.0 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 球面生成 | 216.722 s | 7.968 s | **2.612 s**（2.601–2.648 s） | **83.0×** | **3.05×** |
| 球面配准 | 182.182 s | 20.479 s | **4.983 s**（4.967–5.116 s） | **36.6×** | **4.11×** |

v0.3.0 CUDA 冷启动首次运行（应用缓存初始为空）耗时分别为：球面生成 **14.050 s**，球面配准 **11.700 s**。

相比 v0.2.0，v0.3.0 的提速主要来自共享内存分块 CUDA 平滑、FP32 特征与 DARTEL 内核（几何装配与最终指数映射保持 FP64）以及固定拓扑和目标特征缓存。

### 数值一致性（v0.3.0 CUDA 与 v0.2.0 CUDA 对比）

两个版本均完整保留三角形索引，输出坐标有限且不含零面积三角形，各自重复运行 3 次的结果逐元素一致。

| 对比指标（v0.3.0 相对 v0.2.0） | 球面生成 | 球面配准 |
| --- | ---: | ---: |
| 最大逐坐标绝对差 | 0.000244141 | 0.001388580 |
| 最大顶点欧氏距离 | 0.000286091 | 0.001632973 |
| 最大角度差 | 0.000227° | 0.093562° |
| 第 99 百分位角度差 | 0.000195° | 0.048106° |
| 对应面法向量点积为负的数量 | 0 | 34 |

坐标差与顶点距离采用 GIFTI 原始单位，角度差按归一化顶点向量计算。上述指标反映版本间的数值一致性；解剖配准精度评估需基于解剖标志点或皮层分区基准。

## macOS（Apple M5：Metal、CPU 与官方 CAT-Surface C 对比）

测试日期：2026-12-01，硬件平台为 Apple M5（macOS `arm64`，Python 3.11.14，MLX 0.32.2，NumPy 2.3.0，SciPy 1.17.1，Numba 0.64.0，nibabel 5.3.3，8 CPU 线程）。官方 CAT-Surface `b0c2aa23` C 参考程序使用 Apple Clang `-O2 -fPIC` 原生编译为 `arm64`，并在同一测试会话中使用相同 `fsaverage` 输入实测对比。

| 命令 | 官方 CAT-Surface C CPU（`arm64`） | v0.3.0 CPU（Numba） | v0.3.0 Metal（MLX） | Metal 相对 C CPU | CPU 相对 C CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 球面生成 | 36.785 s（36.590–36.846 s） | 10.511 s（10.471–11.321 s） | **2.183 s**（2.164–2.332 s） | **16.85×** | **3.50×** |
| 球面配准 | 40.942 s（37.712–42.087 s） | 11.076 s（9.986–12.707 s） | **2.963 s**（2.901–3.543 s） | **13.82×** | **3.70×** |

Apple M5 冷启动首次运行耗时分别为：Metal 球面生成 **5.967 s**、Metal 球面配准 **5.287 s**、CPU 球面生成 **10.462 s**、CPU 球面配准 **13.324 s**。

### 相对官方 CAT-Surface C CPU（`b0c2aa23`）的数值对比

Metal 与 CPU 后端的所有输出均完整保留三角形索引，坐标有限且无零面积三角形。下表误差使用 GIFTI 坐标单位（球面膨胀输出球半径约 72 mm，配准输出为单位球）：

| 对比项（相对官方 CAT-Surface C CPU） | 逐坐标绝对差（最大 / 均值 / p99） | 顶点欧氏距离（最大 / 均值 / p99） |
| --- | ---: | ---: |
| 球面生成 — Metal（MLX） | 0.0578 / 0.0187 / 0.0501 | 0.0623 / 0.0365 / 0.0613 |
| 球面生成 — CPU（Numba） | 0.0578 / 0.0188 / 0.0501 | 0.0623 / 0.0365 / 0.0613 |
| 球面配准 — Metal（MLX，PCG） | 0.1663 / 0.0128 / 0.0965 | 0.1668 / 0.0276 / 0.1224 |
| 球面配准 — CPU（Numba，PCG） | 0.1662 / 0.0128 / 0.0965 | 0.1666 / 0.0276 / 0.1222 |

CPU、CUDA 与 Metal 三个后端相对官方 C 程序的数值差异高度一致，差异来源为并行着色组顶点更新顺序（球面膨胀）以及 PCG 与 FMG 的求解器差异（球面配准）。在同一版本内直接对比 Metal（FP32）与 CPU（FP64），球面生成最大角度差为 **0.000053°**（p99 `0.000040°`，最大顶点距离 `0.000067`），球面配准最大角度差为 **0.0761°**（p99 `0.0445°`，最大顶点距离 `0.001328`）。

## 双半球流程耗时（Linux RTX 2080 Ti）

为评估典型的双半球处理场景，将公开 `fsaverage` 白质表面重采样至每半球 61,442 个顶点，随后在同一 Python 进程内串行完成双半球的球面膨胀、升采样至 245,762 顶点以及配准（输入、模板与固定拓扑预先加载）。

| 计时范围 | 中位数（3 次热缓存运行） |
| --- | ---: |
| 双半球端到端处理（含写出 4 个压缩 GIFTI 文件） | 9.731 s |
| 内部球面生成与配准阶段计时之和 | 5.771 s |

端到端耗时包含网格升采样、校验与 GIFTI 写出，不含进程启动与初始输入加载。

## 复现版本对比

按 [README](../README.zh-CN.md) 安装 CUDA 依赖后，可在仓库根目录使用 `fsaverage`（或其他合规的源/目标表面）复现对比。以下示例从 `v0.2.0` 标签导出基线代码：

```bash
mkdir -p .work/version-benchmark/{tmp,cache,baseline}
export TMPDIR="$PWD/.work/version-benchmark/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$PWD/.work/version-benchmark/cache"
export PYTHONDONTWRITEBYTECODE=1

git archive v0.2.0 src | tar -x -C .work/version-benchmark/baseline

python tools/benchmark_versions.py \
  --baseline-source .work/version-benchmark/baseline/src \
  --candidate-source src \
  --source-surface /path/to/fsaverage/lh.white.gii \
  --source-sphere /path/to/fsaverage/lh.sphere.gii \
  --target-surface /path/to/fsaverage/rh.white.gii \
  --target-sphere /path/to/fsaverage/rh.sphere.gii \
  --work-dir .work/version-benchmark/results \
  --device cuda --repeats 3 --threads 8
```

`--work-dir` 需指向尚未创建的目录。脚本会为两个版本分别隔离缓存，执行 1 次冷启动和 3 次正式计时，自动完成重复性检查与输出几何对比，并生成 `report.json`、运行日志和输出表面。
