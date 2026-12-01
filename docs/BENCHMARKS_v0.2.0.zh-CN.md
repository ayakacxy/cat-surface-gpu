# 性能报告：v0.2.0

[English](BENCHMARKS_v0.2.0.md) · [简体中文](BENCHMARKS_v0.2.0.zh-CN.md)

测试日期：2026-10-13，对比 v0.2.0 发布版 wheel 与未修改的 CAT-Surface C 参考程序（`b0c2aa2395ea4957a331b9444fb54c7716b6572d`）。逐次计时、参数、输入哈希和几何对比详见 [benchmark-v0.2.0.json](benchmark-v0.2.0.json)。

## 测试环境与输入

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2080 Ti（11 GiB） |
| CPU | 双路 Intel Xeon Gold 6230 @ 2.10 GHz |
| Python / CuPy | 3.11.15 / 14.2.0 |
| NumPy / SciPy / Numba / nibabel | 2.3.0 / 1.17.1 / 0.64.0 / 5.3.3 |
| CUDA 运行时 | 12.6 |
| Numba CPU 线程数 | 8 |
| C 参考程序编译 | GCC 9.4.0，`-O2 -fPIC`，静态库 |
| 输入网格 | 公开 `fsaverage` 表面（每份 163,842 顶点，327,680 三角形） |
| 球面生成参数 | `stop_at=10`（执行全部 4,999 次面积平滑） |
| 配准参数 | `steps=2`、`runs=2`，开启极点平均与旋转，`512 × 256` 网格，type-5 特征 |
| GPU 求解器 | 默认 PCG（40 次迭代）；FMG 单独测量 |

球面生成使用 `lh.white.gii`；配准将 `lh.white.gii` / `lh.sphere.gii` 映射至 `rh.white.gii` / `rh.sphere.gii`。C 参考程序采用默认内部线程设置。

## 端到端命令行耗时

下表为热缓存条件下三次新进程运行的中位数与范围，各轮交替执行顺序。计时从进程启动到退出，包含导入、GIFTI 读取、CUDA 初始化、计算与 GIFTI 写出。

| 组件 | CAT-Surface C CPU 中位数 | GPU v0.2.0 中位数 | 加速比 | CPU 范围 | GPU 范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 球面生成 | 216.722 s | 10.340 s | 20.96× | 212.922–263.969 s | 9.907–13.642 s |
| 球面配准（默认 PCG） | 182.182 s | 32.550 s | 5.60× | 180.606–186.225 s | 28.075–35.514 s |
| 球面配准（FMG） | 182.182 s | 164.697 s | 1.11× | 180.606–186.225 s | 129.926–179.939 s |

C 参考程序采用 FMG，因此默认 PCG 一行同时体现 GPU 加速与求解器变更的收益。冷启动首次 GPU 调用（按序共用新建缓存）耗时分别为：球面生成 **17.766 s**、PCG 配准 **48.985 s**、FMG 配准 **130.208 s**。

## 数值一致性对比

所有输出均完整保留三角形索引，坐标有限且无零面积三角形。下表列出三次对比中各指标的最大值（单位为 GIFTI 坐标单位）：

| 组件 | 逐坐标绝对差（最大 / 均值 / p99） | 顶点欧氏距离（最大 / 均值 / p99） |
| --- | ---: | ---: |
| 球面生成 | 0.057757 / 0.018752 / 0.050117 | 0.062416 / 0.036491 / 0.061337 |
| 球面配准（PCG） | 0.166157 / 0.012807 / 0.096529 | 0.166649 / 0.027569 / 0.122179 |
| 球面配准（FMG） | 0.165802 / 0.012483 / 0.095415 | 0.166345 / 0.026878 / 0.122087 |

小幅坐标差异源于 GPU 按独立着色组并行更新顶点（C 实现为串行更新）以及求解器差异。

## 复现对比

安装 v0.2.0 后，使用当前仓库中的 `tools/benchmark_cat_surface.py`。以下 Linux 示例在 `.work/performance` 下编译固定的 CAT-Surface C 参考程序：

```bash
mkdir -p .work/performance/{tmp,cache/pip,cache/numba,cache/cupy,cache/cuda,source}
export TMPDIR="$PWD/.work/performance/tmp" TMP="$PWD/.work/performance/tmp" TEMP="$PWD/.work/performance/tmp"
export XDG_CACHE_HOME="$PWD/.work/performance/cache"
export PIP_CACHE_DIR="$PWD/.work/performance/cache/pip"
export NUMBA_CACHE_DIR="$PWD/.work/performance/cache/numba"
export CUPY_CACHE_DIR="$PWD/.work/performance/cache/cupy"
export CUDA_CACHE_PATH="$PWD/.work/performance/cache/cuda"
export PYTHONPYCACHEPREFIX="$PWD/.work/performance/cache/pycache"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMBA_NUM_THREADS=8

gh release download v0.2.0 --repo ayakacxy/cat-surface-gpu \
  --pattern 'CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d.tar.gz' \
  --dir .work/performance/source

tar -xf .work/performance/source/CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d.tar.gz \
  -C .work/performance/source
CAT_REFERENCE_ROOT="$PWD/.work/performance/source/CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d"
(
  cd "$CAT_REFERENCE_ROOT"
  NOCONFIGURE=1 ./autogen.sh
  CFLAGS='-O2 -fPIC' ./configure --disable-shared --enable-static
  make -j8 libCAT.la
  make -C Progs -j8 CAT_Surf2Sphere CAT_SurfWarp
)
```

运行成对测试：

```bash
python tools/benchmark_cat_surface.py \
  --reference-sphere "$CAT_REFERENCE_ROOT/Progs/CAT_Surf2Sphere" \
  --reference-warp "$CAT_REFERENCE_ROOT/Progs/CAT_SurfWarp" \
  --source-surface /path/to/fsaverage/lh.white.gii \
  --source-sphere /path/to/fsaverage/lh.sphere.gii \
  --target-surface /path/to/fsaverage/rh.white.gii \
  --target-sphere /path/to/fsaverage/rh.sphere.gii \
  --work-dir .work/performance/results \
  --repeats 3 --threads 8 --include-fmg
```
