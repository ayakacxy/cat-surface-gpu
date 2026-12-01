# 可复现性与基准规范

[English](REPRODUCIBILITY.md) · [简体中文](REPRODUCIBILITY.zh-CN.md)

跨后端或跨版本对比时，需保持输入曲面、模板、配准参数和求解器设置一致。v0.3.0 的测试摘要见[性能报告](BENCHMARKS_v0.3.0.zh-CN.md)，逐次计时、输入哈希和几何对比数据见 [benchmark-v0.3.0.json](benchmark-v0.3.0.json)。

## 记录运行信息

建议同时保存执行命令、JSON 摘要以及以下环境信息：

- 软件包版本或 Git 提交哈希
- 操作系统、Python 版本及后端依赖版本
- CPU/GPU 型号、CPU 线程数与实际使用的计算设备
- 各输入网格的 SHA-256 哈希、顶点数和三角形数
- 配准参数、线性求解器类型与迭代上限

两条命令均将进度输出至 `stderr`，将结构化 JSON 摘要输出至 `stdout`：

```bash
cat-surf2sphere-gpu --input-surface white.gii --output-surface sphere.gii --device cuda --threads 8 > sphere.json 2> sphere.log
cat-surfwarp-gpu --source-surface white.gii --source-sphere sphere.gii --target-surface template.white.gii --target-sphere template.sphere.gii --output sphere.reg.gii --device cuda --threads 8 > registration.json 2> registration.log
```

实际计算设备请以 JSON 中的 `device` 字段为准（`backend` 字段仅标识包内实现标签）。跨版本对比时，建议隔离源码目录或虚拟环境，确保包导入路径和编译缓存互不干扰。

## 比较曲面输出

建议先校验网格完整性（顶点数一致、三角形索引完全相同、坐标有限、无零面积三角形），再计算对应顶点的欧氏距离（均值、第 95 百分位数和最大值）；对球面输出，可同时统计以度为单位的角度差。

报告误差时请明确指标定义与单位——逐坐标绝对差与逐顶点欧氏距离属于不同量纲。顶点级差异反映数值一致性，而解剖配准精度需通过解剖标志点或皮层分区对应关系进行评估。

算法参考基线固定在 [UPSTREAM.lock](../UPSTREAM.lock) 指向的 CAT-Surface 提交。上游实现采用全多重网格法（FMG），本项目默认采用预条件共轭梯度法（PCG），并在 CPU 和 CUDA 后端保留了 FMG 选项。对比输出时应同时记录所用求解器、后端及计算精度。

## 测量运行耗时

报告性能时，建议明确区分三种计时范围：

- **端到端命令行耗时**：从进程启动到退出，涵盖 Python 启动、导入、GIFTI 读取、后端初始化、计算和文件写出。
- **CLI `wall_seconds`**：自命令行参数解析完成后开始计时。
- **Python API 阶段耗时**：仅覆盖计算阶段，不含 GIFTI 读写。

冷启动（首次运行）与热缓存耗时应分开统计，因为首次运行包含 Numba/CuPy/MLX 内核编译以及拓扑/模板缓存构建。重复计时时，请注明每次是启动新进程还是复用同一 Python 进程，并至少运行 3 次以报告中位数和范围。

双半球流程需说明计时涵盖单半球还是双半球、串行还是并发执行，以及是否包含全部输出文件的落盘。使用自定义计时器时，停止计时前应先同步 GPU 计算队列。

仓库自带的 `tools/benchmark_versions.py` 可自动完成两份源码间的端到端对比，记录冷/热耗时、源码与输入哈希以及输出几何差异：

```bash
python tools/benchmark_versions.py --help
```

## 缓存与测试网格

- `CAT_SURFACE_CACHE_ROOT`：拓扑与模板缓存目录（默认 `.work/cat-surface/cache`）。
- `NUMBA_CACHE_DIR` / `CUPY_CACHE_DIR`：Numba 与 CuPy 的内核编译缓存目录。

测量冷启动开销时，可指向新建的独立缓存目录。Linux、macOS 和 Windows 的项目本地环境配置示例见[构建指南](BUILDING.zh-CN.md#准备环境)。

合成网格适合安装验证、I/O 检查和轻量单元测试；完整的球面膨胀与配准基准应使用真实皮层尺度的网格，过粗的合成网格在膨胀行为和耗时特征上均与真实皮层差异较大。

[文档目录](README.zh-CN.md) · [项目首页](../README.zh-CN.md)
