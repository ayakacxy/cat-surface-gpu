# CAT-Surface GPU v0.1.0

[English](RELEASE_v0.1.0.md) · [简体中文](RELEASE_v0.1.0.zh-CN.md)

发布日期：2026-08-21。

首个版本基于 PyTorch 与 Triton 为 CAT-Surface 球面膨胀和球面配准提供 GPU 加速，并随包附带 Linux x86-64 CPU 参考程序与辅助程序。

## 主要特性

- 提供 `cat-surf2sphere-gpu`、`cat-surfwarp-gpu` 和 `cat-surface-rotation-gpu` 命令行工具。
- 使用 Triton 实现有序面积平滑（初始膨胀阶段由随包 CPU 参考程序完成）。
- 配准流程覆盖 FP64 DARTEL、初始旋转、球面重采样、极点平均与 GIFTI 写出。
- 附带基于 CAT-Surface `628b6851d8638f3ab773cd25c0ec406d0ec61ede` 构建的 Linux x86-64 参考程序和辅助程序，以及对应源码与构建脚本。
- 提供平台 wheel、Linux 分发包、源码包、CycloneDX 依赖清单及 SHA-256 校验文件。

## 发布验证

在 RTX 2080 Ti 与 PyTorch 2.6.0+cu126 环境下，左半球成对单次验证结果如下：

| 组件 | CPU 参考程序 | GPU | 加速比 | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| Surf2Sphere | 54.985 s | 10.689 s | 5.144× | 1.144e-5 |
| SurfWarp | 126.658 s | 35.061 s | 3.613× | 5.481e-5 |

三角形数组完全一致，球面生成执行了全部 4,999 次平滑。另一次双半球流程（球面生成、拓扑升采样与配准）总耗时 55.2573 s。网格规模、计时范围及多线程测试见 [v0.1.0 性能报告](BENCHMARKS.zh-CN.md)。

CPU 测试（33 项）与 CUDA 主机测试（34 项）全部通过，CI、CodeQL、wheel 安装、命令行入口与校验和均已完成核验。

[下载 v0.1.0](https://github.com/ayakacxy/cat-surface-gpu/releases/tag/v0.1.0) · [安装说明](https://github.com/ayakacxy/cat-surface-gpu/blob/v0.1.0/README.zh-CN.md)
