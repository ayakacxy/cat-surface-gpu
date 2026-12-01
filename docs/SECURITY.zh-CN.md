# 安全政策

[English](SECURITY.md) · [简体中文](SECURITY.zh-CN.md)

## 受支持版本

安全修复面向最新稳定版本。反馈前请先确认问题在最新版本中仍可复现。

## 漏洞报告方式

请通过 [GitHub 私密漏洞报告](https://github.com/ayakacxy/cat-surface-gpu/security/advisories/new)提交安全问题，勿在公开 issue 中披露未修复的漏洞。

报告请包含受影响版本、运行环境、复现步骤与潜在影响，并使用合成输入、清理日志中的凭据或个人数据。维护者会在核实后与报告者协同推进修复与披露。

## 数据处理说明

CAT-Surface GPU 全程在本地处理表面文件，不收集遥测数据，也不向外部上传任何输入。GIFTI 读写由 `nibabel` 完成，数值计算在本地通过 NumPy/Numba、CuPy 或 MLX 执行。
