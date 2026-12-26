# 从源码构建

[English](BUILDING.md) · [简体中文](BUILDING.zh-CN.md)

本项目使用 `setuptools` 打包，要求 Python 3.11 及以上版本。发布的 wheel 包含纯 Python 代码以及随包分发的独立 CUDA（`.cuh`）与 Metal（`.metal`）内核源码文件，运行时分别由 CuPy 和 MLX 即时编译，因此构建 wheel 无需 GPU 或 C/C++ 编译器。

预构建 wheel 和源码归档可从 [Releases 页面](https://github.com/ayakacxy/cat-surface-gpu/releases/latest)直接下载。

## 安装发布版 wheel

下载 wheel 后，在目标 Python 环境中安装：

```bash
python -m pip install ./cat_surface_gpu-0.5.0-py3-none-any.whl
```

基础 wheel 默认提供 CPU 支持。如需启用 GPU 加速，请同时安装 `cupy-cuda12x>=13`（NVIDIA CUDA 12）或 `mlx>=0.31`（Apple Silicon Metal），详见[安装说明](../README.zh-CN.md#install)。

## 准备环境

克隆仓库并创建虚拟环境：

```bash
git clone https://github.com/ayakacxy/cat-surface-gpu.git
cd cat-surface-gpu
python -m venv .venv
```

Linux / macOS：

```bash
source .venv/bin/activate
mkdir -p .work/build/{tmp,cache,dist}
export TMPDIR="$PWD/.work/build/tmp" TMP="$PWD/.work/build/tmp" TEMP="$PWD/.work/build/tmp"
export XDG_CACHE_HOME="$PWD/.work/build/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export CUPY_CACHE_DIR="$XDG_CACHE_HOME/cupy"
export CAT_SURFACE_CACHE_ROOT="$XDG_CACHE_HOME/cat-surface"
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
$buildDir = Join-Path (Get-Location) ".work/build"
New-Item -ItemType Directory -Force "$buildDir/tmp", "$buildDir/cache", "$buildDir/dist" | Out-Null
$env:TMPDIR = $env:TMP = $env:TEMP = "$buildDir/tmp"
$env:XDG_CACHE_HOME = "$buildDir/cache"
$env:PIP_CACHE_DIR = "$buildDir/cache/pip"
$env:NUMBA_CACHE_DIR = "$buildDir/cache/numba"
$env:CUPY_CACHE_DIR = "$buildDir/cache/cupy"
$env:CAT_SURFACE_CACHE_ROOT = "$buildDir/cache/cat-surface"
```

上述环境变量将临时文件、缓存和构建产物统一收纳至 `.work/build`。接着以可编辑模式安装项目与开发依赖：

```bash
python -m pip install -e ".[test]"
```

Linux/Windows 上使用 NVIDIA CUDA 可附加 `.[cuda]`；Apple Silicon macOS 可附加 `.[metal]`。

## 构建与校验软件包

以下命令适用于 Linux、macOS 和 Windows：

```bash
python -m build --outdir .work/build/dist
python scripts/verify_release.py --wheel .work/build/dist/cat_surface_gpu-0.5.0-py3-none-any.whl
```

构建产物包括平台无关的 `py3-none-any` wheel 和源码包（含测试、工具、文档与许可声明），平台相关的原生库由 NumPy、Numba、CuPy 和 MLX 各自提供。

验证命令行入口：

```bash
python -m pip install --force-reinstall --no-deps .work/build/dist/cat_surface_gpu-0.5.0-py3-none-any.whl
cat-surf2sphere-gpu --help
cat-surfwarp-gpu --help
```

## 运行代码检查与测试

```bash
python scripts/verify_release.py
python -m ruff check src tests tools scripts setup.py
python -m ruff format --check src tests tools scripts setup.py
python -m pytest -q --basetemp .work/build/pytest -o cache_dir=.work/build/cache/pytest
```

GPU 相关测试在具备对应硬件和后端时自动执行，否则跳过。GitHub Actions CI 在 Linux、Windows 和 macOS 上持续运行 CPU 测试、打包检查与命令行检查。

## 整理发行附件

将 [UPSTREAM.lock](../UPSTREAM.lock) 对应的 CAT-Surface 上游源码包放至 `.work/build/source/`，然后运行：

```bash
python scripts/build_release_artifacts.py \
  --upstream-archive .work/build/source/CAT-Surface-b0c2aa2395ea4957a331b9444fb54c7716b6572d.tar.gz \
  --dist .work/build/dist
```

脚本校验源码包哈希后会生成以下发行文件：

| 附件 | 说明 |
| --- | --- |
| `cat_surface_gpu-0.5.0-py3-none-any.whl` | 可安装的 Python wheel |
| `cat_surface_gpu-0.5.0.tar.gz` | 本项目源码归档 |
| `CAT-Surface-<commit>.tar.gz` | 固定版本的 CAT-Surface 参考源码 |
| `cat-surface-gpu-0.5.0.cdx.json` | CycloneDX 依赖清单 |
| `SHA256SUMS` | 以上四个附件的 SHA-256 校验文件 |

上游源码包随版本一并提供，以便源码查阅与 GPL 署名，详见[第三方声明](../THIRD_PARTY_NOTICES.zh-CN.md)。

[文档目录](README.zh-CN.md) · [项目首页](../README.zh-CN.md)
