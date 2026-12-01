# 参与贡献

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

欢迎提交问题反馈、文档改进和代码贡献。涉及较大算法或接口调整时，建议先发起 issue 讨论方案。

## 配置开发环境

请在 Python 3.11+ 虚拟环境中以可编辑模式安装项目和测试依赖：

```bash
python -m pip install -e ".[test]"
```

开发 CUDA 后端可使用 `.[cuda,test]`，开发 Apple Silicon Metal 后端可使用 `.[metal,test]`。后端依赖与本地缓存配置见[安装指南](../README.zh-CN.md#install)和[构建指南](BUILDING.zh-CN.md)。

## 提交规范

- 每个 Pull Request 聚焦单一主题。
- 涉及用户可见行为的变更时，请同步更新中英文文档。
- 新增代码注释与 docstring 使用中文，第三方许可声明保持原文。
- 切勿提交患者数据、密钥凭据、本地缓存或构建产物；改编上游代码时保留来源说明与许可声明。

如修改算法或求解器，请说明对网格索引、计算精度、求解器参数和停止条件的影响，并在相同输入下与基线对比，提供拓扑完整性、数值差异以及完整的硬件与计时条件（详见[复现指南](REPRODUCIBILITY.zh-CN.md)）。

## 本地校验

纯文档改动只需核查链接、命令示例与排版；代码改动请运行：

```bash
ruff check src tests tools scripts setup.py
ruff format --check src tests tools scripts setup.py
python -m pytest -q --basetemp .work/setup/tmp/pytest -o cache_dir=.work/setup/cache/pytest
```

涉及特定 GPU 后端的改动应在对应硬件上完成测试；如缺少相应硬件，请在 PR 说明中注明未执行的测试项。

## 发起 Pull Request

请在描述中说明改动背景、行为变化与验证方式，关联相关 issue 并附上必要的数值或性能结果，可参考 [Pull Request 模板](../.github/pull_request_template.md)。
