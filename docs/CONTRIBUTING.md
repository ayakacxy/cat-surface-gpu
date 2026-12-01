# Contributing to CAT-Surface GPU

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

Bug reports, documentation improvements, and code contributions are welcome. For larger algorithm or API changes, open an issue first to align on design.

## Development setup

Use Python 3.11+ inside a virtual environment and install the package in editable mode with test tools:

```bash
python -m pip install -e ".[test]"
```

Add `cuda` (`-e ".[cuda,test]"`) for NVIDIA CUDA development or `metal` (`-e ".[metal,test]"`) for Apple Silicon Metal. See [Installation](../README.md#install) and [Building from source](BUILDING.md) for backend and cache setup.

## Guidelines

- Keep pull requests focused on a single topic.
- Update English and Simplified Chinese documentation together when user-facing behavior changes.
- Write new code comments and docstrings in Chinese; keep third-party license notices in their original language.
- Never commit patient data, credentials, local caches, or build artifacts. Preserve upstream attributions and license notices when adapting code.

For algorithm or solver changes, describe any impact on mesh indexing, precision, solver settings, or stopping criteria, and compare against the baseline on identical inputs. Report topology integrity and numerical differences; for performance changes, include hardware, timing scope, cache state, and repeated medians (see [Reproducibility](REPRODUCIBILITY.md)).

## Verification

For documentation-only changes, verify links, examples, and formatting. For code changes, run:

```bash
ruff check src tests tools scripts setup.py
ruff format --check src tests tools scripts setup.py
python -m pytest -q --basetemp .work/setup/tmp/pytest -o cache_dir=.work/setup/cache/pytest
```

Run backend-specific tests on the affected hardware when available, and note in the PR if any hardware-specific checks could not be run.

## Opening a pull request

Describe the motivation, behavior change, and verification performed, linking related issues and relevant numerical or performance results. The [pull request template](../.github/pull_request_template.md) provides a starting outline.
