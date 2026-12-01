# Security Policy

[English](SECURITY.md) · [简体中文](SECURITY.zh-CN.md)

## Supported versions

Security fixes are applied to the latest stable release. Please verify against the newest release before reporting an issue.

## Reporting a vulnerability

Please report security issues privately through [GitHub private vulnerability reporting](https://github.com/ayakacxy/cat-surface-gpu/security/advisories/new) rather than opening a public issue.

Include the affected version, environment details, reproduction steps, and potential impact. Use synthetic inputs and strip credentials or personal data from logs. Maintainers will review the report and coordinate remediation and disclosure.

## Data handling

CAT-Surface GPU processes all surface files locally and performs no telemetry or network uploads. GIFTI files are handled by `nibabel`, and numerical computation runs locally on NumPy/Numba, CuPy, or MLX.
