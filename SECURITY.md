# Security Policy

## Supported Versions

This project is in active pre-1.0 development. Security fixes are applied to
the latest release on the `main` branch only.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead:

1. Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability)
   feature on this repository ("Security" tab → "Report a vulnerability"), or
2. Email the maintainers directly with a description of the issue, steps to
   reproduce, and potential impact.

You should expect an initial response within 5 business days. We'll work with
you to understand and validate the issue, and to agree on a disclosure
timeline once a fix is available.

## Scope Notes

This is a research/benchmarking tool, not a hardened production service.
Things worth flagging as security issues include (non-exhaustive):

- Arbitrary code execution via config/YAML loading (e.g. unsafe YAML
  deserialization)
- Path traversal in artifact save/load (`Index.save` / `Index.load`,
  reporting/export paths)
- Injection risks in the FastAPI service (`api/app.py`, `api/service.py`)
- Dependency vulnerabilities in pinned/minimum versions in `pyproject.toml`

Things generally **out of scope**: the accuracy of retrieval/ranking results,
or performance regressions — please file those as regular issues.
