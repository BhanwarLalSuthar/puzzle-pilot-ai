# Contributing to PuzzlePilot AI

The project is preparing an open-source core. The owner is still reviewing license and contribution terms. Discuss external code or assets with the owner before submission so their origin and terms can be reviewed. Follow the [contributor guide](AGENTS.md) for phase boundaries and repository conventions.

## Local development

Run commands from the repository root in PowerShell. Use Python 3.14 and Node.js 22.12+ within 22.x or 24+. The [Windows setup](docs/development-history.md#windows-installation) gives the virtual environment, pinned dependencies and optional CUDA workflow. Use the [local Play setup](docs/development-history.md#play-regional-queens-locally) for the loopback UI and backend. Use the [offline source build](README.md#build-from-source) to load the extension without Python or weights. The offline demo and local Play are the supported automation targets. Keep Playwright in tests and local verification for the Chrome extension.

## Changes and checks

Keep changes focused and explain decisions that affect engine rules, browser behavior or research validity. Use readable Python with type hints, meaningful docstrings and Ruff formatting. Preserve engine placement rules, revision checks, observable browser contracts and screenshot-only perception. Add automated tests for changed behavior.

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix web run lint
npm.cmd --prefix web run typecheck
npm.cmd --prefix web test
npm.cmd --prefix web run build
npm.cmd --prefix extension run lint
npm.cmd --prefix extension run typecheck
npm.cmd --prefix extension test
npm.cmd --prefix extension run build
```

Run the checks for affected components. Live browser tests are opt-in. For changes to Play or the extension, follow the [local browser checks](docs/phase8e.md) and [extension verification](docs/phase10g.md#build-and-package) as applicable. Report unavailable fixtures or checks with the change.

## Models and reproducibility

Use observable schema-1 inputs, separate legal masking and versioned artifacts. Establish a protocol before training. Record Python, NumPy and PyTorch seeds, exact commands, dependency versions, hardware/device, data provenance, canonical split identities and artifact hashes. Use development data to iterate. Keep consumed test puzzles and failures outside future training, tuning and selection. Preserve prior artifacts and write outputs to fresh ignored paths. Validate model changes with replay and export parity where applicable. Historical neural workflows require the owner's frozen assets and some experiment datasets, and feature changes may require an explicitly versioned schema. See the [model distribution review](docs/model-distribution.md) and [model card](docs/release/MODEL_CARD.md).

Keep local paths, screenshots with personal information, credentials and generated weights out of contributions. For a security issue, follow [SECURITY.md](SECURITY.md).
