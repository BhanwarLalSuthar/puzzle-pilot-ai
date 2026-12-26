# Private release readiness

## Candidate identity

The canonical local archive is `release/PuzzlePilot-v1.0.0-rc.1.zip`.
The historical `release/first-build/PuzzlePilot-v1.0.0-rc.1.zip` is byte-identical.
Both are ignored and were preserved. No release has been published.

| Field | Verified value |
| --- | --- |
| ZIP SHA-256 | `488dffd236ae98dbc4033893678705145ca4860e30f90ba3e36e407a99bd594a` |
| Size | 6,309,345 compressed bytes, 18,143,535 extracted bytes |
| Inventory | 40 verified SHA-256 entries plus `SHA256SUMS.txt` |
| [Chrome manifest](../extension/public/manifest.json) | `version_name` 1.0.0-rc.1, numeric `version` 1.0.0.1, Chrome 116 minimum |
| Models | [Exact packaged manifest](release/model_manifest.json) with FP32 ONNX and tensor hashes |

Use `Get-FileHash .\release\PuzzlePilot-v1.0.0-rc.1.zip -Algorithm SHA256` in PowerShell.
The two private npm projects use their own `0.1.0` versions. The
[packager](../scripts/package_extension.py) takes the release name from the Chrome manifest.

## Source audit

At audit time `main` and the locally recorded `origin/main` pointed to `1838401`.
The original release evidence records `293578e` plus working changes. The next
commit includes those implementation and documentation paths, including the
worker rename, demo, guides, notices and verification scripts. The editor settings
were unrelated. No missing implementation was identified.

A source-only Git archive of `1838401` on Windows with Node 22.19.0 and npm
10.9.3 installed both lockfiles from the local npm cache. Both developer builds
passed, along with 37 extension and 21 web tests. The extension build included
the demo and WASM without a models directory. No new browser trials were run.
See the [recorded installation and offline checks](phase10g.md#packaged-run).

Windows automatic CRLF conversion changed `pilot.svg` and introduced an extra
blank line during Vite processing of `demo.html` and `panel.html`. The scoped
[Git attributes](../.gitattributes) preserve LF for these inputs, release guides
and notices, and the original CRLF for the copied Chrome manifest.
With those checkout rules applied, the release build matched all 21 non-model
extension files byte for byte. Adding the three verified local model files to a
temporary copy and using the packaging helpers reproduced the exact ZIP digest
in memory. This verifies the local toolchain. Other platforms and compressor
versions have not been checked.

## What a clone provides

| Workflow | Requirements beyond tracked source |
| --- | --- |
| [Offline demo and Fast Solve](../README.md#build-from-source) | Node and npm for the build, desktop Chrome to load the result |
| [React Play and classical AI Lab](development-history.md#play-regional-queens-locally) | Python 3.14 environment, web dependencies and loopback game API |
| Neural extension modes | Trusted `V2-D.onnx`, `RL-P2.onnx` and `metadata.json` under `extension/public/models/` before building |
| [Fresh ONNX export](../README.md#export-the-models) or neural Lab | Owner-supplied inference-v1 packages. Export also needs the pinned ONNX tooling. |
| [Private packaging](phase10g.md#build-and-package) | Git checkout, both lockfiles installed, Python with ONNX and verified browser models |
| [End-user installation](release/INSTALL.md) | Owner-provided ZIP and desktop Chrome only |

Each inference-v1 directory contains `checksums.json`, `feature_schema.json`,
`model.pt`, `model_card.md` and `model_config.json`. The exporter writes
`experiments/phase10c/export_manifest.json` as well as the browser assets.
Keep prior exports and evidence separate. For a repeat package, use fresh
`--output` and `--evidence` paths as described in the packaging guide.

Datasets, training checkpoints, raw captures, generated dashboards and benchmark
inventories are local. A clone cannot reproduce the trained binary payload or
regenerate those reports unaided. The tracked exclusion list protects consumed
puzzles. The small model manifest lets readers verify supplied assets without
checking in weights. The [development history](development-history.md) preserves
the older commands and results. The [roadmap](roadmap.md) tracks status.

## README media

- [Agent preview](assets/agent.gif) comes from `experiments/phase10f/demo/native-agent.webm`.
  FFmpeg trimmed the setup, cropped empty margins and encoded the local Play run
  at 5 fps with a generated palette. The final frame pauses before looping.
- [Offline panel](assets/offline-panel.png) is the original `experiments/phase10g/screenshots/autonomous-solving.png`.
- [AI Lab](assets/ai-lab.png) is the original `experiments/phase10g/lab-retry/screenshots/probability-overlay.png`.
  This is a website replay, separate from the extension demo.

## Distribution decisions

Phase 11B documents the [proposed open-core boundary](open-core-strategy.md),
[license and publication audit](license-audit.md), and [model distribution review](model-distribution.md).
The [draft release notes](releases/v1.0.0-rc.1.md) record the Phase 11B verification of the canonical archive.

The owner still needs to choose licensing terms for the code, artwork and weights,
review dataset and model rights and [third-party obligations](release/THIRD_PARTY_NOTICES.md),
and choose a delivery and update process. Public access to the verified binaries
or portable inference packages remains unresolved. Store distribution would
also require its own submission and review. The [privacy guide](release/PRIVACY.md)
describes what the private candidate captures and retains.
