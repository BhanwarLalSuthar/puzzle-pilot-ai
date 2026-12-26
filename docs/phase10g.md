# Phase 10G | Local Chrome release candidate

[Install](release/INSTALL.md) · [Privacy](release/PRIVACY.md) · [Model card](release/MODEL_CARD.md) · [Third-party notices](release/THIRD_PARTY_NOTICES.md)

The private archive is `release/PuzzlePilot-v1.0.0-rc.1.zip`. Chrome uses numeric manifest version `1.0.0.1` and displays `1.0.0-rc.1`. The extracted folder contains the Chrome extension, frozen models, WASM, PNG icons, documentation and SHA-256 inventory. End users load the inner `extension` directory in Chrome Developer mode. The project has made no external publication or submission.

## Supported environments

- The packaged offline demo runs in desktop Chrome, with a manifest minimum of Chrome 116. It has three original deterministic layouts per size, from 4×4 through 8×8. Play by hand, reset, cycle layouts or use any of the six solver modes.
- The separate React Play site remains compatible on HTTP loopback ports 5173–5175 and still requires the Python game backend. Python research, training and the website's AI Lab remain developer workflows.

The demo uses the shared React board, crown, palette and browser-native `Board` rules. The bundled inventory contains region layouts only. The agent controls a document by its Chrome context and run IDs, using a port to the packaged adapter. The same hit tests and revision checks apply to the demo and loopback Play. The worker still receives only screenshot pixels for recognition. See [the architecture](extension-architecture.md) and [Chrome's context API](https://developer.chrome.com/docs/extensions/reference/api/runtime#method-getContexts).

Keep the entire board visible and use normal page zoom as a starting point. A clipped board, overlay, color or style change, focus ring or ambiguous symbol can interrupt visual recognition. Neural policies can play themselves into a dead end. Hybrid search and the classical solver have execution budgets. A pause, worker loss or foreground interruption requires explicit resumption after reviewing the board.

## Build and package

From the repository root on Windows, use the existing development environment with ONNX installed. Install the extension and web lockfile dependencies. The developer build type-checks the shared React grid from `web/`. Put trusted `V2-D.onnx`, `RL-P2.onnx` and `metadata.json` in `extension/public/models/`. The pinned files are the existing Phase 10C outputs. For a fresh export, follow the [browser model export workflow](../README.md#export-the-models) using the trusted portable inference artifacts. Keep the original exports and their evidence intact.

```powershell
npm.cmd --prefix extension ci
npm.cmd --prefix web ci
.\.venv\Scripts\python.exe scripts/package_extension.py
```

`package_extension.py` stages a release build in a fresh directory. It validates the manifest and file allowlist, verifies bundled WASM against ONNX Runtime Web, checks both ONNX graphs and their pinned hashes, copies notices and writes the file inventory. It archives sorted paths with fixed ZIP member timestamps and permissions. Variable build facts are written to ignored evidence outside the ZIP. Use `--output release/repeat --evidence experiments/phase10g/repeat` for an independent build beside an existing candidate. The normal developer command `npm.cmd --prefix extension run build` still includes the internal diagnostic page.

On Windows the verification script requires Chrome for Testing, Playwright and a disposable Chrome window. Keep local Play and its backend stopped for this check. Set `--evidence experiments/phase10g/repeat` when recording subsequent trials so the original episodes stay available.

```powershell
.\.venv\Scripts\python.exe scripts/verify_release_extension.py
```

See the [release audit](release-readiness.md) for the two local archive paths, checkout settings and source verification.

## Evidence and distribution

The ignored `experiments/phase10g/` directory contains the release manifest, file inventory, permission review, independent-installation and offline records, smoke episodes, reproducibility check, historical integrity audit and actual Chrome screenshots. Browser verification uses a temporary extraction, a fresh profile and Chrome for Testing's unpacked-load flag. End users follow the equivalent **Load unpacked** steps in Chrome's interface. Browser instrumentation observes the demo, panel and worker requests and blocks network access in the monitored test paths.

### Packaged run

Chrome for Testing 143.0.7499.4 on Windows loaded the archive from an independent temporary extraction and verified 40 entries against `SHA256SUMS.txt`. A direct scripting probe on the demo tab was denied by Chrome. Loading the packaged adapter on its own page, granting capture from the toolbar, opening the real side panel and applying the shared vision pipeline all worked. The worker fetched both ONNX files and the bundled WASM from extension URLs and instantiated WASM once. The local web and API ports were closed. The monitored Chrome targets recorded zero unexpected requests.

All 15 demo layouts passed an independent uniqueness check. The release smoke used the first layout at each size and ran every mode once per layout. Each observed trajectory was replayed against the Python rule engine in the test harness. Browser execution had no game or inference server.

| Solver | Verified completions | Genuine policy dead ends |
| --- | ---: | ---: |
| Fast Solve | 5/5 | 0 |
| Supervised AI | 4/5 | 1 |
| Reinforcement AI | 4/5 | 1 |
| RL Exploration | 2/5 | 3 |
| AI + Search | 5/5 | 0 |
| RL + Search | 5/5 | 0 |
| Total | 25/30 | 5 |

Chrome captured 205 frames and visually verified 175 placements. The 30 attempts recorded zero recognition rejections, automation defects, runtime failures or focus interruptions. Chrome reported the focused window and active demo tab at all starts and ends. The Windows foreground PID did not match on any of those samples, so this check establishes Chrome focus only. The five neural dead ends remain in the record. This small smoke test covers integration and is separate from the historical research evaluations.

The separate control checks verified the panel's demo link, pause and fresh resume, Stop, Take Over, manual placement and removal, and explicit recovery after stopping the extension service worker. Removing V2-D or the WASM file in separate copies paused Supervised AI at revision zero. In each case an explicit switch to Fast Solve completed the board. Screenshots cover installation, runtime readiness, the demo, autonomous solving, completion and resource errors.

### Regression checks

The extracted extension also solved a 5×5 React Play board with AI + Search through the loopback game API. The live browser and vision suite passed 41 tests, and AI Lab passed six solver modes and five viewports. The first opt-in run selected a locally unavailable Chromium headless executable, and the first Lab run lacked access to the private Python actor exports. Both passed on retry with the installed Chrome channel under the account that could read the exports. These website checks are separate from the offline release run.

The extension passed 37 tests and the web frontend passed 21. Both production builds, extension and web TypeScript and ESLint, Ruff lint and format, `pip check` and Git whitespace checks passed. The default Python suite passed 756 tests with 18 opt-in skips.

### Integrity and size

Three fresh builds on this machine produced the same SHA-256, `488dffd236ae98dbc4033893678705145ca4860e30f90ba3e36e407a99bd594a`. Each ZIP was **6,309,345 bytes** and contained **18,143,535 uncompressed bytes** across 41 files. Evidence records build timings, runtime and build versions, working-tree status and the complete file inventory. Both actors' SHA-256 digests, ONNX graphs and source tensor identities matched the frozen exports. All 6,566 pre-existing historical files covered by the integrity inventory matched their recorded hashes.

Before external distribution, the owner must decide the project and model license, review rights and attribution for the exact payload, and choose a delivery and update process. Any later Store submission would require its own developer account, packaging, disclosures and review. Phase 10G ships the private unpacked candidate only.
