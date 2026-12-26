# Phase 10C | Browser-native neural inference

## Predeclared development check

Freeze before export. Compare unmodified CPU FP32 PyTorch, Python ONNX Runtime
CPU and Chrome extension WASM at batch one. Each model must match every
binary feature, legal bit, status and greedy action. Require maximum absolute
raw logit error ≤ 1e−4, maximum absolute probability error ≤ 1e−5, zero illegal
mass and zero illegal selections. Terminal rows must return −1 and all zeros.
Report ordered top-three agreement separately. Inspect every ranking mismatch
and flag legal top-two margins ≤ 2e−4, where two errors could reverse the order.

Use the first 20 distinct canonical puzzles per size by index from v1.0
validation only. Include empty, partial, penultimate, solved, dead-end and
relabeled examples plus crafted edge cases. Compare complete greedy traces
on the first two layouts per size and actor. No checkpoint selection or tuning.

Use one thread per runtime. For each actor and size time the first empty
board, then 10 warm-ups and 100 measurements on that same board. Record
median and P95. Target a warm forward median below 50 ms in every Chrome
case and offline startup in a disposable profile, including a reopened page.
A go decision concerns only neural decisions on structured observations.

## Decision

**Go for local structured-board neural inference. Keep the current production
agent.** Both actors passed the frozen limits in the unpacked extension.
Cold starts and the size of the WASM binary are the main costs. Reuse a
loaded session for decisions within one page. A neural ranking remains a
distribution over placements, with no guarantee of a solvable continuation.

At the time of this diagnostic, the Python backend ran the local game, screenshot decoding, OpenCV
localization, region and symbol reconstruction, production neural modes,
search and replay verification. See the [native agent](phase10f.md) for the subsequent browser integration. The [10B.1 focus limitation](phase10b.md#phase-10b1-focus-diagnosis)
still applies. No WebGPU, extra threads, training or benchmark selection.

## Reproduce on Windows

Start with this checkout's Python 3.14 environment, the existing dev requirements,
both original inference-v1 directories, v1.0 validation shards and the same
Chrome for Testing installation used in 10B. Run from the repository root.
Leave the game servers off for the offline check. The scripts write local
evidence under `experiments/phase10c/`. Preserve a prior run separately
before repeating. A changed PyTorch fixture is rejected.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
npm.cmd --prefix extension ci
.\.venv\Scripts\python.exe scripts/export_browser_models.py
.\.venv\Scripts\python.exe scripts/browser_fixtures.py
npm.cmd --prefix extension run build
.\.venv\Scripts\python.exe scripts/verify_browser_models.py
.\.venv\Scripts\python.exe scripts/report_browser_models.py
```

For a manual check, load `extension/dist` unpacked in a disposable profile,
open `chrome-extension://joeoecaplfjmgkmfpopjpfoeloelflhp/diagnostic.html`,
select an actor and a 4×4 through 8×8 example and run prediction. The page
shows the three highest ranked legal cells, action probabilities, forward
and total time. Display coordinates are one-based. IDs and tensor offsets
are zero-based. The interactive examples are constructed in the page.
The development corpus stays outside the bundle.

### Compatibility and packaging

Windows 11, Intel i7 (20 logical CPUs), CPU only. CPython 3.14.0 accepted
binary wheels without downgrades. Optional `browser-export` uses ONNX 1.24.0,
ONNX Script 0.7.2 (ONNX IR 1.2.0) and ORT 1.32.0. Existing torch 2.11.0+cu128
and NumPy 2.5.5 remained installed. Node 22.19.0, npm 10.9.3, Vite 7.3.8 and
onnxruntime-web 1.31.1 built the worker.

* [PyTorch export](https://docs.pytorch.org/docs/2.11/onnx.html) uses Dynamo,
  dynamic batch and shared side dimensions, opset 18 and embedded FP32 weights.
  The exporter disables optimization and strips debug metadata. No simplification,
  precision conversion or quantization. The ONNX checker and Python ORT ran
  each size with B=1 and 2. Inputs are B×10×N×N, outputs B×N² raw logits.
  Ten convolutions and nine grouped reshapes with InstanceNormalization retain
  the original GroupNorm behavior. Four residual blocks remain in the original forward.
* [ORT deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html) and
  [runtime flags](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)
  informed the WASM-only import, one thread and disabled Blob proxy. A dedicated
  module worker runs inference. No service-worker state, CDN, external modules,
  remote inference or dynamic script injection. The worker verifies the model
  byte count and SHA-256 against packaged metadata before session creation.
  Local checksums detect mismatches. Package trust comes from the original
  pinned exports and the local build.
* [Vite assets](https://vite.dev/guide/assets.html) supply the hashed WASM
  URL via `?url`. Vite resolves the worker from `import.meta.url` and bundles
  the matching runtime glue. Model paths remain stable under `/models/`.
  Vite development serving lacks the extension origin and MV3 policy. Only
  the production directory was measured. A build without the private exports
  still supports the existing panel. Diagnostics explain missing resources.
* The only [MV3 CSP](https://developer.chrome.com/docs/extensions/reference/manifest/content-security-policy)
  changes are `'wasm-unsafe-eval'` in script-src for compilation and `'self'`
  in connect-src for local asset requests. The changes apply to extension
  pages. No general unsafe-eval, new hosts, web-accessible resources, new
  permissions or changes to the ID, activeTab, capture flow or panel entry point.

### Identity and evidence

`Policy.load` pins both checksummed packages, including schema, config and
tensor identity, and restores only 301,889 actor parameters per model.
The exporter checks all initializers element by element, reloads both sources
and rechecks memory fingerprints. Separate pytest exports matched byte for byte.
The following are full ONNX SHA-256 digests.

| Actor | Bytes | SHA-256 |
|---|---:|---|
| V2-D | 1,230,164 | `da4ba983016a0dcb9322531e68e33f3494a9e4f0565d9088c92b79c0e664790f` |
| RL-P2 | 1,230,165 | `7d6c007f41d9d8b56091bfa2b7fe0c740bb96aa39670bbd7dea2505c4a6cd7f8` |

The generated files are under ignored `extension/public/models/`. Keep them
and the resulting build private. Re-export and rerun parity after changing the
actors, schema, runtime or bundler. `export_manifest.json` contains source
hashes, versions, graph signatures and operator counts. `fixtures.json` and
`cpu.json` hold references. `chrome.json` holds original browser outputs and
build hashes. `parity_results.json` and `per_state_comparison.csv` include
both comparisons, ordered actions, margins and discrepancies. Raw performance
samples remain in the CPU and Chrome files. See `performance.json`,
`offline_verification.json`, `bundle_sizes.json`, both PNGs and
`feasibility_decision.md` for the local evidence.

## Observations and parity

The fixture script reconstructs regions from checksummed v1.0 validation
edge channels and round-trips their geometry through the engine. It skips
the joint puzzle inventory and all test shards. For each of 100 canonical
layouts it uses seven deterministic observations, including a non-solution
prefix extended to a dead end, an irregular layout with renamed regions,
and prefixes of a Python solver completion. Ten additional row-stripe cases
exercise distant diagonals and opposite corners. The corpus contains 509 live
states (100 single choices), 100 solved and 101 dead ends. These are correlated
development checks. No random layout sampling or independent accuracy claim.

Only regions and queen IDs cross into the worker. The browser validates
nonnegative safe-integer labels and orthogonal connectivity, rejects conflicts
and emits contiguous binary Float32Array planes. Python ORT reuses PyTorch
preprocessing and postprocessing to isolate export error. Browser comparisons
include its independent board, schema, row-major tie handling and stable
legal softmax. Errors below are absolute over 26,980 cells per actor including
illegal logits. Each row matched all 710 greedy decisions and ordered top-three
lists, including shorter rankings.

| Runtime | Actor | Max logit | Mean logit | Max probability | Mean probability |
|---|---|---:|---:|---:|---:|
| Chrome WASM | V2-D | 1.3352e−5 | 1.7975e−6 | 8.1213e−7 | 7.6140e−9 |
| Chrome WASM | RL-P2 | 1.8120e−5 | 1.9905e−6 | 1.4302e−6 | 9.0359e−9 |
| Python ORT | V2-D | 1.0491e−5 | 1.3980e−6 | 5.6625e−7 | 6.1887e−9 |
| Python ORT | RL-P2 | 1.0491e−5 | 1.5464e−6 | 5.9605e−7 | 7.2044e−9 |

Chrome matched every feature (269,800 per actor), mask bit and status.
All 201 terminal rows per actor returned −1, empty rankings and zero mass.
All 509 live selections per actor were legal. Illegal mass was zero. Minimum
top-two margins were 0.000228524 for V2-D and 0.003872454 for RL-P2.
No margin crossed the near-tie threshold. No ranking disagreement needed
investigation. The two Chrome captures produced identical predictions.

All 20 greedy paths matched PyTorch exactly. V2-D solved eight and reached
two dead ends. RL-P2 solved seven and reached three dead ends. The optional
sampler uses a nonzero uint32 xorshift32 seed, shifts 13, 17 and 5, one
unsigned draw divided by 2³² per live decision, and row-major inverse CDF.
Terminal states consume no draw. Tests use seed 42. Distribution parity is
measured separately from RNG behavior. PyTorch multinomial sequences need
not match. Entropy uses natural logarithms.

## Offline run and timing

Playwright 1.66.1 controlled headless Chrome for Testing 143.0.7499.4 in
temporary profiles with network offline, HTTP(S) interception, a disabled
outbound route and DNS blocking. All three API ports were unavailable.
Chrome omitted worker URLs from resource timing, so the probe also recorded
worker fetches and timed the real WebAssembly instantiation calls. Observed
page and worker resources stayed on the extension origin. Sessions were reused,
released and loaded again. Both actors reproduced logits after closing and
reopening the page. A disposable build copy missing V2-D produced a clear error
and still loaded RL-P2. The local diagnostic requires no running Python.

Milliseconds below use the second full capture, which also measures imported
WASM memory. Each row starts with a fresh page and worker in the same browser.
Cold load includes model fetch, verification and session creation. WASM is
the nested streaming instantiation interval. Browser and OS caches can persist.
Forward measures session.run. Decision includes board encoding, tensor creation,
forward and legal postprocessing on a validated board. It excludes message
transfer and rendering. PyTorch CPU uses the same board with one thread.

| Actor | N | Cold | WASM | First forward | Warm median | Warm P95 | Decision median | Torch forward median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2-D | 4 | 1144.7 | 288.5 | 112.4 | 3.60 | 4.61 | 3.70 | 0.824 |
| V2-D | 5 | 833.1 | 391.6 | 14.8 | 6.20 | 14.73 | 6.30 | 1.031 |
| V2-D | 6 | 718.1 | 330.9 | 18.8 | 7.10 | 9.91 | 7.25 | 1.266 |
| V2-D | 7 | 774.3 | 324.3 | 34.6 | 8.90 | 10.51 | 9.10 | 1.504 |
| V2-D | 8 | 785.7 | 290.2 | 21.5 | 8.90 | 11.56 | 9.10 | 1.657 |
| RL-P2 | 4 | 832.8 | 308.5 | 11.6 | 4.95 | 14.61 | 5.20 | 0.823 |
| RL-P2 | 5 | 765.7 | 343.9 | 14.3 | 5.20 | 7.70 | 5.40 | 1.015 |
| RL-P2 | 6 | 747.4 | 311.9 | 17.7 | 7.40 | 10.21 | 7.50 | 1.188 |
| RL-P2 | 7 | 670.8 | 271.1 | 54.4 | 8.95 | 10.91 | 9.20 | 1.565 |
| RL-P2 | 8 | 770.5 | 284.9 | 19.6 | 8.80 | 9.50 | 9.00 | 1.660 |

The first complete run (`first_capture/`) observed 233.6–382.7 ms cold and
0.9–2.7 ms warm medians on the identical build. The source of timing variation
is unresolved. Both runs met the 50 ms objective. The second run's encoding
medians were 0.007–0.020 ms. Across groups of 100, median empty-board mask
time rounded to zero at the browser clock resolution. The means ranged
from 0.00031 to 0.00052 ms and P95 was approximately 0.001 ms per call.
These empty-board timings cannot establish partial-board latency.

The 14,848,852-byte SIMD WASM file dominates the 17,714,684-byte build
(6,228,938 bytes in memory with ZIP Deflate level 9). Worker linear memory
capacity stayed at 16 MiB at single-actor, two-actor and released samples.
CDP sampled about 3.9–8.7 MiB of used page JS heap. These snapshots do not
establish peak process memory, resident model size or long-term leak behavior.

## Regression checks

756 Python tests passed outside the live suite. All 18 live cases passed
across runs, including the separate vision check. The first combined run had
navigation timeouts and file access errors. The Windows account running that
check could not read the existing portable actors. Running under the account
with access passed all 17 Play tests and the Chrome 159 Lab check across
six solvers and five viewports. No artifact permissions were changed.
The native panel's separate Fast Solve smoke verified five placements
on a 5×5 board. This does not repeat the 10B.1 foreground study.

Both production builds, TypeScript and ESLint passed. All 18 extension tests
and 21 web tests passed. Vitest used `--maxWorkers=1 --pool=threads` after
a worker startup timeout. Ruff lint, formatting, pip check and Git whitespace
checks passed. The Python suite emitted existing Starlette and exporter
warnings, including the shared square dimension name. Both spatial dimensions
were verified at runtime for every supported size.
