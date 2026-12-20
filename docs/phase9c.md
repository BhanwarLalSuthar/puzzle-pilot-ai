# Phase 9C | Screenshot-to-solution

The same offline service powers the Python library, the CLI, and the local
[vision API](vision-api.md). Pass a PNG or JPEG of one complete, upright Play
board. The service uses the frozen geometry and recognition code, checks the
recognized queens with the engine, and solves from that position. It replays a
proposed completion on an independent copy before exposing placements and
pixel centers. This verifies the recognized puzzle. Whether the recognized
position matches the screenshot remains a separate question.

```python
from pathlib import Path

from puzzle_pilot.vision.solution import Overlay, SolveOptions, solve_image

result = solve_image(
    Path("puzzle.png").read_bytes(),
    "classical",
    SolveOptions(overlay=Overlay.SOLUTION),
)
if result.verification_status == "VERIFIED":
    Path("solution.png").write_bytes(result.annotation_png)
```

The default classical mode needs no model files. Neural modes use the exact
Phase 8C V2-D or RL-P2 actor and the existing Phase 7H.2 search profile. Partial
and completed boards retain their existing queens. A note is separate from
queen occupancy. Live policy failure and exhausted search have distinct
statuses. A rejected image can produce a diagnostic overlay, and a solution
overlay requires successful replay.

## CPU integration benchmark

Chrome 159 captured 10 canonically distinct fresh layouts per size from 4×4
through 8×8, with an empty and half-filled view for each. The paired set
contains 50 layouts and 100 PNGs. The collector used both themes, six
viewports, DPR 1, 1.25, 1.5 and 2, and zoom 90%, 100% and 105%. The schedule
rotates these settings across captures.
Prior canonical IDs were used as exclusions. The collector staged positions
through keyboard interactions on the loopback app. Production inference read
only the encoded image and solver options.

All six modes used all 100 screenshots. The sampled policy seed was 930000
plus the positive capture index. Scoring followed each inference result.
Rendered board labels supplied exact oriented regions, queens and notes, and
an independent permutation oracle checked the final coordinates. Placement
centers were checked against browser cell rectangles.

| Solver | Verified / attempted | Failure |
| --- | ---: | --- |
| Classical | 100/100 | 0 |
| Supervised greedy | 85/100 | 15 neural dead ends |
| RL greedy | 84/100 | 16 neural dead ends |
| RL sampled | 87/100 | 13 neural dead ends |
| Supervised hybrid | 100/100 | 0 |
| RL hybrid | 100/100 | 0 |

Recognition accepted and exactly reconstructed 100/100 primary screenshots,
including existing queens and notes. All 556 verified completions matched
ground truth, preserved the visible queens and produced placement centers
inside their reference cells. No primary capture was incorrectly accepted.

## Measured latency

Milliseconds per attempt on the Intel i7 laptop with one OpenCV thread and
CPU inference. Total latency includes first-use model loading, replay and PNG
encoding where produced. Stage columns show medians for stages that ran.
Hybrid neural time is included in search time. Host load was uncontrolled.

| Solver | Total median | Total P95 | Decode median | Recognition median | Inference median | Search median | Annotation median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical | 89.88 | 274.31 | 20.61 | 39.29 | — | 2.95 | 19.44 |
| Supervised greedy | 92.27 | 297.47 | 19.38 | 38.76 | 10.38 | — | 15.62 |
| RL greedy | 85.64 | 263.69 | 18.87 | 36.96 | 8.90 | — | 15.92 |
| RL sampled | 92.02 | 239.19 | 16.76 | 35.05 | 9.86 | — | 16.65 |
| Supervised hybrid | 99.40 | 283.19 | 17.34 | 36.64 | 10.82 | 15.04 | 19.59 |
| RL hybrid | 96.53 | 222.77 | 21.89 | 36.89 | 10.19 | 14.77 | 17.82 |

The benchmark process peaked at 590.47 MiB of Windows working set. This
includes the Python interpreter, both resident actors, decoding, scoring and
the collected result records. During a held upload, a second upload returned
503, the original finished with 200, Play creation returned 201, and the health
request took 5.93 ms in the final local HTTP check.

## Rejections and perturbations

Four negative images were rejected. The two-board screenshot returned
multiple candidates, the cropped image returned incomplete geometry, the
blank image returned board not found, and the foreign mark returned symbol
uncertain. The five solved fixtures verified with no remaining placement.
The five immediate dead ends returned `OBSERVABLE_DEAD_END`. On five legal
but unsolvable partial states, classical and both hybrid modes each returned
`PROVEN_UNSOLVABLE`, while the three live policies each returned
`NEURAL_DEAD_END`. Budget and restricted-search outcomes are exercised in
automated tests.

The perturbation check used 15 empty images drawn from the primary development
captures, three per size. The accepted images in this table matched the
reference reconstruction. All seven rejections returned board not found.

| Variant | Exact / attempted | Incorrect accepts |
| --- | ---: | ---: |
| JPEG quality 90 | 14/15 | 0 |
| JPEG quality 78 | 12/15 | 0 |
| Resize to 90% | 14/15 | 0 |
| Resize to 80% | 13/15 | 0 |

Unmodified viewport PNGs are the supported baseline. These local results
cover a small set of Chrome renderings and four negative fixtures. They
provide no guarantee for other layouts, browser rendering paths or heavy
resampling. Phase 9B recognition thresholds, templates and evaluation
evidence were preserved.

## Evidence and reproduction

`experiments/phase9c/` contains `protocol.json`, `capture_manifest.json`,
`benchmark.json`, `predictions.json`, `per_image_results.csv`, `summary.json`,
`verification.json` and `failure_analysis.json`. The `annotated_solutions/`
gallery contains a verified example for each size and solver, plus recognition
debug overlays. The `captures/` directory holds the development pictures.
The upload API keeps incoming screenshots in memory.

To reproduce the local run, install the vision extra and restore both verified
exports. Start the local app on the standard ports and run these from the
repository root. Use a separate workspace to preserve the collected evidence.

```powershell
Get-FileHash artifacts/*/* | ConvertTo-Json | Out-File -Encoding utf8 logs/phase9c-models-before.json
.\.venv\Scripts\python.exe scripts/capture_phase9c.py --url http://127.0.0.1:5173
.\.venv\Scripts\python.exe scripts/benchmark_phase9c.py
.\.venv\Scripts\python.exe scripts/verify_phase9c.py --api http://127.0.0.1:8000
```

The API test sends real loopback uploads and checks CLI/library/API parity on
classical and seeded sampling. It also runs an API instance with an empty
temporary export root and verifies classical solving from a source-only copy.
Vision templates and the search profile are included in source. Classical
runtime needs no ignored experimental inputs. All ten original export files
matched the pre-run hashes and both loaded actors matched their original tensor
fingerprints.

## Test results

Pytest passed 749 tests with 18 opt-in browser tests skipped in the default
run. Seven focused live check cases passed in Chrome, covering pixel geometry
and browser safeguards. The AI Lab smoke check verified all six solver
selections and five viewports, including the return to Play. The remaining
browser cases exercise autonomous placement and were excluded for this phase.
Both hybrid modes also verified a CUDA solution through the live API.

All 21 frontend tests passed with the Vite runner config loader. ESLint,
TypeScript, the production build, Ruff lint and format, pip consistency, and
Git whitespace checks passed.
