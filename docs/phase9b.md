# Phase 9B | Pixel-only Play state recognition

A single complete, upright Play viewport can be converted into an independent
engine board. The [CLI](development-history.md#recognize-a-saved-play-state) needs the
optional OpenCV installation. A local example using the development corpus is

```powershell
.\.venv\Scripts\python.exe scripts/recognize_board.py --image datasets/vision/phase9a/development/play-4-00-notes.png
```

The JSON includes zero-based positions, masks, rejection reasons, stage
timings, per-cell evidence and every orthogonal edge. The annotation adds
a header above the original image. Geometry in JSON uses the original pixels.
To use an already decoded uint8 BGR array in Python, call

```python
from puzzle_pilot.vision.recognition import Outcome, recognize

observation = recognize(pixels)
if observation.status == Outcome.RECOGNIZED:
    board = observation.to_board()
    notes = observation.notes
```

## Evidence and rejection

1. The unchanged [Phase 9A detector](phase9a.md) supplies one grid of
   fractional cell bounds or rejects. The observation retains that exact
   detection, including competing pitches or a multiple-board reason.
2. Round only the crop edges and resample each cell to 48×48 with area
   interpolation. Within the central 32×32, select the 70th luminance
   percentile to avoid the dark crown. Estimate the background by the median
   BGR of pixels within four levels of that value. A plain whole-cell mean
   would include symbols, focus, separators and rounded corners.
3. Segment ink below 62% of the local level. The central 28×28 window limits
   contamination from keyboard focus. Empty requires no ink and no luminance
   deviation above 32. A background below 105 or an unexpected shape
   produces an unknown. For symbols, require central occupancy, normalized
   ink area and normalized cross-correlation against the corresponding
   binary mask, allowing two pixels of shift. Crowns require area 10.5–19%
   of a full tile and score at least 0.80. X marks require 0.8–3.2% and 0.72.
   These scores describe shape agreement and have no probability calibration.
   The two 28×28 masks in `symbols.py` were extracted from the development
   PNG above, at (0,1) and (2,0). The file includes the digest and extraction
   recipe. No model was trained.
4. Measure each shared edge once over the middle 52% of its length. Record
   Lab distance, depth of the luminance trough, relative dark width and
   fraction of scanlines with dark ink. A continuous dark separator
   (at least 88% support below 41% of the dimmer background) takes precedence
   even for similar colors. An ordinary line needs at most 12% dark support,
   Lab distance at most 39 and contrast from 8% to below 59%. Everything
   between these regimes is uncertain. The Lab calculation rescales OpenCV
   L to 0–100. Colors carry no fixed IDs. The tolerance accommodates hover
   lightening and active shading.
5. The initial narrow window rejected 13/440 development positives. A
   fractional grid inset displaced a faint line outside the expected strip.
   For example, on `play-7-16-notes` the first divider's shadow extended
   three pixels left of the rounded prediction. With no dark support and
   insufficient contrast, extend the ordinary-line check from 1.8% of pitch
   (minimum two pixels each way) to 5.5% (minimum four). Restrict dark
   separator detection to the narrow strip to avoid focus rings.
6. Flood ordinary edges in first-encounter order and reject a cut inside
   any component. `PuzzleBoard` validates the region count and connectivity.
   Place recognized queens in row-major order with the engine and reject
   conflicts. No step repairs a partition by forcing N groups. No solver
   participates in recognition. Legal wrong turns and dead ends are valid.
   Diagnostic data on a rejection must never authorize an action.

## Corpus and isolation

The ignored `datasets/vision/phase9b/{development,evaluation}/manifest.json`
files hold versioned annotations. Each positive records the displayed region,
queen and mark matrices, status, state, fingerprint, image digest, size, theme,
viewport, density, zoom, scroll, frame and cell geometry. Each image resolves
by source, split and ID. Negatives carry scene labels and available geometry.
No ground-truth board is scored on a negative.

| Browser inventory | Development | Evaluation |
|---|---:|---:|
| Canonical positive layouts | 100 | 50 |
| Positive screenshots | 440 | 300 |
| Each size from 4 through 8 | 88 | 60 |
| Each theme | 220 | 150 |
| Empty, half, mixed marks, near complete, each | 100 | 50 |
| One wrong queen, dead end, each | 20 | 50 |
| Confirmed focus / hover / active, overlapping | 80 / 60 / 20 | 200 / 150 / 50 |
| Negative cases | 48 | 24 |

The 80 previous development layouts retain their four original PNGs.
The collector reopened the seeds, required matching canonical identities
and replayed the original deterministic staging sequence through keyboard
controls to record DOM sidecars. These are reconstructed annotations.
It also reused 48 development negatives. The other 20 development layouts
and all 50 evaluation layouts have six fresh screenshots each. No layout
or size quota was missed. Play has transient focus and pressed styling.
Space held during the final capture supplies the active appearance.
There is no separate persistent selected-cell state in Play.

For each size N and slot k (16–19 development, 20–29 evaluation), try
`9600000 + 10000*N + 100*k` and advance on canonical collision. The
exclusion list includes the application's consumed benchmark identities,
all prior vision groups including board-bearing negatives, and all earlier
new groups. Only fingerprint tokens were extracted from the Phase 9A
evaluation manifest. Historical solution labels stayed closed. All views
of a canonical layout stay together. PNG hashes must be unique. A pending
request originally duplicated an older loading screen, so the new pending
fixtures use a distinct viewport. No selection depends on detection.

A solver on the rendered empty layout determines a staging sequence only.
The single wrong queen lies outside the unique completion. First-legal
continuations lead to an engine-confirmed dead end. Independent idle DOM
observations supply the annotations. Playwright captured installed Chrome
with reduced motion on loopback, using the original app. Screens at phone
widths emulate layout in desktop Chrome. Density is fixed within a group
and some appearance factors are correlated. The six negative families
in evaluation are bottom crops, help dialogs, two comparison boards,
pending loads, blank documents and unrelated local calendars. Development
uses service outages in place of blank pages.

## Reproduction and review

The original commands below document the workflow with the local launcher
on web port 5183 and API port 8010. Preserve the sealed manifests, predictions
and reports. Use fresh groups for another independent study.

```powershell
.\.venv\Scripts\python.exe -u scripts/collect_recognition.py --url http://127.0.0.1:5183
.\.venv\Scripts\python.exe scripts/recognition_fixtures.py
.\.venv\Scripts\python.exe -u scripts/evaluate_recognition.py development
.\.venv\Scripts\python.exe scripts/evaluate_recognition.py freeze
.\.venv\Scripts\python.exe scripts/evaluate_recognition.py evaluation
.\.venv\Scripts\python.exe scripts/review_recognition.py
```

The collector resumes per-group receipts before sealing. The protocol binds
both manifests through content hashes, the development metrics, settings,
sources including templates, scoring, rejection rules and targets. The
evaluation command verifies them and exclusively creates a start receipt
before parsing evaluation annotations. Image hashes are checked on decode.
Predictions are saved before scoring in each pass. The primary call takes
only pixels and configuration. The separate reference pass builds geometry
from DOM rectangles in the evaluator and calls the downstream stages directly.
It has no negative cases. There is no reference override in the public API.

The primary metric requires acceptance, correct grid size and all three
matrices exactly right. Normalize region labels by first occurrence in the
displayed orientation. Rejections count as misses in unconditional metrics.
Conditional metrics include accepted positives only. The confusion matrix
uses truth rows, prediction columns and a missing column. Each missed board
contributes every true cell and divider to the appropriate recall denominator.
Precision and recall pool counts before division. Empty accuracy is recall
on true empty cells. Empty denominators give null.

## Measured results

Protocol SHA-256 was
`f5caddcc5624f60d2574d7c44eb4c30395b021c2f5b077a03c0e8a9195d56799`.
The evaluation split is consumed. Both passes accepted every supported
positive, so the conditional and unconditional results coincide.

| Metric | Development pixels | Evaluation pixels | Evaluation reference |
|---|---:|---:|---:|
| Localization accepted | 440/440 | 300/300 | Supplied |
| Exact complete board and correct acceptance | 440/440 | 300/300 | 300/300 |
| Exact region, queen and note matrices, each | 440/440 | 300/300 | 300/300 |
| Incorrect accepted positives | 0/440 | 0/300 | 0/300 |
| Rejected positives | 0/440 | 0/300 | 0/300 |
| Negative false accepts | 0/48 | 0/24 | N/A |
| Boundary precision and recall, each | 9,454/9,454 | 6,228/6,228 | 6,228/6,228 |
| Queen precision and recall, each | 1,161/1,161 | 777/777 | 777/777 |
| Note precision and recall, each | 320/320 | 160/160 | 160/160 |
| Empty accuracy | 15,239/15,239 | 10,463/10,463 | 10,463/10,463 |
| Positive CPU median / P95, ms | 72.28 / 149.51 | 51.49 / 104.24 | 23.37 / 45.31 |

Queen and note F1 were both 1.000. All 11,400 evaluation cells were on the
confusion matrix diagonal. The development reference diagnostic also got
440/440 boards right. Both evaluation passes preserved the 50 single
wrong turns and 50 dead ends. All 24 evaluation negatives were rejected,
including four incomplete frames, four ambiguous multi-board views and
16 with no detected board. No supported failures required retrospective
diagnosis. All engineering targets passed on this sample.

| Evaluation grouping | Complete boards, both passes |
|---|---:|
| Each of 4×4, 5×5, 6×6, 7×7, 8×8 | 60/60 |
| Each of light and dark | 150/150 |
| Each state in the six-view sequence | 50/50 |
| Each of 1440×900, 1366×768, 1024×768, 768×1024, 390×844, 360×800 | 50/50 |
| DPR 1 and 1.25, each | 78/78 |
| DPR 1.5 and 2, each | 72/72 |
| Zoom 90%, 100%, 105%, each | 100/100 |

On the Windows 11 Intel i7 host with 16 GB RAM, the entire 324-image
pixel pass had median 50.70 ms and P95 102.02 ms. Timing uses one OpenCV
thread, OpenCL disabled, no warm-up and wall time around inference only.
Image decoding, scoring and writing are outside the interval. Host load
varied. A separate cold CLI invocation took 374.90 ms inside recognition.
The median target does not bound startup latency. Peak evaluator working
set was 101.87 MiB in evaluation and 105.48 MiB in development, including
Python, image buffers, both passes and scoring. These peaks measure the
process as a whole. No GPU or learned policy is required for recognition.

### Separate synthetic checks

The exploratory suite used one mixed development view per size, slot 16.
The brightness transform (0.94 times intensity plus 12) retained 5/5 exact
boards. JPEG quality 78 retained 4/5 and resizing to 76% retained 3/5.
The JPEG miss and one resize had no board detected. The remaining resize
had uncertain geometry. There were no incorrect accepts. Excessive blur,
low contrast, a partially covered crown and an interrupted divider were
each rejected 5/5 times. The interrupted dividers have per-edge diagnostics.

Independent OpenCV drawings with stepped connected regions, alternative
palettes including near-identical colors, two- and four-pixel dividers,
polygon crowns and pen-stroke marks yielded 10/10 exact states. These
illustrations exercise constructed variations of the local visual language.
They provide little evidence about different artwork or other renderers.

### Artifacts and checks

Open `experiments/phase9b/visual_review.html` for 38 paired examples.
The original images are linked beside saved predictions rendered under
`annotated_examples/`. The same report directory holds `dataset_summary.json`,
`recognition_config.json`, `protocol.json`, both split metrics, four prediction
logs, `per_image_results.csv`, `confusion_matrix.json`, `failure_analysis.json`
and `synthetic_metrics.json`. The CSV has 1,552 image/pass records.
Breakdowns and all denominators are in the split metrics. The gallery
uses recorded decisions only.

The default Python suite passed 734 tests and skipped 18 opt-in cases.
All 18 passed separately in Chrome. Run them against the local launcher with

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_browser_live.py tests/test_vision.py -m browser --live-browser --browser-url http://127.0.0.1:5183
```

ESLint, TypeScript, Vite build, Ruff lint and format, environment checks,
pip consistency and Git whitespace checks passed. All 21 frontend tests
passed on rerun with the original timeout after one playback test timed
out during concurrent checks. Vitest and Vite used `--configLoader runner`.
The SHA-256 inventory matched all 3,032 pre-existing files under datasets,
artifacts, checkpoints and experiments. Both restored CPU tensor fingerprints
and export manifests matched the [Phase 8E pins](phase8e.md).

## Scope and future integration

A future extension would need a stable uncropped viewport, an explicit
mapping from screenshot pixels to CSS coordinates for that capture, and
freshness checks after scroll, navigation, resizing or board changes.
Require a unique recognized frame and revalidate the observed state before
use. Recapture on uncertainty. An occluder that perfectly imitates an empty
background can erase information from a single frame. A locally valid state
cannot prove image freshness, site identity or solvability. No external site,
extension, live action loop or screenshot solver was implemented.
