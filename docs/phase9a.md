# Phase 9A | Screenshot localization and grid geometry

The detector supports **one unobstructed, upright Play board** in a local
PuzzlePilot viewport screenshot. A successful result gives the frame, size,
cell rectangles and centers in screenshot pixels. This phase stops at geometry.
It neither identifies pieces or regions nor drives browser actions.

## Use a saved screenshot

Follow the [Windows setup](development-history.md#windows-installation) and
[vision instructions](development-history.md#detect-a-play-board-in-a-screenshot).
The standalone example below uses a development capture from this run.

```powershell
.\.venv\Scripts\python.exe scripts/detect_board.py datasets/vision/phase9a/development/play-4-00-empty.png
```

The command writes `play-4-00-empty-geometry.json` and a PNG in
`experiments/phase9a/standalone/`. Use `--output` to select another directory.
The JSON status determines whether any coordinates are usable. The strip
above the annotated image is extra display space. JSON coordinates always
refer to the original screenshot.

The optional `vision` dependency uses opencv-python 5.0.0.93. The local
cache had a matching cp37-abi3 Windows x64 wheel and no headless wheel.
Its SHA-256 matched the cached index. The offline installation used
`pip install --no-index --no-deps` with that wheel. No second OpenCV package
or NumPy upgrade was needed. The detector uses only CPU operations.

## Corpus and independence

The collector used installed Chrome 159.0.8154.58, Playwright 1.66.1,
Python 3.14.0, NumPy 2.5.5 and the existing loopback app on Windows 11.
The application generated seeded puzzles with its standard canonical test
exclusions. The collector took the first unused fingerprint for each slot
and kept all four views together. It read no historical solution labels.

For each size N from 4 through 8, slots k = 0 through 19 start at seed
`9100000 + 10000*N + 100*k`, advancing by one on canonical collision.
Slots 0–15 are development and 16–19 are evaluation. A deterministic solver
on a fresh copy of the observed layout supplied the sequence for staging
partial boards through ordinary DOM controls. The collector checked revisions.
The solver and browser controls never run in screenshot inference.

| Positive views | Development | Evaluation |
|---|---:|---:|
| Canonical layouts | 80 | 20 |
| Screenshots | 320 | 80 |
| Each size | 64 | 16 |
| Each theme | 160 | 40 |
| Each state | 80 | 20 |
| Each device scale | 80 | 20 |

Every layout has an empty view, a half-filled view rounded down, that position
with player marks, and an unmarked position one placement from completion.
A deterministic rotation varies theme, viewport, root zoom (90%, 100%, 105%)
and requested scroll. Actual vertical scroll ranged from 0 to 64 CSS pixels.
Viewport changes and zoom displace the board through ordinary page layout.
No app code, board styling or visual markers were added. Density is fixed
per layout at 1, 1.25, 1.5 or 2. The design balances marginal counts.
It does not cover the full cross product. For example, density and viewport
choices are correlated. Narrow views emulate desktop Chrome at phone widths.

The six negative families have ten examples each, eight development and two
evaluation. They use a failed puzzle request, a pending request, bottom crops
of Play, the native help dialog, two visible AI Lab comparison boards on a
seeded local layout, and a locally rendered timetable. Cropping retains the
original top-left origin. The Lab request changes only the generation seed
and fixes the ordinary six-cell side length. Each comparison uses one layout
in both lanes. The 30 board-bearing negative layouts are disjoint from one
another and from the 100 positive layouts. No PNG digest repeats.

`datasets/vision/phase9a/{development,evaluation}/manifest.json` records image
and viewport dimensions, device density, coordinate scales, zoom, scroll,
state, theme, seed and canonical fingerprint where applicable. Each board
has a separate outer rectangle, cell rectangles and centers measured from
the DOM. No board means an empty list. Per-group JSON receipts support
interrupted collection. Manifest hashes are in the dataset summary and
each manifest pins its PNGs. Both data and reports are ignored by Git.
Live timer text and browser rasterization can vary across recaptures.

## Pixel pipeline

`puzzle_pilot.vision.detect(pixels, settings)` takes a uint8 grayscale or
BGR array. It has no file, DOM, identity, scale, target-size or label inputs.
The standalone script decodes files. The evaluation script passes only
decoded pixels, saves each prediction, then scores it.

1. Convert BGR to luminance. Extract external contours at intensity 90
   and a second level four units above the first histogram bin occupying
   more than 0.2% of the image, capped at 120. This separates dark outlines
   from both light and dark surroundings without identifying region colors.
2. Require a closed, interior square occupying at least 17% of the shorter
   image dimension, with at most 1.8% aspect error and at least 95% contour
   fill. Merge near-duplicate boxes across levels. For each edge, trim the
   corners and measure the median inward intensity profile. The midpoint
   of the contrast transition estimates the frame inset. Reject low contrast,
   inconsistent thickness or an inner side below 96 pixels.
3. For each size 4–8, project contrast across narrow strips at every expected
   separator in both directions. Local intensity range tolerates antialiasing
   and variable stroke width. Check continuity near predicted crossings.
   Local artwork rarely spans a full separator. Strong lines halfway between
   proposed separators penalize coarser interpretations such as 4 on 8.
4. Score with 65% mean line coverage, 20% weakest coverage and 15% intersection
   support. Subtract 0.35 times midpoint coverage above 0.55. Require a score
   of 0.86, weakest line coverage of 0.78 and a lead of 0.08 over the runner-up.
   Scores are heuristic evidence, with no probability interpretation.
5. Return `DETECTED` only for one qualifying grid. Multiple qualifying grids
   yield `MULTIPLE_CANDIDATES`. Other outcomes are `BOARD_NOT_FOUND`,
   `INCOMPLETE_BOARD`, `GRID_SIZE_UNCERTAIN` and `GEOMETRY_UNCERTAIN`.
   A rejected result has no predicted rectangle, size or cells.

Coordinates are continuous, with x increasing right and y down. Rectangles
use left and top inclusive, right and bottom exclusive. The frame contains
the border. Cells subdivide its measured interior at fractional pitch in
row-major order, with index `row*N + col`. Rounding is reserved for overlays.
DOM client rectangles already include layout zoom and scroll. The collector
checks the PNG dimensions against viewport × device density within one
raster pixel and multiplies client bounds by the observed density. It does
not apply root zoom again. Use `Scale(dpr, dpr).css(center)` to invert this
mapping. For a full viewport resampled independently along both axes use
`Scale.from_dimensions((image_w, image_h), (viewport_w, viewport_h))`.
A displaced crop requires restoring its origin before conversion.

## Frozen procedure

The following commands record the original workflow on a fresh workspace
with the two verified Lab exports installed. The local launcher used
`-WebPort 5182 -ApiPort 8009`. Keep the existing evaluation closed.

```powershell
.\.venv\Scripts\python.exe scripts/collect_vision_dataset.py --url http://127.0.0.1:5182
.\.venv\Scripts\python.exe scripts/evaluate_board_detection.py development
.\.venv\Scripts\python.exe scripts/evaluate_board_detection.py freeze
.\.venv\Scripts\python.exe scripts/evaluate_board_detection.py evaluation
.\.venv\Scripts\python.exe scripts/evaluate_board_detection.py review
```

Development informed all algorithm choices. The freeze pinned the settings,
selection rules, sources, evaluation definitions, environment, development
metrics and dataset summary before the first evaluation read. Protocol SHA-256
was `c6a306160ad640632f1d7efb496528bbc864056cf564fcdb0aefc27dcabe2110`.
An exclusive start receipt blocks a second evaluation. The review command
uses saved decisions without running inference. For changed detectors, a
new independent study requires fresh groups.

Recall counts accepted positives. Localization requires outer intersection
over union (IoU) of at least 0.98. Grid accuracy uses all positives, including
rejections. A correct result also requires every center strictly inside a
10% inset of its corresponding cell on both axes. An accepted size mismatch
counts as unsafe. Corner and center errors are Euclidean screenshot pixels,
pooled over accepted frames and size-matched cells respectively. Percentiles
use linear interpolation.

## Results

| Metric | Development | Frozen evaluation |
|---|---:|---:|
| Recall, localization, grid accuracy and fully correct | 320/320 each | 80/80 each |
| Median outer IoU | 0.99756 | 0.99742 |
| Mean / P95 corner error | 0.678 / 1.250 (1,280 corners) | 0.702 / 1.253 (320 corners) |
| Mean / P95 center error | 0.471 / 0.976 | 0.436 / 0.939 |
| Inside and safe centers | 12,160/12,160 | 3,040/3,040 |
| Screenshots with all centers inside | 320/320 | 80/80 |
| Incorrect accepted geometry | 0/320 | 0/80 |
| Positive rejections | 0/320 | 0/80 |
| Negative false accepts | 0/48 | 0/12 |
| All rejections | 48/368 | 12/92 |
| Median / P95 CPU latency, all images | 23.88 / 85.75 ms | 49.70 / 95.16 ms |
| Evaluator start / end / peak working set | 47.21 / 63.16 / 84.43 MiB | 46.32 / 52.62 / 79.68 MiB |

| Positive group | Development correct | Evaluation correct |
|---|---:|---:|
| 4×4, 5×5, 6×6, 7×7, 8×8, each | 64/64 | 16/16 |
| Light and dark, each | 160/160 | 40/40 |
| 1440×900 and 360×800, each | 53/53 | 14/14 |
| 1366×768 and 1024×768, each | 54/54 | 13/13 |
| 768×1024 and 390×844, each | 53/53 | 13/13 |
| Each density and each state | 80/80 | 20/20 |
| Zoom 90%, 100%, 105% | 106/106, 106/106, 108/108 | 26/26, 28/28, 26/26 |

Both evaluation crops returned incomplete and both comparisons returned
multiple candidates. The eight other negatives returned board not found.
The help dialog interrupts the available board evidence. The detector does
not determine the reason an outline is missing.

Timing used one OpenCV thread with OpenCL disabled on the Intel i7 laptop,
16 GB RAM. Each measurement includes only the detector call, without warm-up,
image decoding, scoring or annotation. Host load was uncontrolled. Memory is
the Windows evaluator process working set including Python, OpenCV, images
and scoring. It does not isolate detector allocations.

All six engineering targets were met on this sample. There were only 20
independent positive layouts in evaluation and two negatives per category.
Held-out negatives used DPR 1 and 1.25 at tablet or desktop widths. Geometry
alone can confuse unrelated square grids or single Lab boards with Play.
Small occlusions that preserve the outline and lines may go unnoticed.
Other browsers, photos, perspective, compressed captures, arbitrary palettes
and physical phones remain unverified.

## Review files

Open `experiments/phase9a/visual_review.html` for 52 linked overlays in
`annotated_examples/`. Pink shows DOM references, cyan the inferred cells
and yellow the frame and centers. The report directory also contains
`dataset_summary.json`, `protocol.json`, `detector_config.json`,
`development_metrics.json`, `evaluation_metrics.json`, both prediction logs,
`per_image_results.csv` and `failure_analysis.json`. The metrics include
all denominators and breakdowns. Empty groups have null rates.

## Verification

The default Python suite passed 720 tests and skipped 18 opt-in live cases.
All 18 passed against the local launcher, including the new five-size Chrome
test. The synthetic suite checks fractional geometry, scale conversion,
ambiguous pitches, multiple boards, crops, split overlap, inference imports
and unsafe-center scoring. All 21 frontend tests passed alongside ESLint,
TypeScript and the production build. Vitest and Vite used the runner config
loader. Ruff lint and format, pip consistency and Git whitespace checks passed.
Both restored CPU tensor fingerprints matched the [Phase 8E pins](phase8e.md)
and SHA-256 matched the pre-collection inventory of ten export files.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q tests/test_browser_live.py tests/test_vision.py -m browser --live-browser --browser-url http://127.0.0.1:5182
```
