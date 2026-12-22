# Phase 10D | Browser-native Play vision

**GO for offline recognition of supported local Play captures.** The frozen browser run met every proposed target. It reconstructed 199/200 fresh positives, accepted zero incorrect boards, rejected 40/40 negatives, and placed all 7,551 accepted centers safely. The sole ambiguous separator also stopped Python. Median/P95 recognition was 82.15/220.63 ms. No unexpected network requests occurred. The reviewed build adds 5,701 ZIP bytes without new WASM. A focused TypeScript port is practical for this renderer.

Keep the Python-backed production agent. Only 50 positive layouts and eight examples per negative family were tested. Small occlusions, compression, other renderers, alternate artwork and physical phones need independent evidence. The run-length frame envelope, continuous Lab and area interpolation need regression coverage as rendering changes. A future developer should study focus rings on development captures, then use new canonical groups for any new claim.

Further work requires separate review. Classical MRV needs deterministic branching, bounded cancellation and independent replay. Hybrid search needs frozen policy ordering, search-local caches and tests of exhaustion and fallback semantics. Autonomous integration needs revision, document, focus, capture and hit-test guards plus verified post-click pixels and recovery. Removing the inference service dependency requires offline packaging, resource failure handling and matched end-to-end validation of every supported mode. Play still needs its local game service.

## Try the diagnostic

Build and load the private unpacked extension using the [README](../README.md#experimental-offline-neural-diagnostic).
Open `chrome-extension://joeoecaplfjmgkmfpopjpfoeloelflhp/diagnostic.html` in a disposable profile.
Choose a local Play PNG or JPEG and **Run prediction**. Select either frozen actor. Clear releases the preview and returns to structured examples. Neither the toolbar nor the game needs a file picker.

The blue frame overlays the source raster. The reconstructed grid uses display colors assigned in first-appearance order. Heavy lines separate regions, crowns represent existing queens, and red crosses are player notes. Numbers rank legal actions. Coordinates in the list start at one. A note leaves that cell available. The percentages describe a policy distribution over actions. Solvability is unknown.

For `datasets/vision/phase9a/development/play-4-00-notes.png`, V2-D and RL-P2 both ranked IDs 14, 8, 12. Their first choice was row 4, column 3 with probabilities 53.83% and 54.84%. Each matched the 160 reference features, 16 mask entries and PyTorch ordering. Maximum logit error was 3.81×10⁻⁶ for each. The same image converted to JPEG quality 95 retained its features and notes. This single supplemental JPEG check does not establish general JPEG accuracy.

## Algorithm and boundaries

The existing module worker handles the full request. A four-call client limit bounds pending work. Transfer detaches the encoded buffer. Browser decode checks size, signature, framing, dimensions and pixel count, then uses ImageBitmap and an original-resolution OffscreenCanvas. Only opaque RGBA bytes and dimensions reach `recognize`. ImageBitmap closes in a finally block and the temporary canvas is reset. The optional diagnostic preview transfers its backing buffer to the page. Cancel terminates work and invalidates the old generation.

The implementation follows [9A](phase9a.md) and [9B](phase9b.md). It scores five pitches on both axes, penalizes strong mid-cell lines and rejects competing grids. Each rounded crop supplies a contrast-normalized interior, local background and template evidence. Ordinary separators connect cells. A flood fill checks all cuts and the region count. The existing [10C Board](phase10c.md) validates placements and supplies the row-major schema and legal mask, including terminal states. A rejected observation cannot reach the model.

No new dependency was needed. The replaceable TypeScript image operations avoid another WASM runtime. The inventory below records the differences that prevent assuming numerical identity with OpenCV.

| Python operation | Browser implementation and numerical caveats |
| --- | --- |
| PNG/IHDR or JPEG SOF, end markers, np.frombuffer, cv2.imdecode color with orientation ignored | Check signature, lengths, 8 MiB, positive dimensions ≤4096 per side and ≤8M pixels before decoding. Standard JPEG SOF0/1/2. ImageBitmap and OffscreenCanvas at original resolution with dimension recheck. Chrome may honor EXIF, color profiles and JPEG rounding differently. Only upright opaque browser captures supported. Reject transparency. Close bitmap and reset canvas. |
| cvtColor BGR2GRAY or GRAY2BGR, uint8 | Chrome RGBA bytes. Use RGB weights 9798, 19235, 3735 with 15-bit shift and half-up offset. Gray screenshots decode with replicated channels. No alpha compositing assumptions. |
| calcHist, flatnonzero, threshold inverse, findContours RETR_EXTERNAL CHAIN_APPROX_SIMPLE, boundingRect, contourArea | 256-bin histogram. Ink ≤90 and ≤min(120, first bin above 0.2% + 4). Flood 8-connected horizontal runs. Sum each row's outer span, including enclosed holes. This envelope can overestimate concave outlines and can see nested components. OpenCV.js would help if exact polygon tracing or hierarchy were required. Neither pipeline applies erosion, dilation or closing. |
| Candidate geometry, flips, transpose, slicing, median, argmax | Interior side ≥17% of smaller image axis, aspect error ≤1.8%, fill ≥95%, merge within 2.5%. Four inward profiles trim 8% and reach 4% (min 4). Contrast ≥55. First half-level crossing, positive thickness spread ≤max(2,0.005w), interior ≥96. Index strides replace image copies. |
| np.ptp, mean, min, max, argsort equivalent | Sizes 4–8. Radius max(3,7% pitch), range ≥11. Prefix sums count hits at lines and crossings ±2 radii. Score .65 mean + .20 weakest + .15 crossings − .35 max(0, midpoint−.55). Require .86, weakest .78, gap .08. Reject multiple grids. |
| Float geometry, round, crops, cv2.resize INTER_AREA | Half-open top-left origin, right/down, row-major fractional bounds. JS doubles with ties to even for positive indices. Raster boundary candidates rejected. Rounded cell crops only. Integer overlap weights in 1/48 pixel units compute inner 32² of 48² directly. OpenCV fixed-point, upsampling and exact-half cases may differ. No full-frame resize or clipping to fit incomplete boards. |
| np.partition, abs, medians, reductions, template masks | Sorted gray rank floor(.70×1024), median RGB within ±4 truncated. Require level ≥105. Dark below .62 level. Empty requires no foreground in central 28² and deviation ≤32. Otherwise require central 6² ink. Area uses denominator 48². |
| cv2.matchTemplate TM_CCORR_NORMED | Maximum binary overlap divided by square root of both foreground counts multiplied, all 25 offsets, zero for zero energy. No mean subtraction. JS doubles versus float32 OpenCV scores. Queen area .105–.19 and score ≥.80, note .008–.032 and ≥.72. Unknown rejects. |
| BGR2LAB, linalg.norm and grayscale neighbor contrast | Continuous sRGB gamma and D65 Lab in doubles versus OpenCV byte quantization with L scaled back by 100/255, a,b offsets cancel. Compare Euclidean deltas without identifying a palette. |
| Transposed strips, dark.any, sum, median of minima | Right and lower neighbors, trim 24%, radius max(2,1.8% pitch). Dark below .41 of dimmer background. Cut at ≥.88 continuity. Join only at ≤.12 with delta ≤39 and contrast [.08,.59). Widen only contrast to max(4,5.5%) if zero support and contrast below .08. |
| Graph components, normalization, PuzzleBoard | Flood joins in first-appearance order. Reject ambiguous or contradictory edges, wrong count, disconnected regions or queen conflicts. TypeScript Board keeps notes separate and accepts legal dead ends. No solvability signal. |

The two 28×28 masks are packed by row, low bit leftmost. Verified source SHA-256 37706b45c7dc30a7671cab6533ef76925d3a0322c778b731be79d2093ebdc19a for Phase 9A development play-4-00-notes.png. Rounded DOM crops 1 and 8, area resize to 48², gray[10:38,10:38] < 120 reproduced both Python constants with zero differing pixels. Geometry labels were used only to audit provenance.

A full OpenCV.js build could more closely reproduce contours, area resize and quantized Lab but requires another runtime and explicit native allocations. A hybrid could isolate those differences if future development evidence warrants it. Neither alternative was installed or timed. WASM is used only by the existing ONNX actors.

## Frozen study

The development harness selected the original Phase 9A slot 00 with 9B sidecars, 9B slot 16, and 9C slot 00 per size, plus six 9A and four 9C negatives. This includes incorrect partial placements, legal dead ends and solved boards. Only encoded bytes and actor choice crossed the page boundary. Python recognized the same original files separately. Scoring used independently recorded Play regions normalized in displayed order, exact queen and note flags, and measured cell rectangles. Reference tensors came from the recorded positions.

The freeze SHA-256 was `9de21433c9c3d844a40862f9ce38ad832dda4d4b240929d1d1df5bb69613da11`. It bound the source, build, collection, evaluator and development results before collection. The collector excluded 2,008 identity tokens from the game exclusion list, previous vision inventories, 8C and 10C. Only fingerprint tokens were extracted from historical vision evaluation inventories. No historical puzzle benchmark labels were used.

For slots 0–49, in size order 4 through 8, ten layouts per size, take the first unused canonical fingerprint starting at seed 10400000 + 1000 × slot. The local solver supplied placements solely for staging through normal controls. The first four views per layout were empty, half-filled, half-filled with notes, and one placement from completion. There were 100 per theme, 52/52/48/48 at DPR 1/1.25/1.5/2, six viewports from 360×800 to 1440×900, zoom 90/100/105%, focus and hover. Mobile widths are desktop emulation. Four views of one layout are correlated.

There were eight each of bottom crops, help dialogs, double boards, severe blur and unrelated schedules. Board-bearing negatives used 32 additional disjoint layouts. Double boards duplicated a padded crop, blur used Gaussian sigma 12, and schedules varied document dimensions and row count. All 240 digests were distinct. No failed capture was replaced. Chrome 159.0.8154.108 rendered the local app. Chrome for Testing 143.0.7499.4 ran the unpacked build offline on Windows 11, Intel i7, CPU WASM, one thread.

| Metric | Development | Frozen |
|---|---:|---:|
| Python accepted and exact | 75/75 | 199/200 |
| Browser accepted and exact | 75/75 | 199/200 |
| Both rejected, including negatives | 10/85 | 41/240 |
| Only Python accepted / only Chrome accepted | 0 / 0 | 0 / 0 |
| Incorrect positive acceptances | 0/75 | 0/199 |
| Browser positive rejections | 0/75 | 1/200 |
| Negative false accepts, either system | 0/10 | 0/40 |
| Correct size, partition, queens, notes, each | 75/75 | 199/200 |
| Strictly inside the 10% inset | 2,850/2,850 | 7,551/7,551 |
| Maximum center error in screenshot pixels | 1.248 | 1.502 |

Rejections count as misses. The 7×7 group scored 39/40, the others 40/40. The lone rejection was `34-notes.png`, dark, DPR 2, zoom 90%. Cells 42 and 43 shared a region. The estimated divider rounded to x=704. The narrow strip [702,706) missed the faint line at 700–701. The wider contrast check included the focus outline beginning at 710, producing contrast 0.877 with zero narrow dark support. An ordinary join requires contrast below 0.59. Both implementations abstained. No threshold was adjusted.

Actors alternated by capture index. V2-D took empty and notes views, RL-P2 partial and near-complete views. This design checks inference parity and cannot compare policy strength. All 99 V2-D and 100 RL-P2 accepted predictions matched the ground-truth board's features, legal masks, status, greedy choice and ordered top three. Maximum absolute logit errors were 9.54×10⁻⁶ and 1.05×10⁻⁵ respectively. Maximum probability errors were 8.81×10⁻⁷ and 7.05×10⁻⁷.

## Runtime and resources

The offline profile blocked HTTP(S), disabled external routing and monitored page resources and worker fetches. No unexpected requests or page errors were recorded. The local collector server was still shutting down at the start of the isolated evaluation. A separate run verified both actors with the launcher stopped and ports 8000–8002 and 8014 closed. Invalid, truncated and undecodable inputs failed. A disposable build without WASM reported initialization failure.

Page and worker startup including instrumentation took 220.2 ms. Loading V2-D first took 390.5 ms and RL-P2 in the same worker took 56.6 ms. Four development calls warmed the worker. Durations below are milliseconds, with linear P95. The first four rows cover all 200 positives. Validation and prediction cover 199 accepts. Decode is separate from recognition. Worker total includes decoding and prediction. Page round trip adds messaging and excludes file reading, harness transport and rendering.

| Stage | Median | P95 |
|---|---:|---:|
| Decode | 18.60 | 58.62 |
| Localization | 61.65 | 194.92 |
| Symbols | 19.10 | 41.41 |
| Regions | 0.60 | 3.21 |
| Validation | 0.10 | 0.41 |
| Recognition, 200 | 82.15 | 220.63 |
| Feature encoding including mask | 0.10 | 0.20 |
| ONNX forward | 3.30 | 6.81 |
| Accepted image to prediction | 108.60 | 282.15 |
| Accepted page round trip | 109.30 | 282.93 |

A post-evaluation ESLint cleanup made the constant top row of each component a `const`. The frozen source and build are archived locally. The rebuilt worker reproduced every non-timing observation and prediction on all 85 development images. Evaluation was not rerun. The original frozen ZIP measured 6,234,640 bytes. The final ZIP measured 6,234,639 versus 6,228,938 previously using Deflate level 9. The unpacked build grew from 17,714,684 to 17,727,320 bytes. JS added 11,709 bytes including templates, CSS 585 and HTML 342. The two masks encode 1,568 bits in a 588-byte source file. WASM and ONNX byte counts were unchanged.

The final repeated test alternated actors on one original mixed PNG 100 times. It recorded identical per-actor logits, one model fetch each, one WASM instantiation, no worker failures and 100/100 closed bitmaps. WASM linear capacity stayed at 16 MiB through session release. Aggregate renderer working sets went from 160.4 MiB before loading to 346.2 at call 2 and 348.8 at call 100, with intermediate samples as low as 326.9. Shared pages may be counted more than once. Page JS heap used 2.5–25.0 MiB at warm samples. Weak references saw 12 live pixel buffers at call 25, nine at 100 and one after additional checks and release. Garbage collection was uncontrolled. These snapshots cannot establish peak memory or exclude a long-term leak.

## Reproduction and review

The evidence directory `experiments/phase10d/` is ignored. See `algorithm_inventory.md`, `protocol.json`, both manifests, `parity_results.json`, `evaluation_metrics.json`, `per_image_results.csv`, the raw JSONL decisions, `performance.json`, `offline_verification.json`, `bundle_sizes.json`, `feasibility_decision.md` and `annotated_examples/`. The original frozen build and profile use the `frozen_` prefix.

Use the existing [10C prerequisites](phase10c.md), original exports, development captures and exclusion inventories. These commands record the original workflow in a separate workspace with an empty Phase 10D evidence directory. The evaluation is consumed. Use new seeds and exclude all Phase 10D fingerprints for any future independent study. The current checkout can run the offline profile against the saved development decisions.

```powershell
$env:PYTHONPATH = "$PWD\src"
npm.cmd --prefix extension run build
.\.venv\Scripts\python.exe scripts/verify_browser_vision.py development
.\.venv\Scripts\python.exe scripts/score_browser_vision.py development
.\.venv\Scripts\python.exe scripts/capture_browser_vision.py freeze
# During capture run scripts/start_local_app.ps1 -WebPort 5184 -ApiPort 8014 in another terminal.
.\.venv\Scripts\python.exe scripts/capture_browser_vision.py capture
# Stop the launcher after collection.
.\.venv\Scripts\python.exe scripts/verify_browser_vision.py evaluation
.\.venv\Scripts\python.exe scripts/score_browser_vision.py evaluation
.\.venv\Scripts\python.exe scripts/profile_native_vision.py
.\.venv\Scripts\python.exe scripts/report_native_vision.py
```

The default Python run passed 756 tests with 18 opt-in cases skipped. All 18 passed separately against port 5184. Frontend tests passed 21/21, extension tests 24/24. Both production builds, TypeScript, ESLint, Ruff lint and formatting, pip check and Git whitespace checks passed. Frontend Vitest used `--configLoader runner --maxWorkers=1 --pool=threads`. SHA-256 comparison found all 5,017 inventoried historical files unchanged, including both portable exports, packaged ONNX files, prior experiments, vision datasets and checkpoints.
