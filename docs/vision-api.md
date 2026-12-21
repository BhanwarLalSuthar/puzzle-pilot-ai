# Local screenshot solve API, v1

Start the existing loopback application from PowerShell. Install the optional
vision extra with the project's Windows setup first.

```powershell
.\scripts\start_local_app.ps1
curl.exe "http://127.0.0.1:8000/api/v1/vision/capabilities"
curl.exe -H "Content-Type: image/png" --data-binary "@C:\Screenshots\Puzzle 6.png" "http://127.0.0.1:8000/api/v1/vision/solve?solver=classical"
curl.exe -H "Content-Type: image/jpeg" --data-binary "@C:\Screenshots\Puzzle 6.jpg" "http://127.0.0.1:8000/api/v1/vision/solve?solver=rl-sampled&sampling_seed=41&temperature=0.8"
```

## Request

`POST /api/v1/vision/solve` takes a **raw binary body** with `Content-Type:
image/png` or `image/jpeg`. Send one complete, upright, unobstructed local Play
board of size 4 through 8. Send a captured viewport directly when available.
JPEG compression, resizing, occlusion and non-Play styling can impair
recognition. The decoder uses stored image orientation and ignores EXIF
rotation. It accepts at most 8 MiB, 4096 pixels per side and 8,000,000 pixels
total. The server limits the upload to 15 seconds.

| Query field | Values and default |
| --- | --- |
| `solver` | `classical`, `supervised-greedy`, `rl-greedy`, `rl-sampled`, `supervised-hybrid`, `rl-hybrid`. Defaults to `classical`. |
| `device` | `cpu` by default, or `cuda` when available. Classical search itself runs on CPU. |
| `sampling_seed` | Integer 0 through 2⁵³ − 1. Defaults to 42 for `rl-sampled`. |
| `temperature` | Finite number from 0.1 through 5. Defaults to 1 for `rl-sampled`. |
| `overlay` | `none` by default, `solution`, `geometry`, or `recognition`. |
| `numbered` | Boolean, default true. Controls numbers on solution markers. |

The sampling options are exclusive to `rl-sampled`. The two hybrids use
complete MRV search with neural move ordering within the frozen Phase 7H.2
budget. Greedy and sampled modes follow one policy path. Only exhaustive,
unrestricted search can report `PROVEN_UNSOLVABLE`.

## Response

A processed image produces structured JSON. Test application status even on
HTTP 200. A recognized board can still lead to solver failure.

| Fields | Meaning |
| --- | --- |
| `api_version`, `request_id` | API version and per-call opaque ID. |
| `overall_status`, `recognition_status`, `geometry_status`, `solver_status`, `verification_status`, `failure_reason` | Outcome at each stage, including any explicit failure reason. |
| `image_width`, `image_height`, `size`, `board_rect`, `cells` | Raster dimensions and detected geometry. A missing grid has null size/rectangle and no cells. |
| `regions`, `existing_queens`, `notes`, `initial_board_status` | Recognized state. Region identities are local to the matrix. A rejected observation may include diagnostic data. |
| `uncertain_cells`, `uncertain_boundaries` | Cell coordinates and pairs of flat cell IDs with uncertain evidence. |
| `solver`, `device`, `model`, `sampling_seed`, `temperature` | Selected settings. A loaded model has a name and pinned export manifest SHA-256. A terminal position can skip the model. |
| `placements`, `final_queens` | Verified plan and final position. Each placement includes `order`, `action`, `row`, `col`, and `center`. An already solved board has an empty plan. |
| `statistics`, `timings_ms` | Actual solver counters and measured stage durations. Hybrid inference time is part of search time. Model-load time is part of solver time. Unrun stages have zero duration. |
| `annotation` | Optional object with `media_type` and `base64` when an overlay was produced. |

Rows and columns are zero-based. Flat action IDs are `row * size + col`.
Pixels are fractional `[x, y]`, with origin at the top left of the submitted
raster. Rectangles use `left`, `top`, `right`, `bottom` and half-open
bounds. Placement order starts at 1. The CLI prints one-based row and column
coordinates. Capture clients can map image pixels to their own rendering using
the ratio between raster and display dimensions and any crop offset.

Use placement data only when `overall_status` is `VERIFIED_SOLUTION` and
`verification_status` is `VERIFIED`. Replay confirms legal placements,
preservation of existing queens, and a solved board **relative to the
recognized puzzle**. The original screenshot is a separate source of evidence.
Notes never block placements. Vision does not remove any recognized queen.

Recognition rejection includes `BOARD_NOT_FOUND`, `GRID_UNCERTAIN`,
`REGION_UNCERTAIN`, `SYMBOL_UNCERTAIN`, `INVALID_REGION_STRUCTURE`,
`INVALID_QUEEN_STATE` and `OBSTRUCTED_BOARD`. Inspect `geometry_status`
for `MULTIPLE_CANDIDATES` and other localization details. Solver outcomes
include `NOT_RUN`, `SOLVED`, `ALREADY_SOLVED`, `OBSERVABLE_DEAD_END`,
`PROVEN_UNSOLVABLE`, `RESTRICTED_SEARCH_EXHAUSTED`, `BUDGET_EXHAUSTED`,
`NEURAL_DEAD_END` and `MODEL_UNAVAILABLE`. Replay rejection uses
`VERIFICATION_FAILED` and produces no placements.

Invalid requests return `error` and `detail`. HTTP 415 indicates format or
media type mismatch, 413 indicates size limits, 422 indicates missing or
malformed image bytes or invalid options, 408 indicates an upload timeout,
and 503 indicates busy or unavailable processing. An unavailable model returns
the full recognized result with HTTP 503. A disallowed origin receives 403.

## Capabilities, artifacts and privacy

`GET /api/v1/vision/capabilities` reports formats, board sizes, solvers,
devices, limits, recognition scope and model file availability. Capabilities
check the export inventory and manifest identity. The solver verifies file
hashes, the feature schema and model tensors on first load.

Classical needs the tracked search profile and the vision extra. Supervised
modes require `artifacts/puzzlepilot_v2_d/`. RL modes require
`artifacts/puzzlepilot_rl_p2/`. Each directory contains `checksums.json`,
`model.pt`, `model_config.json`, `feature_schema.json` and
`model_card.md`. Use the separately distributed frozen inference-v1 exports.
The recognition templates are Python source in the repository.

The API accepts one concurrent vision upload, shares admission capacity with
AI Lab, and dispatches processing outside the event loop and Play session
lock. Uploads and overlays stay in process memory. The endpoint takes image
bytes only, sends no images elsewhere and never logs or stores their contents.
Use the CLI to explicitly write local debug artifacts.

## Phase 10A operations

Capabilities lists `observe`, `step` and `solve`. All three POST routes
share image validation, admission, models and timing fields. The
[extension origin](extension-architecture.md) is allowed on vision routes only.

- `/api/v1/vision/observe` accepts only the image. Successful recognition
  yields `OBSERVED`, `initial_board_status` and no placements.
- `/api/v1/vision/step?solver=supervised-greedy` also supports `rl-greedy`
  and `rl-sampled`. Only `ACTION_SELECTED` authorizes a single legal placement.
  `statistics.probability` describes the selected action under the masked policy.
  There is no solution guarantee. Terminal and rejected inputs have no action.
- `/api/v1/vision/solve` retains the complete-plan verification contract above.
