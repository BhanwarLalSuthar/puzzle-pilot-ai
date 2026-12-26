# PuzzlePilot AI

PuzzlePilot reads a Regional Queens board from a screenshot, chooses a move, clicks the
cell in Chrome and checks the result against a fresh screenshot. The entire loop runs
offline in a browser extension, using a custom policy network trained in Python
with supervised learning and reinforcement learning.

![AI + Search places five queens on local Play and verifies the completed board](docs/assets/agent.gif)

*Recorded on the local Play website with the browser-native agent running AI + Search.*

## Try the offline demo

Place one queen in each row, column and colored region. Queens cannot touch,
even diagonally. Distant queens can share a diagonal.

The **private release candidate** includes 15 puzzles from 4×4 to 8×8 and both
trained models. It needs desktop Chrome 116 or later. There is no public download.
From source, you can [build the demo with Fast Solve](#build-from-source).

<img align="right" width="205" src="docs/assets/offline-panel.png" alt="Offline demo panel verifying capture and playing Fast Solve">

1. Extract the owner-provided `PuzzlePilot-v1.0.0-rc.1.zip` and keep the folder in place.
2. Open `chrome://extensions/` and enable **Developer mode**.
3. Choose **Load unpacked** and select the inner `extension` folder containing `manifest.json`.
4. Pin PuzzlePilot, click its plane icon and choose **Open offline demo**.
5. Click the plane again on the demo tab to grant capture access.
6. Keep the board visible, select **Fast Solve** and press **Start Agent**.

Try **Reset** and switch to a neural solver on the same layout. **Take Over**
leaves the queens in place for manual play. Capture stays unverified until the first scan.

[Installation and troubleshooting](docs/release/INSTALL.md) · [Privacy and permissions](docs/release/PRIVACY.md)

<br clear="right">

## How the agent works

```mermaid
flowchart TD
    S[Browser screenshot] --> V[TypeScript vision]
    V --> B[Reconstruct and validate board]
    B --> C[Classical MRV search]
    B --> E[Encode observable features]
    E --> O[ONNX Runtime Web · CPU WASM]
    O --> D[Supervised V2-D]
    O --> R[PPO RL-P2]
    D --> M[Mask illegal moves]
    R --> M
    M --> L[Choose one legal move]
    M --> H[Neural-guided MRV search]
    C --> P[Replay complete plan]
    H --> P
    L --> A[Check document and click cell]
    P --> A
    A --> F[Verify placement from fresh pixels]
    F -->|Continue| B
```

Only pixels and image dimensions enter recognition. The browser adapter checks
the document, puzzle revision and click target separately. If the observed board
disagrees with the expected move, the agent stops for review. Repeating a click
could remove a queen.

- **Fast Solve** picks the row with the fewest legal cells (minimum remaining values,
  or MRV) and tries candidates in column order.
- **Supervised AI** and **Reinforcement AI** take the highest-ranked legal move.
  **RL Exploration** samples from the legal distribution. These policies can get stuck.
- **AI + Search** and **RL + Search** use a policy to order the candidates in each
  selected row. Backtracking keeps alternatives available if the first choice fails.

[Browser architecture](docs/extension-architecture.md) · [Search design](docs/phase10e.md)

## What the models learned

Each [301,889-parameter actor](docs/release/MODEL_CARD.md) maps ten observable
feature planes to one score per cell. Four residual blocks preserve the board grid.
The engine supplies a separate legal mask. Neither answers nor puzzle IDs enter the network.

**V2-D** starts from a supervised network trained on generated puzzles. Its
[fine-tuning objective](docs/architecture.md#multi-seed-objective-and-initialization-ablations-phase-6c)
rewards both spreading probability across remaining solution cells and putting
total probability on that set.

**RL-P2** starts from V2-D and learns from sampled games with
[Proximal Policy Optimization](docs/phase7f.md). A penalty limits drift from V2-D.
The critic learns to estimate returns without updating the shared features.
Only the actor runs in Chrome.

![AI Lab recording showing the ranked legal moves for a supervised decision](docs/assets/ai-lab.png)

*The separate AI Lab replays a recorded decision. The percentages show
how the policy distributes probability among legal moves.*

## Measured results

| Evaluation | Result |
| --- | --- |
| [Supervised test](docs/architecture.md#independent-final-supervised-evaluation-phase-6d) · v1.0 | V2-D chose a correct cell on 98.60% of 6,000 states and solved 348/500 whole puzzles greedily. |
| [Independent policy comparison](docs/phase7g.md) · v1.1 | With 20 samples per puzzle on 500 puzzles, RL-P2 solved 6,080/10,000 trials vs V2-D's 5,426/10,000. The gain was **6.54 percentage points** (95% CI +5.46 to +7.63). |
| [Greedy comparison](docs/phase7g.md) · same v1.1 puzzles | RL-P2 solved 372/500 vs V2-D's 384/500. The paired difference was −2.40 points (95% CI −5.40 to +0.60). Neither established superiority. |
| [Development search](docs/phase7h2.md) · 500 v1.0 validation puzzles | V2-D hybrid expanded **47.6% fewer nodes** and made **74.7% fewer backtracks** than classical MRV. |
| [Independent CPU search](docs/phase7h2.md#independent-results) · v1.2_search | Classical MRV and V2-D hybrid each solved **500/500**. Median times were 2.24 ms and 8.68 ms respectively. |
| [Chrome vision](docs/phase10d.md) · four views of 50 new Play layouts | **199/200** exact reconstructions, one ambiguous rejection and 40/40 negatives rejected. |
| [Chrome inference](docs/phase10c.md) · structured boards | Both actors matched PyTorch greedy decisions on 710/710 cases each. Warm forward medians ranged from 3.60 to 8.95 ms in the second capture. |

Classical MRV remains the default because it was faster despite exploring more nodes.
The inference timings cover one-thread WASM on empty 4×4 through 8×8 boards,
100 calls per actor and size after warm-up. The first capture measured 0.9–2.7 ms.
Neither timing includes recognition, search or clicks.

In the [packaged smoke test](docs/phase10g.md#packaged-run), six modes played the
same five layouts. Classical and both hybrids finished all five each. The three
single-move policies reached five dead ends across 15 attempts. These small runs
check integration and do not guarantee completion on new puzzles.

## Build from source

Use Node.js **22.12+ within 22.x or 24+** (tested with 22.19.0) and npm.
Run these PowerShell commands from the repository root. The extension shares
React board components with `web/`, so install both lockfiles.

```powershell
npm.cmd --prefix extension ci
npm.cmd --prefix web ci
npm.cmd --prefix extension run build
```

Load `extension/dist` unpacked and follow the [demo steps](#try-the-offline-demo)
from step 4. Manual play and Fast Solve work without Python, datasets or models.
For neural modes, put trusted `V2-D.onnx`, `RL-P2.onnx` and `metadata.json` in
`extension/public/models/` before building. These files are absent from Git.

### Export the models

Python 3.14, PyTorch and Gymnasium support training and research. The separate
[Play website and AI Lab](docs/development-history.md#play-regional-queens-locally)
use FastAPI. The offline extension runs independently of Python and the web server.

For a fresh export, follow the [Windows environment setup](docs/development-history.md#windows-installation)
and obtain both complete inference-v1 directories from the owner under
`artifacts/puzzlepilot_v2_d/` and `artifacts/puzzlepilot_rl_p2/`.
Use a clean workspace because export writes models and evidence.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
.\.venv\Scripts\python.exe scripts/export_browser_models.py
npm.cmd --prefix extension run build
```

Check the outputs against the [model manifest](docs/release/model_manifest.json).
Run `npm.cmd --prefix extension test` and `npm.cmd --prefix web test` for frontend tests.
See [developer checks](docs/development-history.md#frontend-checks) and [private packaging](docs/phase10g.md#build-and-package).

## Scope and distribution

Recognition targets the packaged demo and the project's own loopback Play renderer.
Clipping, overlays, focus rings or changed styles can interrupt recognition.
Search has time and work limits. The agent requires the active tab and explicit
resumption after interruptions.

The [verified private ZIP](docs/release-readiness.md) is **6,309,345 bytes** compressed.
The owner is reviewing the proposed core license and separate model terms.
See the [Phase 11B licensing audit](docs/license-audit.md), [third-party notices](docs/release/THIRD_PARTY_NOTICES.md) and [draft candidate notes](docs/releases/v1.0.0-rc.1.md).

[Engine and training architecture](docs/architecture.md) · [Development history](docs/development-history.md) · [Roadmap](docs/roadmap.md)
