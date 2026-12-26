# PuzzlePilot privacy

When you start, restart or resume a run, Chrome captures the full visible content of the supported tab. The agent takes further images to recognize the board and confirm placements. Clicking the toolbar grants temporary access but does not itself take an image. Chrome may retain temporary access across same-origin navigation. A supported document still starts with its capture status unverified.

The extension decodes PNGs, recognizes the puzzle, runs ONNX inference and search, and verifies placements locally in Chrome. Raw images and derived board data are held in memory during execution. The extension has no screenshot export, data upload, analytics or tracker. The panel keeps the last recognized board and run status in memory. Its theme preference is saved in extension local storage. The offline demo board is held in the tab's memory and resets when reloaded. Chrome itself manages installed files, ordinary browsing data and extension state.

| Manifest permission | Use |
| --- | --- |
| `activeTab` | Temporary toolbar grant to capture the active tab and inspect supported loopback Play. |
| `scripting` | Install the isolated Play control adapter and verify document identity and pending acknowledgments on supported loopback Play. |
| `sidePanel` | Display the controls, run status and recognized board in Chrome. |

The release requests zero host permissions, cookie permissions, history permissions or optional permissions. It bundles executable code, ONNX files and WASM locally. The extension CSP permits extension scripts and workers, local WASM compilation, and extension resources and data URLs for connections. The demo tab uses the extension's own packaged scripts. Loopback Play can make its own game requests to its local Python backend.

Use **Pause**, **Stop** or **Take Over**, or close the panel to stop further dispatch. A click already sent may settle. The supported pages are the packaged demo and Regional Queens Play on HTTP localhost or 127.0.0.1 on ports 5173–5175 at the root or `#play`. Other webpages, Chrome internal pages and file URLs fall outside the adapter.
