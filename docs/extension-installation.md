# Run PuzzlePilot in Chrome

## Install the private release candidate

Follow [INSTALL.md](release/INSTALL.md) using the ZIP supplied by the project owner. Extract the entire archive and select the inner `extension` folder in Chrome's **Load unpacked** dialog. Pin the plane, open **Open offline demo** from the panel, and activate the plane again on the demo tab. The demo runs inside Chrome and needs no developer tools or local server. Its permissions and resources are described in [PRIVACY.md](release/PRIVACY.md) and the [Phase 10G report](phase10g.md).

## Developer build and React Play

Use a trusted checkout and Chrome 116 or later. Start in the repository root.
The native extension can be built with Node alone.

```powershell
npm.cmd --prefix extension ci
npm.cmd --prefix web ci
npm.cmd --prefix extension run build
```

Fast Solve needs no weights. To enable all neural choices, supply the
verified `metadata.json`, `V2-D.onnx` and `RL-P2.onnx` under
`extension/public/models/` **before building**. See the
[export procedure](../README.md#experimental-offline-solver-and-neural-diagnostic)
for a fresh environment. Reuse existing verified assets in a research checkout.
The exporter also writes Phase 10C evidence. Keep builds containing models private.

The React Play website requires its own game backend. Follow the
[local setup](../README.md#windows-installation) and run

```powershell
npm.cmd --prefix web ci
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_app.ps1
```

Leave the game launcher running. The extension needs no server configuration.
Its screenshot processing, decision making and verification all run locally in Chrome.

1. Open `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select the repository's `extension/dist` directory containing `manifest.json`.
2. Open Chrome's Extensions menu and pin PuzzlePilot. Open [local Play](http://127.0.0.1:5173/). Keep the complete board visible. Chrome captures the **entire visible tab**. Close overlays first.
3. Click the pinned icon on that tab. This grants temporary capture access and opens the panel. Confirm **Vision ready** and **Local Play**. **Capture unverified** is normal before the first user-started scan. **Activated** records a toolbar click. Only **Capture verified** means Chrome has returned an image for this document. Chrome also supports the action shortcut Ctrl+Shift+Y when available.
4. Keep **Fast Solve** for classical search or choose a trained policy. Press **Start Agent**. The agent observes, places and verifies one queen at a time. The completion dialog closes so the last screenshot can be checked.
5. **Pause** keeps progress. Edit Play if desired, then **Resume** for fresh analysis of that puzzle. **Stop** cancels work. **Take Over** returns control without clearing the board. An already dispatched click can still finish. While paused, **Restart analysis** starts fresh on the current page. After Stop or Take Over use **Start Agent**. Each restart or resume rescans and discards any pending plan. Speed changes presentation delay only.
6. If a policy reaches a dead end, undo a move in Play before trying another approach. The extension never resets a puzzle. After rebuilding, click Reload on the extension card and reactivate it from Play.

## Troubleshooting

- **Capture blocked** — keep this Play tab active and click the pinned plane icon again. Press **Resume** or **Start Agent** once it becomes available. Changing the solver, stopping, or restarting vision cannot grant access. Repeat activation on another tab. Chrome can retain access across same-origin navigation, but each document starts unverified.
- **Vision stopped** — restart vision from the panel or reopen it. Resume explicitly after checking Play. A worker restart discards its sessions and any pending plan.
- **Missing model** — check the selected actor, metadata and WASM in the unpacked build. Restore verified assets, rebuild and reload the extension. V2-D powers Supervised AI and AI + Search. RL-P2 powers Reinforcement AI, RL Exploration and RL + Search. Fast Solve remains independent.
- **Play unavailable** — open the panel's offline demo or use HTTP on 127.0.0.1 or localhost, port 5173, 5174 or 5175, at the root or `#play`. An open panel alone does not grant capture. Use 127.0.0.1 if localhost resolves to IPv6.
- **Worker stopped, tab switched or page refreshed** — review the position, return to the original document and press Resume. If the puzzle or document was replaced, choose Restart analysis. A reopened or reloaded panel starts idle.
- **Vision rejection or unstable layout** — close help, scroll until all four edges are visible, enlarge the window or adjust zoom. Move keyboard focus off the grid if a focus ring obscures a divider. The native decoder accepts up to 8 MiB, 4,096 pixels per side and 8 million pixels total. Chrome sends a native PNG. Temporary uncertainty or movement can trigger up to three additional scans per run. Persistent uncertainty pauses with a reason. At high zoom, a board taller than the viewport needs a larger window or less zoom.
- **Changed session, lost acknowledgment or timeout** — wait for Play to settle, inspect the visible position, then explicitly restart analysis. Review the last move before clicking a cell manually because a second click removes a queen.
- **Testing browser** — ordinary use requires only Chrome. The optional [Windows verification](phase10f.md) uses a disposable Chrome for Testing profile.
