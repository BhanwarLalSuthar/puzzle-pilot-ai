# Run PuzzlePilot in Chrome

Use a trusted local checkout on Windows. Follow the [Python and Node setup](../README.md#windows-installation) first. Use Chrome 116 or later. From the project root run the following commands in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install opencv-python==5.0.0.93
npm.cmd --prefix web ci
cd extension
npm.cmd ci
npm.cmd run build
cd ..
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_app.ps1
```

The launcher starts Vite and a single local API. Leave the terminal running.
For an existing frontend, the backend alone can be started with

```powershell
.\.venv\Scripts\python.exe -m uvicorn puzzle_pilot.api.app:app --app-dir src --host 127.0.0.1 --port 8000
```

1. Open `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select the repository's `extension/dist` directory containing `manifest.json`.
2. Open Chrome's Extensions menu and pin PuzzlePilot. Open [local Play](http://127.0.0.1:5173/). Keep the complete board visible. The agent sends the **entire visible tab** to the local vision service, so close overlays first.
3. Click the pinned icon on that tab. This grants temporary capture access and opens the panel. Confirm **Connected** and **Local Play**. **Capture unverified** is normal before the first user-started scan. **Activated** records a toolbar click. Only **Capture verified** means Chrome has returned an image for this document. Chrome also supports the action shortcut Ctrl+Shift+Y when available.
4. Keep **Fast Solve** for classical search or choose a trained policy. Press **Start Agent**. The agent observes, places and verifies one queen at a time. The completion dialog closes so the last screenshot can be checked.
5. **Pause** keeps progress. Edit Play if desired, then **Resume** for fresh analysis of that puzzle. **Stop** cancels work. **Take Over** returns control without clearing the board. An already dispatched click can still finish. While paused, **Restart analysis** starts fresh on the current page. After Stop or Take Over use **Start Agent**. Each restart or resume rescans and discards any pending plan. Speed changes presentation delay only.
6. If a policy reaches a dead end, undo a move in Play before trying another approach. The extension never resets a puzzle. After rebuilding, click Reload on the extension card and reactivate it from Play.

## Troubleshooting

- **Capture blocked** — keep this Play tab active and click the pinned plane icon again. Press **Resume** or **Start Agent** once it becomes available. Changing the solver, stopping, or reconnecting cannot grant access. Repeat activation on another tab. Chrome can retain access across same-origin navigation, but each document starts unverified.
- **Offline** — check [capabilities](http://127.0.0.1:8000/api/v1/vision/capabilities). Restart the current server after updating. Check OpenCV and the API port in Settings. Ports 8000, 8001 and 8002 are allowed. Use only trusted local services. Press **Reconnect** after fixing the cause, then explicitly resume. Use the circular arrow in Settings to refresh solver availability. Busy, timeout, malformed and incompatible replies stop the run. Reconnection never starts it. The launcher accepts, for example, `-WebPort 5175 -ApiPort 8002`.
- **Missing model** — restore the two inference-v1 export folders listed in [the API guide](vision-api.md) and restart the backend. V2-D powers Supervised AI and AI + Search. RL-P2 powers Reinforcement AI, RL Exploration and RL + Search. Fast Solve works independently.
- **Play unavailable** — the URL must use HTTP on 127.0.0.1 or localhost, port 5173, 5174 or 5175, at the root or `#play`. An open panel alone does not grant capture. Use 127.0.0.1 if localhost resolves to IPv6.
- **Worker stopped, tab switched or page refreshed** — review the position, return to the original document and press Resume. If the puzzle or document was replaced, choose Restart analysis. A reopened or reloaded panel starts idle.
- **Vision rejection or unstable layout** — close help, scroll until all four edges are visible, enlarge the window or adjust zoom. The [upload limits](vision-api.md) still apply. Chrome sends a native PNG. Temporary uncertainty or movement can trigger up to three additional scans per run. Persistent uncertainty pauses with a reason. At high zoom, a board taller than the viewport needs a larger window or less zoom.
- **Changed session, lost acknowledgment or timeout** — wait for Play to settle, inspect the visible position, then explicitly restart analysis. Review the last move before clicking a cell manually because a second click removes a queen.
- **Testing browser** — ordinary use requires only Chrome. The optional [Windows verification](phase10b.md) uses a disposable Chrome for Testing profile.
