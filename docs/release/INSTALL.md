# Install PuzzlePilot 1.0.0-rc.1

Use Chrome 116 or later on a desktop. This private release candidate uses Chrome's unpacked extension workflow. Keep the extracted folder in place while installed.

1. Obtain `PuzzlePilot-v1.0.0-rc.1.zip` from the project owner and extract the entire ZIP.
2. In Chrome, open `chrome://extensions/` and turn on **Developer mode**.
3. Click **Load unpacked** and select the inner **extension** folder containing `manifest.json`.
4. Open Chrome's Extensions menu and pin **PuzzlePilot**.
5. Click the plane icon, then **Open offline demo** in the side panel. The demo opens in a tab. Click the plane icon again with that tab active to grant Chrome capture access.
6. Check for **Offline demo** and **Vision ready**. **Capture unverified** before Start is expected. Choose a solver and click **Start Agent**.

The demo has three layouts each for 4×4 through 8×8. Click a cell to place a legal queen or remove its queen. **Reset** restarts the current layout and **New puzzle** cycles the layouts for that size. The page displays completion or a dead end. **Fast Solve** uses classical search. The other choices are **Supervised AI**, **Reinforcement AI**, **RL Exploration**, **AI + Search** and **RL + Search**. Live neural choices can reach genuine dead ends. Remove a queen or reset before starting a different solver.

**Pause** preserves verified progress. **Resume** takes a fresh screenshot of the same puzzle. **Stop** cancels the run. **Take Over** cancels and leaves the board for manual play. One click already sent can finish. Inspect the board before taking another action.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| Missing manifest or invalid folder | Extract the entire archive. Select the inner `extension` folder, where `manifest.json` is directly visible. |
| Missing model or WASM | Re-extract a verified copy of the whole archive, then Reload the extension. Fast Solve works independently of the actors. |
| Capture blocked | Keep the demo tab active and click the pinned plane again. Then choose Start or Resume. Repeat activation on a new tab. |
| Play unavailable | Open **Open offline demo** from the panel. Other sites and file tabs are outside the supported page set. |
| Extension reloaded or worker stopped | Review the visible board, reopen the panel and activate capture again if needed. A reopened panel starts idle. If the panel is paused, Resume explicitly or use Restart analysis for a replaced document. |
| Recognition uncertain or board clipped | Keep all four board edges visible. Close overlays, scroll the board into view and try Chrome's 100% page zoom. Enlarge the window or zoom out if necessary. Move keyboard focus off the grid before resuming. |
| Foreground interrupted | Return to the same Chrome window and tab. Review the board, then Resume explicitly. |

To uninstall, open `chrome://extensions/`, choose **Remove** on the PuzzlePilot card, then delete the extracted files if desired. See [PRIVACY.md](PRIVACY.md) and [MODEL_CARD.md](MODEL_CARD.md) for scope and limits.

The separate React Play site on loopback still needs its Python game backend. The packaged demo and browser-native solver need only Chrome.
