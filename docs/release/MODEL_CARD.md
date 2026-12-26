# Bundled models

The archive includes two frozen FP32 inference-only actors, with 301,889 parameters each. The machines read [model_manifest.json](model_manifest.json) for identity, byte counts, digests, schema and provenance. The runtime checks `extension/models/metadata.json` and the selected ONNX file before opening a CPU WASM session. Fast Solve works independently of neural assets.

| Actor | Origin | Modes |
| --- | --- | --- |
| V2-D | Supervised Phase 6C final seed 42, selected before the Phase 6D independent evaluation | Supervised AI, AI + Search |
| RL-P2 | Pretrained PPO Phase 7F candidate, seed 42 at cycle 60, independently evaluated in Phase 7G | Reinforcement AI, RL Exploration, RL + Search |

Both ONNX opset 18 graphs accept FP32 `features[B,10,N,N]` with observation schema 1 and emit only row-major FP32 `logits[B,N²]`. The schema encodes visible queen and legal masks, row, column, region and neighbor occupancy features, and four region-boundary channels. The extensions' runtime uses one board at a time, for sizes 4 through 8, and applies the legal mask separately. Training code, critic, optimizer state, checkpoints, datasets and answer keys are outside the release.

Greedy modes make one masked decision per observed position. RL Exploration samples from the legal policy distribution. Those modes can reach a genuine dead end. A selected action probability describes the policy's choice. Hybrid modes guide bounded search and replay the complete plan before clicking. A time budget can exhaust before a plan is found. Recognition can pause in any mode due to cropping, changed styles, scale, focus rings or overlays.

The Phase 10F controlled integration completed 59 of 60 matched attempts with one RL greedy dead end. That trial used a different set of boards on local Play with a game backend and recorded Chrome focus without establishing Windows foreground ownership. The Phase 10G smoke test uses a small fixed set in the packaged demo. These integration checks do not estimate general performance on other pages or layouts.
