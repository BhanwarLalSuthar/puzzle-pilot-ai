# Phase 11B model distribution

The proposed source license covers first-party architecture, training and inference code. Each trained artifact needs its own distribution decision. [The release model manifest](release/model_manifest.json) records identity and technical provenance. The private ZIP is the historical packaging reference.

| Artifact | Provenance and contents | Distribution considerations |
| --- | --- | --- |
| Supervised V2-D | Phase 6C final seed 42 at update 4,500. Starts from the supervised V1 v0.1 epoch-2 checkpoint and fine-tunes on the v1.0 combined stratified and expert-corrected training states. Phase 6D evaluates the selected actor. | Confirm authority across the original actor, fine-tuning data and labels before granting redistribution or derivative-model rights. |
| PPO RL-P2 | Phase 7F seed 42 at cycle 60. Initializes from V2-D through Phase 7C and uses v1.0 training geometry, sampled actions and environment rewards. Phase 7G independently evaluates the selected actor. | Inherits the V2-D provenance questions and adds PPO rollout and checkpoint provenance. The deployed export contains only the actor. |
| Portable PyTorch exports | The two local `artifacts/puzzlepilot_*` inference-v1 directories contain `model.pt`, model configuration, feature schema, model card and checksums. Used by the Python policy and as ONNX export inputs. Both local weight file hashes matched their own checksums. | Deliver only complete approved inference packages with per-artifact terms and integrity data. Keep optimizer and critic checkpoints outside this delivery. Use trusted inputs when loading or exporting. |
| Browser ONNX exports | [Export script](../scripts/export_browser_models.py) converts the frozen actors to FP32 ONNX opset 18 and verifies weights and parity. The two 301,889-parameter graphs accept schema-1 observable inputs and return row-major logits. The browser applies legal masking separately. | Agree on compatible terms for the same tensors in both formats. Include the model card, version and digest manifest with any approved delivery. An ONNX format conversion does not grant new rights to weights. |

References for [V2-D selection and data](architecture.md#multi-seed-objective-and-initialization-ablations-phase-6c), [PPO provenance](phase7f.md), [frozen evaluation](phase7g.md) and [browser export](phase10c.md).

## Packaging and extraction

The [packager](../scripts/package_extension.py) expects the two approved ONNX files and runtime metadata under `extension/public/models/`. The private ZIP carries them under `extension/models/`. The installed extension loads them lazily by local URL and validates the selected file against pinned metadata before opening a CPU WASM session. Phase 11B verified the archive graph sizes and SHA-256 values against the tracked model manifest and checked the local browser export hashes. Fast Solve and manual play work with no model files.

Recipients can read the bundled ONNX files directly from the ZIP or installed directory. The graph has its trained tensors as initializers, so a recipient can extract them without using the extension interface. A digest verifies byte identity. Licensing defines permitted uses but cannot make distributed offline weights confidential. Keep any future model private if confidentiality depends on withholding its tensors.

## Dataset and dependency rights

The documented v0.1 pilot and v1.0 training lineage use PuzzlePilot's seeded regional-layout generator and its solver-derived labels. V2-D also draws on corrected trajectories proposed by the project's frozen V1. RL-P2 reuses v1.0 training geometries with environment rewards. The audit found no documented external corpus, third-party pretrained model or imported puzzle bank in those pipelines. This is a provenance finding based on source, configuration and phase records. The dataset shards and consumed benchmarks were kept closed.

The held-out v0.1 test split and Phase 6D, 7G and 7H.2 test sets remain evaluation evidence. The separate screenshot datasets exercise recognition against the project's renderer. Neither those images nor the accompanying media, fonts or UI artwork enter the documented actor training pipeline. The extension ZIP contains demo region strings and no training shards, answer keys, raw screenshots, critic or optimizer checkpoint. Runtime library notices apply to the bundled library code independently of the weights. See the [asset and dependency audit](license-audit.md).

Before any weight or dataset distribution, confirm who can grant rights to the generated layouts, labels, derived data and artifacts. Check applicable employment, contractor or contribution agreements and any imported inputs outside documented lineage. Decide per actor and format which uses, modifications, derived weights, redistribution and commercial uses the terms permit. Decide whether users can redistribute official brand assets with an approved build. Keep pinned benchmark exclusions and manifests distinct from any future public dataset release.
