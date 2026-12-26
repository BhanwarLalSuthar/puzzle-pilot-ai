# PuzzlePilot open-core strategy

Internal proposal for owner review. The engineering core can be inspectable and reproducible from source. Public licensing, asset permissions and delivery channels are pending approval.

| Boundary | Proposed scope |
| --- | --- |
| Open-source core | Regional Queens rules and generator, classical and neural-guided solvers, neural architecture, supervised data generation and training, Gymnasium environment and PPO, Python and browser computer vision, feature schema and browser inference, basic Chrome extension, offline demonstration and its approved sample layouts, local Play/AI Lab tooling, tests and build instructions. Recommend Apache-2.0 for first-party core code. |
| Separately licensed material | Frozen V2-D and RL-P2 weights in PyTorch and ONNX, training dataset releases if any, the PuzzlePilot name and plane logo, installation icons, and original artwork or promo media reserved by the owner. Identify per-file terms or use approved neutral artwork and layouts in the public source tree. Retain upstream licenses for third-party packages, fonts and icons. |
| Potential future proprietary components | Premium models, additional puzzle families, advanced coaching and personalized analytics. These are possible product directions. The current core supports one puzzle family, local solving and current model demonstrations. |

## Distribution options

- **Source-first.** Publish an approved source scope after reviewing contributor rights and Git metadata. Document a clone-to-demo build with Fast Solve, plus train and export instructions for users who generate their own approved data and models. Exact historical actor bytes and results need the original artifacts and environment.
- **Separate model artifacts.** If approved, publish downloadable inference packages under model-specific terms with hashes and compatibility notes. Allow the core's existing local model workflow. Publish a new verified build if weights or notices change.
- **Integrated release.** A separately approved public ZIP or Store submission could include cleared weights and artwork. The existing unpacked Chrome candidate is a private reference. Public channels need a release and update owner, versioning, an approved support scope and platform-specific review.

## Maintenance and commercial risks

Keep solver and inference interfaces, schema versions, lockfiles and artifact hashes documented. Use the same core for the public demo and approved downstream builds. Regenerate bundled notices and verify hashes, permissions, local behavior and packaging contents for each deliverable. Maintain a small public development fixture set with a recorded lineage and separate consumed evaluation data.

A permissive core lets others reuse it commercially. Product differentiation would depend on assets and capabilities the owner has the right to control, including brand and any separately distributed models. Offline weights can be extracted, even from a bundled release. Proprietary features would create maintenance and compatibility work, and positive ownership evidence is needed before accepting contributions or distributing founder, employee or contractor work. Confirm a private security reporting route before launch. See the [licensing audit](license-audit.md) and [model distribution review](model-distribution.md).
