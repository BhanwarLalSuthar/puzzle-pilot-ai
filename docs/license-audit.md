# Phase 11B licensing and publication audit

Audit baseline is source revision `a00a04a`, the installed Windows Python 3.14 environment and both npm lockfiles, and the canonical private ZIP. The repository has no first-party license. The notices in source and in the ZIP cover third-party material. Package metadata identifies candidate licenses. The distributed files and accompanying license texts govern the corresponding payload.

## Recommended core license

Approve **Apache-2.0** for the first-party core identified in the [open-core strategy](open-core-strategy.md), subject to confirming authority to license its contents. It allows commercial adoption and provides an express contributor patent grant with defined scope and termination. The extra change and notice requirements are manageable for source and browser distributions. Retain MIT as an option if the owner prioritizes simpler downstream paperwork. This audit applies neither license.

| Issue | Apache-2.0 | MIT |
| --- | --- | --- |
| Commercial reuse | Allows use, modification, sublicensing and redistribution, including in products sold commercially. | Allows commercial reuse, sale and sublicensing. |
| Attribution and redistribution | Supply the license, mark modified files, preserve relevant source notices and reproduce applicable upstream NOTICE material when present. Applies to source and object distributions. | Include the copyright and permission notices with every copy or substantial portion, including distributed bundles. |
| Patents | Express license to contributor-controlled claims necessarily infringed by the contribution alone or in combination with the work to which it was submitted. Specified patent litigation terminates the patent license for that work. | The text has no express patent grant or patent-litigation termination clause. |
| Contributions | Section 5 defaults intentional submissions for inclusion to Apache-2.0 unless explicitly stated otherwise, subject to separate agreements. Confirm contributor authority before acceptance. | The text has no equivalent inbound-contribution clause. Document contribution terms explicitly. |
| Branding | Section 6 reserves trademark rights, with exceptions for reasonable description of origin and reproducing NOTICE. | The text contains no express trademark grant. Publish a brand policy separately for either choice. |

See the [Apache License text, sections 2–6](https://www.apache.org/licenses/LICENSE-2.0) and the [OSI MIT text](https://opensource.org/license/mit). Decide inbound terms before taking outside patches. If the business ever requires relicensing third-party contributions, secure the necessary rights independently.

## Python inventory

Sources are [requirements](../requirements.txt), [development requirements](../requirements-dev.txt) and [package metadata](../pyproject.toml), cross-checked with installed distribution metadata and available LICENSE/NOTICE files. Versions below describe the inspected environment. Python packages are obtained separately for research or local Play. The Chrome ZIP carries no Python wheels.

| Role | Installed distribution | License evidence |
| --- | --- | --- |
| Core and training | NumPy 2.5.5 | BSD-3-Clause for NumPy, with installed metadata also listing 0BSD, MIT, Zlib and CC0-1.0. Preserve wheel-specific notices for a binary redistribution. |
| Core and training | PyTorch 2.11.0+cu128 | BSD-3-Clause core with a separate installed NOTICE and bundled CUDA components. |
| RL runtime | Gymnasium 1.4.0 | MIT. |
| Local API | FastAPI 0.168.3, Uvicorn 0.58.0 | MIT, BSD-3-Clause respectively. |
| Optional Python vision runtime | opencv-python 5.0.0.93 | Installed packaging LICENSE is MIT. OpenCV is Apache-2.0 and the wheel includes third-party notices. Check the exact target wheel before repackaging. |
| Optional export and parity tools | ONNX 1.24.0, ONNX Script 0.7.2, ONNX Runtime 1.32.0, onnx-ir 1.2.0 | Apache-2.0, MIT, MIT, Apache-2.0 respectively. The ONNX and ONNX Runtime wheels carry additional upstream notices. |
| Development and local browser testing | pytest 9.2.0, Ruff 0.17.7, HTTPX 0.29.0, Playwright 1.66.1 | MIT, MIT, BSD-3-Clause, Apache-2.0 respectively. Chrome is separately installed. |
| Installation and build | pip 26.3.1, setuptools 78.1.0 | MIT at package level. pip carries vendor notices. |

| Installed supporting packages | License |
| --- | --- |
| annotated-doc 0.0.7, annotated-types 0.8.0, AnyIO 4.16.0, Farama-Notifications 0.0.6, filelock 4.2.4, h11 0.16.0, iniconfig 2.3.1, pluggy 1.7.0, Pydantic 2.14.4, pydantic-core 2.50.5, typing-inspection 0.4.5 | MIT |
| Click 8.5.1, cloudpickle 3.1.3, Colorama 0.4.6, fsspec 2026.9.0, httpcore 1.0.9, idna 3.22, Jinja2 3.1.6, MarkupSafe 3.0.3, mpmath 1.3.0, NetworkX 3.7, protobuf 7.37.1, Starlette 1.11.1, SymPy 1.14.0 | BSD-3-Clause, including packages whose classifiers say BSD and whose installed texts give the three conditions |
| Pygments 2.21.0 | BSD-2-Clause |
| FlatBuffers 26.12.11, ml-dtypes 0.7.0, OpenTelemetry API 1.46.2 | Apache-2.0. ml-dtypes also ships Eigen notices. |
| packaging 26.4 | Apache-2.0 or BSD-2-Clause |
| greenlet 3.5.6, typing-extensions 4.16.0 | MIT and PSF-2.0 for greenlet, PSF-2.0 for typing-extensions |
| certifi 2026.11.20 | MPL-2.0. If distributing covered files in executable form, make covered source available and tell recipients how to obtain it. Preserve notices. |

Test or tooling support includes iniconfig, pluggy and Pygments for pytest, greenlet for Playwright, and httpcore and certifi for HTTPX. Shared dependencies can serve several roles. The local CUDA wheel is outside the proposed distributable. A future Python binary bundle needs a fresh audit of its exact wheels, proprietary CUDA and cuDNN terms, and any platform-specific OpenCV components such as FFmpeg. The OpenCV wheel distributor identifies LGPL components on applicable builds. Audit the actual files and corresponding source obligations before shipping a wheel bundle or container. See the [PyTorch license](https://github.com/pytorch/pytorch/blob/v2.11.0/LICENSE), [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html), [OpenCV wheel licensing](https://github.com/opencv/opencv-python#licensing) and [MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/).

## JavaScript inventory

The [web manifest](../web/package.json), [extension manifest](../extension/package.json), [web lockfile](../web/package-lock.json) and [extension lockfile](../extension/package-lock.json) give the exact package inventory. All installed lock entries matched their package.json versions and declared licenses. Counts include nested copies. An npm runtime dependency may be tree-shaken or have a types-only role. Use emitted files and upstream component evidence to decide what a binary carries.

| Scope | Installed lock entries by license | Uninstalled lock entries |
| --- | --- | --- |
| Web runtime | 6 total, MIT 3, ISC 1, OFL-1.1 2 | 0 |
| Web development | 235 total, MIT 188, MIT-0 2, Apache-2.0 17, BSD-2-Clause 7, BSD-3-Clause 3, ISC 12, BlueOak-1.0.0 4, CC-BY-4.0 1, CC0-1.0 1 | 50 MIT platform entries |
| Extension runtime | 23 total, MIT 8, ISC 2, OFL-1.1 1, Apache-2.0 2, BSD-3-Clause 10 | 0 |
| Extension development | 158 total, MIT 124, Apache-2.0 14, BSD-2-Clause 5, BSD-3-Clause 2, ISC 10, BlueOak-1.0.0 2, CC-BY-4.0 1 | 50 MIT platform entries |

- Both runtime graphs include React and React DOM 19.3.1 and Scheduler 0.28.0 (MIT), Lucide React 0.577.0 (ISC plus MIT terms for Feather-derived portions), and DM Sans 5.3.1 (OFL-1.1). Web also uses Fraunces 5.3.2 (OFL-1.1). See the [Lucide text](https://lucide.dev/license), [DM Sans](https://github.com/google/fonts/blob/main/ofl/dmsans/OFL.txt), [Fraunces](https://github.com/undercasetype/Fraunces/blob/master/OFL.txt) and [official OFL](https://openfontlicense.org/open-font-license-official-text/).
- Extension additions are ONNX Runtime Web and Common 1.31.1, platform 1.3.6, Node types 26.6.12 and undici-types 8.9.0 (MIT), guid-typescript 1.0.9 (ISC), FlatBuffers 25.9.23 and long 5.3.2 (Apache-2.0), and protobufjs 7.6.6 plus nine `@protobufjs` helpers (BSD-3-Clause). The installed WASM JavaScript entry source map includes ONNX Runtime Common code under the same pinned Microsoft MIT license. The map lists no external npm dependency sources. That is evidence for the JS entry only. Native WASM composition is a separate check.
- Development includes TypeScript 5.9.3 (Apache-2.0), Vite 7.3.8, React plugin 5.2.0, ESLint 10.17.0, typescript-eslint 8.76.0 and the declared type packages (MIT). Web adds Vitest 4.1.12, jsdom 28.1.0 and Testing Library DOM 10.4.1 and React 16.3.3 (MIT). The 50 lock-only records per project are optional esbuild/Rollup platform binaries and fsevents. If a distribution vendors tooling or its data, carry Blue Oak license text or link and CC-BY credit, license reference and modification indication as applicable. CC0 does not impose attribution. See [Blue Oak](https://blueoakcouncil.org/license/1.0.0) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

## Shipped assets and obligations

| Asset | Evidence and action |
| --- | --- |
| Extension JavaScript and WASM | Canonical ZIP includes the CPU SIMD threaded WASM, byte-identical to the installed 1.31.1 npm asset. Its 11 packaged notices match the installed nine texts and two checked-in Microsoft files. Preserve both pinned Microsoft documents. The upstream notice is a broad inventory for ONNX Runtime and includes components and terms that cannot be attributed to this WASM merely from presence in the list. Map the exact linked components to notices and any source or binary obligations before public binary distribution. Resolve applicability for guid-typescript and the protobuf helper notices if they enter the shipped payload. See the [release notice index](release/THIRD_PARTY_NOTICES.md), [upstream MIT](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/LICENSE) and [upstream notices](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/ThirdPartyNotices.txt). |
| Browser fonts | Two DM Sans WOFF2 files in the ZIP match the installed assets. The private ZIP includes the corresponding OFL and copyright. Local web `dist` contains DM Sans and Fraunces with no standalone notice copies. Before distributing the built website, include both exact installed Fontsource licenses and verify credits for bundled JS. OFL permits bundling, requires copyright/license retention, restricts sale of fonts by themselves and sets conditions on modified font names. |
| Logo and icons | The plane SVG in [web](../web/public/pilot.svg) and [extension](../extension/public/pilot.svg) is identical. The [extension icon PNGs](../extension/public/icons/) and inline crown artwork in the [shared board](../web/src/Board.tsx) have no separate tracked provenance or artwork grant. Confirm creator, source files, assignments and distribution terms. Keep Lucide/Feather credit for its corresponding glyphs and code. |
| Demo layouts and documentation media | [15 deterministic layouts](../extension/src/demo-puzzles.ts) are documented as original, with region strings only. The [README media provenance](release-readiness.md#readme-media) traces one GIF and two PNGs to local runs. Confirm rights to brand and inline artwork appearing in the media, clear the recordings for publication and review layout terms separately from reserved research data. FFmpeg was used to encode the GIF and no FFmpeg binary is in the candidate. |
| Trained models and datasets | Local inference-only PyTorch and ONNX exports have declared lineage and hashes. No model or dataset license is recorded. See [model distribution](model-distribution.md) for inputs, files and approvals. |

Permissive runtime dependencies do not by themselves bar the proposed Apache-2.0 first-party core. Preserve license boundaries for OFL fonts, covered MPL files and proprietary components if redistributed. Apache-2.0 introduces downstream compatibility issues for a combined GPL-2.0-only work. This audit does not identify such a combination in the Chrome payload. See the [ASF licensing FAQ](https://www.apache.org/foundation/license-faq).

## Repository publication review

A local, read-only Git/Python scan examined every unique reachable blob across 41 commits in the available local refs (832 blobs, 485 paths), plus commit messages, author and committer metadata, and the tracked file inventory at the audit baseline. Patterns covered common credential formats, private-key headers, quoted secret assignments, credentialed URLs, personal home paths and profile references. The scan printed categories and paths only. It was heuristic and did not examine ignored working files, unreachable objects, remote-only history or arbitrary secrets in images.

| Finding | Evidence and disposition |
| --- | --- |
| Credentials and private paths | No credential pattern or personal home path matched in scanned text or commit messages. Email-like matches were upstream notice contact text and URL-validation fixtures. Chrome manifest `key` supplies the extension's public identity and should be retained with the matching ID contract. See the [Chrome manifest key documentation](https://developer.chrome.com/docs/extensions/reference/manifest/key). |
| Personal information in history | Three distinct author/committer email values, two direct addresses and one GitHub noreply. Names are present in Git metadata. Owner approval is needed before publishing that history. The values are omitted here. |
| Local configuration and browser profiles | No tracked editor settings, profile payload, environment file or private signing-key file in reachable snapshots. The profile reference in the idle check is test code. The working tree contains an untracked `.vscode/settings.json`, which the ignore rules allow Git to surface. Exclude it from publication unless separately reviewed and approved. |
| Experimental artifacts and private notes | Research reports and machine specifications are tracked. Confirm their publication scope. The tracked [puzzle exclusion list](../src/puzzle_pilot/api/excluded.txt) is intentional runtime data for preventing benchmark reuse. No trained checkpoints, raw dataset shards, browser profiles, release ZIPs, or raw benchmark recordings were found in reachable trees. Checked-in images are the media and icon assets listed above. Visual review of the two screenshots and all 36 GIF frames showed product UI. The PNGs contain only image chunks. |

## Decisions before distribution

1. Approve the core license, rights holder and source scope. Decide if existing Git identity metadata may be made public and confirm a private vulnerability intake channel.
2. Establish and record ownership and permitted uses for the logo, inline crown, media and generated layouts. Clear model and dataset lineage and approve artifact-specific terms before any weight distribution.
3. Complete the binary-specific notice mapping, including built website font/JS notices for any hosted web build. Treat the private ZIP as a fixed historical candidate. Package any approved public payload as a separately verified build.
