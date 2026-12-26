"""Build and audit the private Chrome release from the pinned local exports."""

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
import zlib
from importlib.metadata import version
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"
RELEASE = ROOT / "release"
EVIDENCE = ROOT / "experiments/phase10g"
PERMISSIONS = {
    "activeTab": "Temporary toolbar grant for capture and the local Play adapter",
    "scripting": "Inspect the selected loopback document and install the guarded Play adapter",
    "sidePanel": "Show the agent in Chrome's side panel",
}
MODELS = {
    "V2-D": (
        "da4ba983016a0dcb9322531e68e33f3494a9e4f0565d9088c92b79c0e664790f",
        "62d5909fa12b45c325f56e32cc5c1706a13a247aae56f3622919ae19603f6291",
        1230164,
        "Phase 6C supervised V2-D, final seed 42, evaluated in Phase 6D",
    ),
    "RL-P2": (
        "7d6c007f41d9d8b56091bfa2b7fe0c740bb96aa39670bbd7dea2505c4a6cd7f8",
        "64753267f4b25f178b58185d473c9f062fa5a0a42b9eafce39f52bde6ba6785a",
        1230165,
        "Phase 7F pretrained PPO candidate, seed 42 at cycle 60, evaluated in Phase 7G",
    ),
}
DOCS = ("INSTALL.md", "PRIVACY.md", "MODEL_CARD.md", "THIRD_PARTY_NOTICES.md")
LICENSE_PACKAGES = {
    "react": "LICENSE",
    "react-dom": "LICENSE",
    "scheduler": "LICENSE",
    "lucide-react": "LICENSE",
    "@fontsource-variable/dm-sans": "LICENSE",
    "flatbuffers": "LICENSE",
    "long": "LICENSE",
    "platform": "LICENSE",
    "protobufjs": "LICENSE",
}


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
    )


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, encoding="utf8").strip()


def model_manifest(extension):
    metadata = json.loads((extension / "models/metadata.json").read_text("utf8"))
    require(metadata.keys() == MODELS.keys(), "Unexpected browser metadata inventory")
    models = {}
    for name, (sha, tensors, size, source) in MODELS.items():
        path = extension / f"models/{name}.onnx"
        info = dict(
            dtype="float32",
            opset=18,
            sha256=sha,
            bytes=size,
            input=["B", 10, "N", "N"],
            output=["B", "N**2"],
        )
        require(path.stat().st_size == size and digest(path) == sha, f"Unexpected {name} bytes")
        require(metadata[name] == info, f"Unexpected {name} runtime metadata")
        graph = onnx.load(path, load_external_data=False)
        onnx.checker.check_model(graph, full_check=True)
        require(
            {x.key: x.value for x in graph.metadata_props}
            == dict(actor=name, schema="1", tensor_sha256=tensors)
            and [(op.domain, op.version) for op in graph.opset_import] == [("", 18)],
            f"Unexpected {name} graph identity or opset",
        )
        for values, label, shape in (
            (graph.graph.input, "features", info["input"]),
            (graph.graph.output, "logits", info["output"]),
        ):
            require(len(values) == 1 and values[0].name == label, f"{name} must be actor-only")
            tensor = values[0].type.tensor_type
            require(
                tensor.elem_type == onnx.TensorProto.FLOAT
                and [dim.dim_param or dim.dim_value for dim in tensor.shape.dim] == shape,
                f"Unexpected {name} tensor shape or dtype",
            )
        parameters = graph.graph.initializer
        require(
            sum(math.prod(t.dims) for t in parameters) == 301889
            and all(
                t.name.startswith(("stem.", "trunk.", "head."))
                and t.data_type == onnx.TensorProto.FLOAT
                and t.data_location != onnx.TensorProto.EXTERNAL
                for t in parameters
            ),
            f"Unexpected {name} parameters",
        )
        models[name] = dict(
            **info,
            tensor_sha256=tensors,
            provenance=source,
            parameters=301889,
            actor_only=True,
            resource=f"extension/models/{name}.onnx",
        )
    return dict(
        schema=1,
        sizes=list(range(4, 9)),
        actors=models,
        runtime_metadata="extension/models/metadata.json",
    )


def audit_build(extension):
    manifest = json.loads((extension / "manifest.json").read_text("utf8"))
    require(
        set(manifest)
        == {
            "manifest_version",
            "name",
            "version",
            "version_name",
            "minimum_chrome_version",
            "content_security_policy",
            "key",
            "permissions",
            "action",
            "background",
            "side_panel",
            "commands",
            "icons",
        }
        and manifest["manifest_version"] == 3
        and set(manifest["permissions"]) == PERMISSIONS.keys(),
        "Production manifest changed. Review its permissions and entry points before packaging.",
    )
    policy = manifest["content_security_policy"]["extension_pages"]
    require(
        policy == "script-src 'self' 'wasm-unsafe-eval'; object-src 'none'; "
        "connect-src 'self' data:; worker-src 'self'",
        "Unexpected extension CSP",
    )
    required = {
        "manifest.json",
        "panel.html",
        "panel.js",
        "worker.js",
        "content.js",
        "demo.html",
        "demo.js",
        "pilot.svg",
        "models/metadata.json",
        *(f"models/{name}.onnx" for name in MODELS),
        *manifest["icons"].values(),
    }
    files = {p.relative_to(extension).as_posix() for p in extension.rglob("*") if p.is_file()}
    assets = files - required
    require(
        required <= files
        and all(
            re.fullmatch(r"assets/[a-zA-Z0-9_.-]+\.(?:js|css|wasm|woff2)", asset)
            and "diagnostic" not in asset
            for asset in assets
        ),
        "Unexpected or missing production files",
    )
    (wasm,) = sorted(extension.glob("assets/*.wasm"))
    installed_wasm = EXT / "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm"
    require(
        digest(wasm) == digest(installed_wasm) and wasm.read_bytes()[:4] == b"\0asm",
        "Unexpected WASM",
    )
    for file in extension.rglob("*"):
        if file.suffix in (".js", ".html", ".css", ".json"):
            # Emscripten sets this home inside its own virtual filesystem.
            data = file.read_bytes().replace(b"/home/web_user", b"")
            require(
                not re.search(
                    rb"(?i)(?:[a-z]:[\\/]+users[\\/]|/home/[^/]+/|sourceMappingURL=)", data
                ),
                f"Local path or source map in {file.name}",
            )
    return manifest, wasm


def license_inventory(stage):
    lock = json.loads((EXT / "package-lock.json").read_text("utf8"))["packages"]
    installed = EXT / "node_modules"
    notices = stage / "licenses"
    notices.mkdir()
    for name, license_file in LICENSE_PACKAGES.items():
        shutil.copyfile(installed / name / license_file, notices / (name.split("/")[-1] + ".txt"))
    for file in (EXT / "legal").glob("*.txt"):
        shutil.copyfile(file, notices / file.name)
    require(
        all(
            (notices / name).is_file()
            for name in (
                "onnxruntime-LICENSE.txt",
                "onnxruntime-ThirdPartyNotices.txt",
            )
        ),
        "Missing pinned upstream notices",
    )
    versions = {}
    for address, spec in lock.items():
        if (
            address
            and (installed / address.removeprefix("node_modules/") / "package.json").is_file()
        ):
            local = json.loads((EXT / address / "package.json").read_text("utf8"))
            require(
                local["version"] == spec["version"],
                f"Installed dependency differs from lock: {address}",
            )
            versions[address.removeprefix("node_modules/")] = local["version"]
    return versions


def inventory(folder):
    return [
        dict(
            path=file.relative_to(folder).as_posix(), bytes=file.stat().st_size, sha256=digest(file)
        )
        for file in sorted(folder.rglob("*"))
        if file.is_file()
    ]


def zip_release(stage, archive, name):
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
        for row in inventory(stage):
            path = row["path"]
            member = zipfile.ZipInfo(f"{name}/{path}", (1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            zipped.writestr(
                member,
                (stage / path).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )


def package(output, evidence):
    start = time.perf_counter()
    require(
        (ROOT / "web/node_modules/react/package.json").is_file(),
        "Install the web lockfile dependencies before type-checking the shared Play grid.",
    )
    source = json.loads((EXT / "public/manifest.json").read_text("utf8"))
    name = f"PuzzlePilot-v{source['version_name']}"
    folder, archive = output / name, output / f"{name}.zip"
    require(
        not folder.exists() and not archive.exists(),
        f"Release exists in {output}. Use another output directory.",
    )
    require(
        re.fullmatch(r"\d+\.\d+\.\d+-rc\.\d+", source["version_name"]), "Unexpected release label"
    )
    revision = command("git", "rev-parse", "HEAD")
    status = command("git", "status", "--porcelain=v1", "--untracked-files=all").splitlines()
    output.mkdir(parents=True, exist_ok=True)
    npm = "npm.cmd" if platform.system() == "Windows" else "npm"
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary) / name
        staging.mkdir()
        extension = staging / "extension"
        build = time.perf_counter()
        subprocess.run(
            [
                npm,
                "--prefix",
                "extension",
                "run",
                "build:release",
                "--",
                "--outDir",
                str(extension),
            ],
            cwd=ROOT,
            check=True,
        )
        build_seconds = time.perf_counter() - build
        manifest, wasm = audit_build(extension)
        models = model_manifest(extension)
        models["wasm"] = str(wasm.relative_to(staging).as_posix())
        write(staging / "model_manifest.json", models)
        for doc in DOCS:
            shutil.copyfile(ROOT / "docs/release" / doc, staging / doc)
        versions = license_inventory(staging)
        lines = [f"{row['sha256']}  {row['path']}" for row in inventory(staging)]
        (staging / "SHA256SUMS.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf8", newline="\n"
        )
        items = inventory(staging)
        candidate = Path(temporary) / archive.name
        zip_release(staging, candidate, name)
        staging.rename(folder)
        candidate.rename(archive)
    write(evidence / "file_inventory.json", items)
    write(
        evidence / "release_manifest.json",
        dict(
            release=name,
            version=manifest["version"],
            version_name=manifest["version_name"],
            minimum_chrome=manifest["minimum_chrome_version"],
            source_revision=revision,
            source_status=status,
            lockfile_sha256={
                workspace: digest(ROOT / workspace / "package-lock.json")
                for workspace in ("extension", "web")
            },
            models=models,
            build_dependencies=versions,
            node=command("node", "--version"),
            npm=command(npm, "--version"),
            python=platform.python_version(),
            onnx=version("onnx"),
            zlib=zlib.ZLIB_RUNTIME_VERSION,
            build_seconds=build_seconds,
            packaging_seconds=time.perf_counter() - start,
            unpacked_bytes=sum(x["bytes"] for x in items),
            compressed_bytes=archive.stat().st_size,
            zip_sha256=digest(archive),
            file_count=len(items),
        ),
    )
    write(
        evidence / "permission_review.json",
        dict(
            permissions=PERMISSIONS,
            host_permissions=[],
            optional_permissions=[],
            external_messaging=False,
            web_accessible_resources=[],
            content_security_policy=manifest["content_security_policy"],
            browser_cookies=False,
            browser_history=False,
            remote_executable_code=False,
            remote_inference=False,
            screenshot_persistence=False,
            analytics=False,
            persistent_data=["Panel theme in extension localStorage"],
        ),
    )
    print(archive)
    print("ZIP SHA-256:", digest(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RELEASE)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    package(args.output.resolve(), args.evidence.resolve())
