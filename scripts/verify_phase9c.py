"""Verify real loopback upload behavior, CLI parity and frozen model identities."""

import argparse
import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, perf_counter, sleep

import httpx

from capture_phase9c import CAPTURES, REPORT, ROOT, digest
from puzzle_pilot.automation.browser import local_origin  # noqa: E402
from puzzle_pilot.evaluation.held_out_run import model_fingerprint  # noqa: E402
from puzzle_pilot.search.policy import EXPORTS, Policy  # noqa: E402
from puzzle_pilot.vision.solution import SolveOptions, solve_image  # noqa: E402
from puzzle_pilot.vision.solution.image_io import MAX_BYTES, PNG  # noqa: E402

VISION = "/api/v1/vision"
HEADERS = {"content-type": "image/png"}


def canonical(data):
    return {
        k: v
        for k, v in data.items()
        if k not in {"api_version", "request_id", "timings_ms", "statistics"}
    }


def verify_clean_source(data: bytes) -> dict:
    """Run the CLI from copied sources with no datasets, experiments or exports."""
    with TemporaryDirectory() as temporary:
        path = Path(temporary)
        shutil.copytree(ROOT / "src", path / "src", ignore=shutil.ignore_patterns("__pycache__"))
        profile = Path("configs/search/phase7h2.json")
        script = Path("scripts/solve_screenshot.py")
        for relative in (profile, script):
            target = path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        image = path / "fixture.png"
        image.write_bytes(data)
        command = [sys.executable, "-S", "-c"]
        site_path = Path(sys.prefix) / (
            "Lib/site-packages"
            if os.name == "nt"
            else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        )
        bootstrap = (
            "import runpy, sys; "
            f"sys.path.append({str(site_path)!r}); "
            f"sys.argv = [{str(script)!r}, '--image', 'fixture.png']; "
            f"runpy.run_path({str(script)!r}, run_name='__main__')"
        )
        result = subprocess.run([*command, bootstrap], cwd=path, capture_output=True, text=True)
        assert result.returncode == 0 and "VERIFIED" in result.stdout, result.stderr
        return dict(classical="VERIFIED", ignored_runtime_inputs_present=False)


def upload(client, data, query="", headers=HEADERS):
    return client.post(VISION + "/solve" + query, content=data, headers=headers)


def missing_model(data):
    with TemporaryDirectory() as directory:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        command = (
            "from pathlib import Path; import os, uvicorn; "
            "from puzzle_pilot.api import vision; from puzzle_pilot.search import actors; "
            "actors.ROOT = vision.ROOT = Path(os.environ['PHASE9C_EMPTY_EXPORT_ROOT']); "
            f"uvicorn.run('puzzle_pilot.api.app:app',host='127.0.0.1',port={port})"
        )
        env = dict(os.environ, PHASE9C_EMPTY_EXPORT_ROOT=directory, PYTHONPATH=str(ROOT / "src"))
        with (
            subprocess.Popen(
                [sys.executable, "-c", command],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process,
            httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client,
        ):
            try:
                deadline = monotonic() + 25
                while monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Temporary API exited before becoming available")
                    try:
                        if client.get("/api/health").is_success:
                            break
                    except httpx.ConnectError:
                        sleep(0.1)
                caps = client.get(VISION + "/capabilities").json()
                assert all(not m["available"] for m in caps["models"].values())
                result = upload(client, data, "?solver=rl-greedy")
                assert (
                    result.status_code == 503
                    and result.json()["solver_status"] == "MODEL_UNAVAILABLE"
                )
                assert upload(client, data).json()["verification_status"] == "VERIFIED"
                return result.json()["solver_status"]
            finally:
                process.terminate()
                process.wait(timeout=10)


def concurrent_upload(client, data):
    held = Event()
    release = Event()

    def chunks():
        yield data[:64]
        held.set()
        if not release.wait(8):
            raise TimeoutError("Verification did not release the held upload")
        yield data[64:]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(upload, client, chunks())
        try:
            assert held.wait(5)
            deadline = monotonic() + 5
            while True:
                busy = upload(client, b"")
                if busy.status_code == 503 or monotonic() > deadline:
                    break
                sleep(0.025)
            assert busy.status_code == 503 and busy.json()["error"] == "BUSY"
            start = perf_counter()
            assert client.get("/api/health").json() == {"status": "ok"}
            health_ms = (perf_counter() - start) * 1000
            play = client.post("/api/puzzles", json={"size": 4, "seed": 42})
            assert play.status_code == 201
            assert client.get("/api/puzzles/" + play.json()["id"]).is_success
            assert not pending.done()
        finally:
            release.set()
        done = pending.result()
        assert done.status_code == 200 and done.json()["verification_status"] == "VERIFIED"
    return dict(busy=busy.status_code, completed=done.status_code, health_ms=health_ms, play=201)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8011")
    url = local_origin(parser.parse_args().api)
    path = CAPTURES / "play-4-00-empty.png"
    png = path.read_bytes()
    jpg = (CAPTURES / "play-4-00-empty-jpeg90.jpg").read_bytes()
    evidence = {}
    with (
        httpx.Client(base_url=url, trust_env=False, timeout=10) as client,
        TemporaryDirectory() as folder,
    ):
        caps = client.get(VISION + "/capabilities").json()
        assert caps["vision_available"] and all(m["available"] for m in caps["models"].values())
        evidence["capabilities"] = caps
        for label, data, query, headers, status, key, expected in (
            ("png", png, "", HEADERS, 200, "verification_status", "VERIFIED"),
            (
                "jpeg",
                jpg,
                "",
                {"content-type": "image/jpeg"},
                200,
                "verification_status",
                "VERIFIED",
            ),
            ("missing", b"", "", HEADERS, 422, "error", "MISSING_IMAGE"),
            ("corrupt", PNG + b"x" * 32, "", HEADERS, 422, "error", "MALFORMED_IMAGE"),
            ("unsupported", b"GIF89a", "", HEADERS, 415, "error", "UNSUPPORTED_FORMAT"),
            ("oversized", b"x" * (MAX_BYTES + 1), "", HEADERS, 413, "error", "UPLOAD_TOO_LARGE"),
            (
                "chunked oversized",
                iter([b"x" * (MAX_BYTES // 2)] * 3),
                "",
                HEADERS,
                413,
                "error",
                "UPLOAD_TOO_LARGE",
            ),
            (
                "multiple",
                (CAPTURES / "multiple.png").read_bytes(),
                "",
                HEADERS,
                200,
                "geometry_status",
                "MULTIPLE_CANDIDATES",
            ),
            ("solver", png, "?solver=nope", HEADERS, 422, "error", "INVALID_OPTIONS"),
            (
                "nonfinite",
                png,
                "?solver=rl-sampled&temperature=NaN",
                HEADERS,
                422,
                "error",
                "INVALID_OPTIONS",
            ),
            (
                "already solved",
                (CAPTURES / "play-4-00-solved.png").read_bytes(),
                "",
                HEADERS,
                200,
                "solver_status",
                "ALREADY_SOLVED",
            ),
        ):
            result = upload(client, data, query, headers)
            assert (result.status_code, result.json().get(key)) == (status, expected), (
                label,
                result.text,
            )
            evidence[label] = dict(http=status, outcome=expected)
        annotated = upload(client, png, "?overlay=solution").json()
        assert annotated["annotation"]["media_type"] == "image/png"
        assert "annotation" not in upload(client, png).json()
        evidence["annotations"] = "optional PNG"
        for mode, query, flags, options in (
            ("classical", "", [], SolveOptions()),
            (
                "rl-sampled",
                "?solver=rl-sampled&sampling_seed=123",
                ["--solver", "rl-sampled", "--sampling-seed", "123"],
                SolveOptions(sampling_seed=123),
            ),
        ):
            local = canonical(json.loads(json.dumps(solve_image(png, mode, options).to_dict())))
            remote = canonical(upload(client, png, query).json())
            spaced = Path(folder) / "test image.png"
            spaced.write_bytes(png)
            output = Path(folder) / "test result.json"
            run = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/solve_screenshot.py"),
                    "--image",
                    str(spaced),
                    "--json",
                    str(output),
                    *flags,
                ],
                capture_output=True,
                text=True,
            )
            assert run.returncode in (0, 4), run.stderr
            cli = canonical(json.loads(output.read_bytes()))
            assert local == remote == cli
            evidence[mode + " parity"] = True
        evidence["concurrency"] = concurrent_upload(client, png)
        blocked = upload(client, png, headers=dict(HEADERS, origin="https://example.invalid"))
        assert blocked.status_code == 403
        evidence["external origin rejected"] = True
        if "cuda" in caps["devices"]:
            evidence["cuda_smoke"] = {}
            for mode in ("supervised-hybrid", "rl-hybrid"):
                response = upload(client, png, f"?solver={mode}&device=cuda")
                actual = response.json()
                assert response.status_code == 200 and actual["verification_status"] == "VERIFIED"
                evidence["cuda_smoke"][mode] = dict(
                    status=actual["verification_status"],
                    device=actual["device"],
                    model=actual["model"]["name"],
                )
    evidence["missing_weights"] = missing_model(png)
    evidence["source_only_runtime"] = verify_clean_source(png)
    evidence["models"] = {}
    before = json.loads((ROOT / "logs/phase9c-models-before.json").read_text(encoding="utf-8-sig"))
    assert len(before) == 10
    for row in before:
        assert digest(Path(row["Path"]).read_bytes()) == row["Hash"].lower()
    for name, (folder, pin) in EXPORTS.items():
        model = Policy.load(name, root=ROOT / "artifacts")
        actual = model_fingerprint(model.model)
        recorded = json.loads((ROOT / "artifacts" / folder / "model_config.json").read_bytes())
        assert actual == recorded["tensor_sha256"]
        evidence["models"][name] = dict(manifest_sha256=pin, tensor_sha256=actual)
    evidence["export_files_unmodified"] = len(before)
    (REPORT / "verification.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf8"
    )
    print("Passed HTTP upload, busy, health, CLI/library parity and model integrity checks")


if __name__ == "__main__":
    main()
