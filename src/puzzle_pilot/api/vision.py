"""Loopback screenshot upload adapter. Vision dependencies are optional for Play."""

from asyncio import timeout
from base64 import b64encode
from dataclasses import asdict
from importlib.util import find_spec
from threading import BoundedSemaphore

import torch
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.evaluation.inference_artifact import FILES
from puzzle_pilot.search.actors import MODES, PROFILE, ROOT, classical_config
from puzzle_pilot.search.policy import EXPORTS

PREFIX = "/api/v1/vision"
slots = BoundedSemaphore(1)
UPLOAD_SECONDS = 15


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    solver: str = "classical"
    device: str = "cpu"
    sampling_seed: int | None = Field(default=None, ge=0, lt=2**53)
    temperature: float | None = Field(default=None, ge=0.1, le=5)
    overlay: str = "none"
    numbered: bool = True


def error(code: str, detail: str, status: int) -> JSONResponse:
    return JSONResponse(dict(error=code, detail=detail), status_code=status)


def models() -> dict:
    result = {}
    for name, (folder, pin) in EXPORTS.items():
        path = ROOT / "artifacts" / folder
        try:
            ready = all((path / file).is_file() for file in FILES) and (
                sha256_file(path / "checksums.json") == pin
            )
        except OSError:
            ready = False
        result[name] = dict(available=ready, manifest_sha256=pin, directory=f"artifacts/{folder}")
    return result


def router(work_slots: BoundedSemaphore) -> APIRouter:
    api = APIRouter(prefix=PREFIX)

    @api.get("/capabilities")
    def capabilities() -> dict:
        enabled = find_spec("cv2") is not None
        limits = None
        if enabled:
            from puzzle_pilot.vision.solution.image_io import MAX_BYTES, MAX_PIXELS, MAX_SIDE

            limits = dict(
                upload_bytes=MAX_BYTES,
                max_dimension=MAX_SIDE,
                max_pixels=MAX_PIXELS,
                concurrent_uploads=1,
                upload_seconds=UPLOAD_SECONDS,
            )
        return dict(
            api_version="v1",
            operations=["observe", "step", "solve"],
            vision_available=enabled,
            image_formats=["image/png", "image/jpeg"],
            board_sizes=list(range(4, 9)),
            solvers=MODES,
            models=models(),
            limits=limits,
            search_limits=asdict(classical_config(PROFILE).limits),
            devices=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
            recognition_scope="One complete, upright, unobstructed local Play screenshot.",
            recognition_limitations=[
                "JPEG compression and resizing may cause rejection or error.",
                "Replay verifies the recognized position only.",
            ],
        )

    @api.post("/observe")
    @api.post("/step")
    @api.post(
        "/solve",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    kind: {"schema": {"type": "string", "format": "binary"}}
                    for kind in ("image/png", "image/jpeg")
                },
            }
        },
    )
    async def upload(request: Request) -> JSONResponse:
        if not slots.acquire(blocking=False):
            return error("BUSY", "Vision is busy. Try again shortly.", 503)
        if not work_slots.acquire(blocking=False):
            slots.release()
            return error("BUSY", "Local inference is busy. Try again shortly.", 503)
        try:
            if find_spec("cv2") is None:
                return error(
                    "VISION_UNAVAILABLE", "Install the vision extra to process screenshots.", 503
                )
            from puzzle_pilot.vision.solution import SolveOptions, solve_image
            from puzzle_pilot.vision.solution.annotation import Overlay
            from puzzle_pilot.vision.solution.image_io import FORMATS, MAX_BYTES, ImageInputError

            try:
                values = request.query_params
                if len(values.multi_items()) != len(values):
                    raise ValueError("Use each query option once.")
                settings = Settings.model_validate(dict(values))
                options = SolveOptions(
                    settings.device,
                    settings.sampling_seed,
                    settings.temperature,
                    Overlay(settings.overlay),
                    settings.numbered,
                )
                operation = request.url.path.rsplit("/", 1)[1]
                options.validate(settings.solver, operation)
                if operation == "observe" and values:
                    raise ValueError("Observation takes only an image.")
            except ValidationError:
                return error("INVALID_OPTIONS", "Invalid vision query options.", 422)
            except ValueError as exc:
                return error("INVALID_OPTIONS", str(exc), 422)

            media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            length = request.headers.get("content-length")
            if length is not None and length.isascii() and length.isdecimal():
                if len(length) > 12 or int(length) > MAX_BYTES:
                    return error("UPLOAD_TOO_LARGE", "Image exceeds the byte limit.", 413)
                if int(length) == 0:
                    return error("MISSING_IMAGE", "Provide a PNG or JPEG image.", 422)
            if media_type not in FORMATS:
                return error(
                    "UNSUPPORTED_FORMAT", "Use an image/png or image/jpeg request body.", 415
                )
            body = bytearray()
            try:
                async with timeout(UPLOAD_SECONDS):
                    async for chunk in request.stream():
                        if len(chunk) > MAX_BYTES - len(body):
                            return error("UPLOAD_TOO_LARGE", "Image exceeds the byte limit.", 413)
                        body.extend(chunk)
            except TimeoutError:
                return error("UPLOAD_TIMEOUT", "Image upload took too long.", 408)
            except ClientDisconnect:
                return error("UPLOAD_INTERRUPTED", "Image upload was interrupted.", 400)

            def process() -> JSONResponse:
                try:
                    result = solve_image(
                        bytes(body),
                        settings.solver,
                        options,
                        media_type=media_type,
                        operation=operation,
                    )
                except ImageInputError as exc:
                    return error(exc.code, str(exc), exc.http_status)
                payload = result.to_dict()
                payload["api_version"] = "v1"
                if result.annotation_png is not None:
                    payload["annotation"] = dict(
                        media_type="image/png",
                        base64=b64encode(result.annotation_png).decode("ascii"),
                    )
                status = 503 if result.solver_status == "MODEL_UNAVAILABLE" else 200
                return JSONResponse(payload, status_code=status)

            return await run_in_threadpool(process)
        finally:
            work_slots.release()
            slots.release()

    return api
