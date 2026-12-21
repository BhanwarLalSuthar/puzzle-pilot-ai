"""Single-process loopback API. Generation runs outside the session lock."""

from collections import OrderedDict
from collections.abc import Callable
from logging import getLogger
from os import environ
from secrets import token_urlsafe
from threading import BoundedSemaphore, Lock
from time import monotonic

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .game import Game, generate_board
from .lab import ModelUnavailable, Recording, catalog, lab
from .vision import router as vision_router

WEB_PORT = int(environ.get("PUZZLEPILOT_WEB_PORT", "5173"))
ORIGINS = [f"http://localhost:{WEB_PORT}", f"http://127.0.0.1:{WEB_PORT}"]
EXTENSION = "chrome-extension://joeoecaplfjmgkmfpopjpfoeloelflhp"
logger = getLogger(__name__)
app = FastAPI(title="PuzzlePilot", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"])
sessions: OrderedDict[str, Game] = OrderedDict()
lock = Lock()
generation_slots = BoundedSemaphore(2)
lab_slots = BoundedSemaphore(3)
app.include_router(vision_router(lab_slots))
CAPACITY = 128
SESSION_IDLE_SECONDS = 3600
PUZZLE = "/api/puzzles/{puzzle_id}"


@app.middleware("http")
async def local_only(request: Request, call_next: Callable) -> Response:
    origin = request.headers.get("origin")
    vision_client = origin == EXTENSION and request.url.path.startswith("/api/v1/vision/")
    if origin is not None and origin not in ORIGINS and not vision_client:
        return JSONResponse({"detail": "Only the local app origin is allowed."}, status_code=403)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled local API error")
        response = JSONResponse({"detail": "Unexpected local API error."}, status_code=500)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> Response:
    # Echo field locations rather than rejected values, which can include non-finite
    # numbers that cannot be serialized as JSON.
    fields = ", ".join(dict.fromkeys(".".join(map(str, error["loc"])) for error in exc.errors()))
    return JSONResponse({"detail": f"Invalid request fields ({fields})."}, status_code=422)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Create(Payload):
    size: int = Field(ge=4, le=8)
    seed: int | None = Field(default=None, ge=0, lt=2**64)


class Change(Payload):
    revision: int = Field(ge=0)


class Toggle(Change):
    row: int = Field(ge=0, le=7)
    col: int = Field(ge=0, le=7)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/puzzles", status_code=201)
def create(body: Create) -> dict:
    if not generation_slots.acquire(blocking=False):
        raise HTTPException(503, "Puzzle generator busy. Try again shortly.")
    try:
        board = generate_board(body.size, body.seed)
    except RuntimeError as exc:
        logger.warning("Puzzle generation failed for size %s", body.size)
        raise HTTPException(503, "Could not prepare a puzzle. Try a new puzzle.") from exc
    finally:
        generation_slots.release()
    with lock:
        now = monotonic()
        expire_sessions(now)
        puzzle_id = token_urlsafe(24)
        game = Game(board, last_seen=now)
        sessions[puzzle_id] = game
        if len(sessions) > CAPACITY:
            sessions.popitem(last=False)
        return game.snapshot(puzzle_id)


def expire_sessions(now: float) -> None:
    """Discard idle sessions in access order while the caller holds the lock."""
    while sessions and next(iter(sessions.values())).last_seen <= now - SESSION_IDLE_SECONDS:
        sessions.popitem(last=False)


def lookup(puzzle_id: str, body: Change | Recording | None) -> Game:
    """Caller holds the session lock while using the returned game."""
    now = monotonic()
    expire_sessions(now)
    game = sessions.get(puzzle_id)
    if game is None:
        raise HTTPException(404, "Session expired. Start a new puzzle.")
    if body is not None and game.revision != body.revision:
        raise HTTPException(409, "Board changed. Refresh the position.")
    game.last_seen = now
    sessions.move_to_end(puzzle_id)
    return game


@app.get("/api/lab")
def solvers() -> dict:
    return catalog()


@app.post(PUZZLE + "/lab")
def record(puzzle_id: str, body: Recording) -> dict:
    with lock:
        board = lookup(puzzle_id, body).board.copy()
        if board.size != body.size:
            raise HTTPException(409, "Puzzle size changed.")
    if not lab_slots.acquire(blocking=False):
        raise HTTPException(503, "Lab busy. Try again shortly.")
    try:
        traces = lab.record(board, body)
    except ModelUnavailable as exc:
        logger.warning("%s (%s)", exc, type(exc.__cause__).__name__)
        raise HTTPException(503, str(exc)) from exc
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        logger.exception("Lab recording failed for %s", body.solvers)
        raise HTTPException(503, "Could not prepare the recording. Try again.") from exc
    finally:
        lab_slots.release()
    with lock:
        lookup(puzzle_id, body)
    return dict(id=puzzle_id, revision=body.revision, traces=traces)


def access(
    puzzle_id: str, body: Change | None = None, apply: Callable[[Game], None] | None = None
) -> dict:
    """Make lookup, compare, mutate and snapshot one atomic operation."""
    with lock:
        game = lookup(puzzle_id, body)
        if apply:
            try:
                apply(game)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return game.snapshot(puzzle_id)


@app.get(PUZZLE)
def read(puzzle_id: str) -> dict:
    return access(puzzle_id)


@app.post(PUZZLE + "/actions")
def toggle(puzzle_id: str, body: Toggle) -> dict:
    return access(puzzle_id, body, lambda game: game.toggle(body.row, body.col))


@app.post(PUZZLE + "/undo")
def undo(puzzle_id: str, body: Change) -> dict:
    return access(puzzle_id, body, Game.undo)


@app.post(PUZZLE + "/redo")
def redo(puzzle_id: str, body: Change) -> dict:
    return access(puzzle_id, body, Game.redo)


@app.post(PUZZLE + "/reset")
def reset(puzzle_id: str, body: Change) -> dict:
    return access(puzzle_id, body, Game.reset)
