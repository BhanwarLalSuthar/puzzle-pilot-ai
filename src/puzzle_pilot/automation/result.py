"""Structured browser episode outcomes and timings."""

from dataclasses import asdict, dataclass, field
from enum import StrEnum


class Outcome(StrEnum):
    SOLVED = "solved"
    ALREADY_SOLVED = "already_solved"
    DEAD_END = "dead_end"
    UNSOLVABLE = "unsolvable"
    SEARCH_LIMIT = "search_limit"
    INVALID_PLAN = "invalid_plan"
    SERVICE_UNAVAILABLE = "service_unavailable"
    LAUNCH_FAILED = "launch_failed"
    DISCONNECTED = "disconnected"
    BROWSER_ERROR = "browser_error"
    MALFORMED_BOARD = "malformed_board"
    STALE_PUZZLE = "stale_puzzle"
    STATE_MISMATCH = "state_mismatch"
    TIMEOUT = "timeout"


class AgentError(Exception):
    def __init__(self, outcome: Outcome, detail: str) -> None:
        super().__init__(detail)
        self.outcome = outcome


@dataclass(slots=True)
class EpisodeResult:
    size: int
    seed: int | None = None
    outcome: Outcome = Outcome.BROWSER_ERROR
    detail: str = ""
    puzzle_id: str | None = None
    fingerprint: str | None = None
    startup_ms: float | None = None
    context_ms: float | None = None
    generation_ms: float | None = None
    extraction_ms: float = 0.0
    reconstruction_ms: float = 0.0
    solving_ms: float | None = None
    execution_ms: float = 0.0
    verification_ms: list[float] = field(default_factory=list)
    total_ms: float | None = None
    attempted_clicks: int = 0
    confirmed_placements: int = 0
    invalid_actions: int = 0
    unexpected_removals: int = 0
    state_mismatches: int = 0
    timeouts: int = 0
    recovered_timeouts: int = 0
    completion_dialog: bool = False
    observations: list[dict] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    artifact_errors: list[str] = field(default_factory=list)

    episode_id: str = ""
    mode: str = "classical"
    model: str | None = None
    sampling_seed: int | None = None
    temperature: float | None = None
    decisions: list[dict] = field(default_factory=list)
    planning: dict = field(default_factory=dict)
    click_ms: list[float] = field(default_factory=list)
    neural_calls: int = 0
    encoding_ms: float = 0.0
    inference_ms: float = 0.0

    @property
    def completed(self) -> bool:
        return self.outcome in (Outcome.SOLVED, Outcome.ALREADY_SOLVED)

    def as_dict(self) -> dict:
        return {**asdict(self), "completed": self.completed}
