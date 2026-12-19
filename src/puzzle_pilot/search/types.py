"""Configuration and observations for a single search."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class Strategy(StrEnum):
    GREEDY = "greedy"
    TOP_K = "top_k"
    FULL = "full"
    BEAM = "beam"
    HYBRID = "hybrid"
    CLASSICAL = "classical"


class Status(StrEnum):
    SOLVED = "SOLVED"
    PROVEN_UNSOLVABLE = "PROVEN_UNSOLVABLE"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    RESTRICTED_SEARCH_EXHAUSTED = "RESTRICTED_SEARCH_EXHAUSTED"


@dataclass(frozen=True, slots=True)
class Limits:
    """None removes a limit. A zero allowance forbids the corresponding operation."""

    expanded: int | None = None
    generated: int | None = None
    evaluations: int | None = None
    backtracks: int | None = None
    seconds: float | None = None
    table_capacity: int | None = None

    def __post_init__(self) -> None:
        for name in ("expanded", "generated", "evaluations", "backtracks", "table_capacity"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.seconds is not None and (
            type(self.seconds) not in (float, int) or not isfinite(self.seconds) or self.seconds < 0
        ):
            raise ValueError("seconds must be finite and nonnegative or None")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    strategy: Strategy = Strategy.GREEDY
    k: int | None = None
    width: int = 4
    limits: Limits = Limits()
    cache: bool = False
    trace: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "strategy", Strategy(self.strategy))
        if self.strategy == Strategy.TOP_K and self.k is None:
            raise ValueError("top_k needs k")
        if self.k is not None and (
            self.strategy not in (Strategy.TOP_K, Strategy.HYBRID)
            or type(self.k) is not int
            or self.k < 1
        ):
            raise ValueError("Only top_k and hybrid accept positive integer k")
        if type(self.width) is not int or self.width < 1:
            raise ValueError("Beam width must be a positive integer")

    @property
    def restricted(self) -> bool:
        return self.k is not None or self.strategy in (Strategy.GREEDY, Strategy.BEAM)


@dataclass(slots=True)
class Stats:
    expanded: int = 0
    generated: int = 0
    unique_states: int = 0
    backtracks: int = 0
    pruned: int = 0
    duplicates: int = 0
    forward_calls: int = 0
    evaluations: int = 0
    unique_evaluations: int = 0
    cache_lookups: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    max_depth: int = 0
    max_frontier: int = 1
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Candidate:
    action: int
    logit: float
    probability: float


type Ranking = tuple[Candidate, ...]
type Path = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    path: Path
    reason: str = ""
    ranking: Ranking = ()


@dataclass(frozen=True, slots=True)
class SearchResult:
    config: SearchConfig
    model: str | None
    size: int
    status: Status
    actions: Path
    stats: Stats
    budget: str | None
    trace: tuple[Event, ...]
