"""Deterministic expert search for region queen puzzles."""

from .backtracking import BacktrackingSolver, RowStrategy
from .result import CountResult, ExpertAction, SearchStats, SolveResult

__all__ = [
    "BacktrackingSolver",
    "CountResult",
    "ExpertAction",
    "RowStrategy",
    "SearchStats",
    "SolveResult",
]
