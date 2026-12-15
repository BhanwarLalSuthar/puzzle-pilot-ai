"""Deterministic expert search for region queen puzzles."""

from .backtracking import BacktrackingSolver, RowStrategy
from .result import ExpertAction, SearchStats, SolveResult

__all__ = ["BacktrackingSolver", "ExpertAction", "RowStrategy", "SearchStats", "SolveResult"]
