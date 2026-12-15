"""Seeded, bounded generation of region queen puzzles."""

from .canonical import canonical_layout, puzzle_fingerprint
from .generator import PuzzleGenerator
from .result import (
    GeneratedPuzzle,
    GenerationBatch,
    GenerationExhausted,
    GenerationMetadata,
    GenerationStats,
    PuzzleMetrics,
)

__all__ = [
    "GeneratedPuzzle",
    "GenerationBatch",
    "GenerationExhausted",
    "GenerationMetadata",
    "GenerationStats",
    "PuzzleGenerator",
    "PuzzleMetrics",
    "canonical_layout",
    "puzzle_fingerprint",
]
