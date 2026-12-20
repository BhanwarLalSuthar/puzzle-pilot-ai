"""Localize a single, upright Play grid in uint8 BGR or grayscale pixels."""

from dataclasses import dataclass, field
from enum import StrEnum

import cv2
import numpy as np
from numpy.typing import NDArray

from .geometry import Cell, Rect, subdivide

type Image = NDArray[np.uint8]


class Status(StrEnum):
    DETECTED = "DETECTED"
    BOARD_NOT_FOUND = "BOARD_NOT_FOUND"
    MULTIPLE_CANDIDATES = "MULTIPLE_CANDIDATES"
    INCOMPLETE_BOARD = "INCOMPLETE_BOARD"
    GRID_SIZE_UNCERTAIN = "GRID_SIZE_UNCERTAIN"
    GEOMETRY_UNCERTAIN = "GEOMETRY_UNCERTAIN"


@dataclass(frozen=True, slots=True)
class Settings:
    """Fractional distances use the image, candidate side or proposed pitch as indicated."""

    ink_level: int = 90
    dark_peak_fraction: float = 0.002
    peak_offset: int = 4
    max_ink_level: int = 120
    min_side_fraction: float = 0.17
    max_aspect_error: float = 0.018
    min_fill: float = 0.95
    min_frame_contrast: int = 55
    profile_trim: float = 0.08
    profile_depth: float = 0.04
    min_inner_side: int = 96
    pitch_radius: float = 0.07
    min_step: int = 11
    midpoint_allowance: float = 0.55
    min_coverage: float = 0.78
    min_score: float = 0.86
    min_gap: float = 0.08


@dataclass(frozen=True, slots=True)
class Detection:
    """Only DETECTED carries usable geometry. Score measures grid evidence."""

    status: Status
    reason: str = ""
    score: float = 0
    evidence: dict = field(default_factory=dict)
    outer: Rect | None = None
    size: int | None = None
    cells: tuple[Cell, ...] = ()


def _frames(gray: Image, cfg: Settings) -> tuple[list[tuple[int, ...]], bool]:
    """Sweep dark ink levels to separate the outline even on a dark page."""
    h, w = gray.shape
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    peaks = np.flatnonzero(histogram > gray.size * cfg.dark_peak_fraction)
    levels = {cfg.ink_level}
    if peaks.size:
        levels.add(min(cfg.max_ink_level, int(peaks[0]) + cfg.peak_offset))
    frames = []
    clipped = False
    for level in sorted(levels, reverse=True):
        mask = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY_INV)[1]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, a, b = cv2.boundingRect(contour)
            if min(a, b) < min(w, h) * cfg.min_side_fraction:
                continue
            if min(x, y, w - x - a, h - y - b) == 0:
                clipped |= max(a, b) / min(a, b) < 1.6 and a < w and b < h
                continue
            if abs(a - b) > cfg.max_aspect_error * max(a, b):
                continue
            if cv2.contourArea(contour) < cfg.min_fill * a * b:
                continue
            box = (x, y, a, b)
            if not any(
                max(abs(p - q) for p, q in zip(box, old, strict=True)) < a * 0.025 for old in frames
            ):
                frames.append(box)
    return frames, clipped


def _inset(side: Image, cfg: Settings) -> int:
    """Median profile suppresses crossing strokes and foreground artwork."""
    length = side.shape[1]
    margin = max(1, round(length * cfg.profile_trim))
    strip = side[: max(4, round(length * cfg.profile_depth)), margin:-margin]
    profile = np.median(strip, axis=1)
    if profile.max() - profile.min() < cfg.min_frame_contrast:
        return 0
    return int(np.argmax(profile >= (profile.min() + profile.max()) / 2))


def _support(axis: Image, size: int, cfg: Settings) -> tuple[list[float], float, float]:
    """Project local contrast along each proposed separator and between lines."""
    height, width = axis.shape
    pitch = width / size
    radius = max(3, round(pitch * cfg.pitch_radius))
    lines = []
    crossings = []
    extras = []
    for i in range(1, 2 * size):
        x = round(pitch * i / 2)
        strip = axis[:, x - radius : x + radius]
        contrast = np.ptp(strip, axis=1)
        hits = contrast >= cfg.min_step
        if i % 2:
            extras.append(float(hits.mean()))
        else:
            lines.append(float(hits.mean()))
            for j in range(1, size):
                y = round(height * j / size)
                crossings.append(float(hits[y - 2 * radius : y + 2 * radius].mean()))
    return lines, float(np.mean(crossings)), max(extras)


def _grid(inner: Image, cfg: Settings) -> dict[int, dict[str, float]]:
    """Test all pitches on both axes. Penalize a coarser harmonic of the true grid."""
    scores = {}
    for n in range(4, 9):
        vertical, v_cross, v_extra = _support(inner, n, cfg)
        horizontal, h_cross, h_extra = _support(inner.T, n, cfg)
        lines = vertical + horizontal
        coverage = float(np.mean(lines))
        intersections = (v_cross + h_cross) / 2
        extra = max(v_extra, h_extra)
        score = (
            0.65 * coverage
            + 0.2 * min(lines)
            + 0.15 * intersections
            - 0.35 * max(0, extra - cfg.midpoint_allowance)
        )
        scores[n] = dict(
            score=score,
            coverage=coverage,
            weakest=min(lines),
            intersections=intersections,
            mid_cell=extra,
        )
    return scores


def _inspect(gray: Image, box: tuple[int, ...], cfg: Settings) -> Detection:
    x, y, w, h = box
    area = gray[y : y + h, x : x + w]
    top, bottom, left, right = (
        _inset(side, cfg) for side in (area, area[::-1], area.T, area.T[::-1])
    )
    if min(top, bottom, left, right) == 0 or max(top, bottom, left, right) - min(
        top, bottom, left, right
    ) > max(2, w * 0.005):
        return Detection(Status.GEOMETRY_UNCERTAIN, "Inconsistent frame thickness or contrast")
    inside = area[top : h - bottom, left : w - right]
    if min(inside.shape) < cfg.min_inner_side:
        return Detection(Status.GEOMETRY_UNCERTAIN, "Insufficient resolution")
    scores = _grid(inside, cfg)
    best, second, *_ = sorted(scores, key=lambda n: scores[n]["score"], reverse=True)
    score = scores[best]["score"]
    gap = score - scores[second]["score"]
    evidence = dict(scores=scores, gap=gap, insets=[left, top, right, bottom])
    if score < cfg.min_score or scores[best]["weakest"] < cfg.min_coverage or gap < cfg.min_gap:
        return Detection(
            Status.GRID_SIZE_UNCERTAIN, "Weak or competing line evidence", score, evidence
        )
    frame = Rect(x, y, x + w, y + h)
    inner = Rect(x + left, y + top, x + w - right, y + h - bottom)
    return Detection(Status.DETECTED, "", score, evidence, frame, best, subdivide(inner, best))


def detect(pixels: Image, settings: Settings = Settings()) -> Detection:
    """Infer frame, pitch and centers from one image, without external metadata."""
    if not isinstance(settings, Settings):
        raise TypeError("Expected detector settings")
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
        raise TypeError("Expected uint8 pixels")
    if pixels.ndim == 3 and pixels.shape[2] == 3:
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.size else pixels[:, :, 0]
    elif pixels.ndim == 2:
        gray = pixels
    else:
        raise ValueError("Expected grayscale or BGR")
    if min(gray.shape) < settings.min_inner_side:
        return Detection(Status.BOARD_NOT_FOUND, "Empty or too small")
    frames, clipped = _frames(gray, settings)
    results = [_inspect(gray, box, settings) for box in frames]
    accepted = [r for r in results if r.status == Status.DETECTED]
    if len(accepted) > 1:
        return Detection(
            Status.MULTIPLE_CANDIDATES,
            "Multiple complete grids",
            max(r.score for r in accepted),
            dict(count=len(accepted)),
        )
    if accepted:
        return accepted[0]
    if results:
        return max(results, key=lambda r: r.score)
    if clipped:
        return Detection(Status.INCOMPLETE_BOARD, "Frame meets image boundary")
    return Detection(Status.BOARD_NOT_FOUND, "No complete square frame")
