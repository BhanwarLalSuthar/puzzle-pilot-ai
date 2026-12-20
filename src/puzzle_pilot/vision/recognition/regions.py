"""Orthogonal separator measurements and consistent connected partitions."""

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import Cell
from ..localization import Image
from .symbols import Evidence

type Matrix = tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class RegionSettings:
    trim: float = 0.24
    radius: float = 0.018
    grid_radius: float = 0.055
    dark_ratio: float = 0.41
    min_support: float = 0.88
    max_join_delta: float = 39
    min_grid_contrast: float = 0.08


@dataclass(frozen=True, slots=True)
class Boundary:
    """Row-major endpoints. None indicates insufficient or conflicting evidence."""

    a: int
    b: int
    separate: bool | None
    lab_delta: float
    dark_fraction: float
    width_fraction: float
    contrast: float


def boundaries(
    gray: Image, cells: tuple[Cell, ...], symbols: tuple[Evidence, ...], n: int, cfg: RegionSettings
) -> tuple[Boundary, ...]:
    """Sample the middle of each shared side and compare to both backgrounds."""
    colors = np.array([s.background for s in symbols], np.uint8)[None, :, :]
    levels = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY)[0]
    lab = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB)[0].astype(float)
    lab[:, 0] *= 100 / 255
    edges = []
    for a, cell in enumerate(cells):
        rect = cell.rect
        for step in (1, n):
            b = a + step
            if b >= n * n or (step == 1 and b % n == 0):
                continue
            if step == 1:
                axis, x, start, end = gray, rect.right, rect.top, rect.bottom
            else:
                axis, x, start, end = gray.T, rect.bottom, rect.left, rect.right
            pitch = end - start
            trim = cfg.trim * pitch
            radius = max(2, round(cfg.radius * pitch))
            section = axis[round(start + trim) : round(end - trim)]
            strip = section[:, round(x) - radius : round(x) + radius]
            level = max(1, int(min(levels[a], levels[b])))
            dark = strip < level * cfg.dark_ratio
            support = float(dark.any(axis=1).mean())
            width = float(dark.sum(axis=1).mean()) / pitch
            contrast = 1 - float(np.median(strip.min(axis=1))) / level
            # A fractional inset can move the faint shadow outside the cut window.
            # Do not mistake a nearby focus ring for a separator.
            if contrast < cfg.min_grid_contrast and support == 0:
                reach = max(4, round(pitch * cfg.grid_radius))
                wider = section[:, round(x) - reach : round(x) + reach]
                contrast = 1 - float(np.median(wider.min(axis=1))) / level
            delta = float(np.linalg.norm(lab[a] - lab[b]))
            separate = None
            if support >= cfg.min_support:
                separate = True
            elif (
                support <= 1 - cfg.min_support
                and delta <= cfg.max_join_delta
                and cfg.min_grid_contrast <= contrast < 1 - cfg.dark_ratio
            ):
                separate = False
            edges.append(Boundary(a, b, separate, delta, support, width, contrast))
    return tuple(edges)


def partition(n: int, edges: tuple[Boundary, ...]) -> Matrix:
    """Flood uncut edges, then check every cut against the resulting components."""
    graph = [[] for _ in range(n * n)]
    for edge in edges:
        if edge.separate is None:
            raise ValueError("Ambiguous separator")
        if not edge.separate:
            graph[edge.a].append(edge.b)
            graph[edge.b].append(edge.a)
    labels = [-1] * (n * n)
    count = 0
    for root in range(n * n):
        if labels[root] >= 0:
            continue
        stack = [root]
        labels[root] = count
        while stack:
            for b in graph[stack.pop()]:
                if labels[b] < 0:
                    labels[b] = count
                    stack.append(b)
        count += 1
    if any(e.separate and labels[e.a] == labels[e.b] for e in edges):
        raise ValueError("A divider crosses a connected component")
    return tuple(tuple(labels[i : i + n]) for i in range(0, n * n, n))
